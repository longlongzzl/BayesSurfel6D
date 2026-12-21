"""Offline adapter for the upstream Point2Pose YCBMultiTrack modular pipeline."""
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import gc
import os
import subprocess

import torch
from omegaconf import OmegaConf
from point2pose.data_types.frame import Frame
from point2pose.pipeline.modular_pipeline import ModularPipeline
from point2pose.modules.reconstruction.sdf_builder import FUSION_GPU_MODE

UPSTREAM = {
    "point-to-pose":"51856226610df75e5c06e8de545bd27f7c4ba99c",
    "tapnet":"ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b",
    "LightGlue":"5a650c444718caffc2669dc0094cde908f42dd73",
    "sam2real":"e3623cda3f748df999f76db663f08da7a884a820",
}
TAP = "weights/causal_bootstapir_checkpoint.pt"
CONFIG = "point-to-pose/configs/ycbinisaac/eccv_final.yaml"


def batch_size():
    size = int(os.environ.get("P2P_TAPIR_BATCH","64"))
    if size not in (64,1024):
        raise ValueError("unregistered TAPIR batch size")
    return size


def fingerprints(root):
    root = Path(root).resolve()
    for name,expected in UPSTREAM.items():
        head = subprocess.check_output(["git","-C",str(root/name),"rev-parse","HEAD"],text=True).strip()
        if head!=expected:
            raise ValueError(f"changed upstream version {name}")
        # The SAM 2 checkout contains just the licensed package and licence.
        scope = ["sam2","LICENSE"] if name=="sam2real" else ["."]
        subprocess.run(["git","-C",str(root/name),"diff","--quiet","HEAD","--",*scope],check=True)
    if not Path(__import__("point2pose").__file__).resolve().is_relative_to(root/"point-to-pose"):
        raise ValueError("shadowed pipeline")
    spot = Path(torch.hub.get_dir())/"checkpoints/superpoint_v1.pth"
    points = sha256(spot.read_bytes()).hexdigest()
    if points!="52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e":
        raise ValueError("invalid SuperPoint")
    weights = (root/TAP).read_bytes()
    expected = "87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f"
    if len(weights)!=218887028 or sha256(weights).hexdigest()!=expected:
        raise ValueError("invalid BootsTAPIR checkpoint")
    versions = {d:metadata.version(d) for d in ("torchvision","gtsam","open3d-cpu","numba",
            "scikit-image","kornia","jax","mediapy","scipy")}
    return dict(upstream=UPSTREAM,source=sha256(Path(__file__).read_bytes()).hexdigest(),
        config=sha256((root/CONFIG).read_bytes()).hexdigest(),tapir=sha256(weights).hexdigest(),
        superpoint=points,dependencies=versions,tsdf_gpu=False,pycuda=bool(FUSION_GPU_MODE),
        autocast=bool(torch.is_autocast_enabled()),query_chunk_size=batch_size())


def configuration(root,work,k):
    cfg = OmegaConf.load(root/CONFIG)
    for name,module in cfg.items():
        if module is None or not hasattr(module,"params"):
            continue
        for key,value in module.params.items():
            if isinstance(value,str) and value.startswith("/home/"):
                module.params[key] = str(work/name/key)
    params = cfg.pipeline.params
    params.max_num_obj = k
    params.use_segmenter = params.estimate_init_pose = False
    params.save_pose = params.save_meta_data = False
    params.save_key_points = params.save_cropped_pcd = False
    params.sdf_mesh_save_every = 0
    cfg.reconstructor.params.sdf_use_gpu = False
    cfg.tracker.params.query_chunk_size = batch_size()
    cfg.tracker.params.checkpoint_path = str((root/TAP).resolve())
    cfg.visualization.params.save_images = False
    return cfg


class PointToPose:
    def __init__(self,k,K,root,work):
        self.K = K
        self.engine = ModularPipeline(configuration(root,work,k))

    def step(self,i,rgb,depth,masks):
        m = torch.from_numpy(masks).unsqueeze(1).to("cuda")
        obs = Frame(id=i,rgb=rgb,depth=depth,mask=m,intrinsics=self.K,
                    depth_factor=1.,timestamp=i/30.)
        poses = self.engine.step(obs)
        if len(masks)==1 and poses.shape==(4,4):
            return poses.reshape(1,4,4)
        return poses

    def close(self):
        self.engine = None
        gc.collect()
        torch.cuda.empty_cache()
