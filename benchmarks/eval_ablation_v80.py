"""Reviewer #2 Core Architectural Ablation Suite for Frozen BayesSurfel-PGO v8.0 (RTX 5090).

Directly answers the Area Chair / Reviewer #2 question:
  "How much comes from Blackwell Surfel-EM vs Tier-1 XFeat vs Tier-2 RoMa-PGO vs Async Dual-Rate?"

Evaluates 5 controlled variants on 6 diverse real sequences across ALL 3 benchmarks:
  - HO3D-v3: AP12 (163-deg textureless pitcher), MPM13 (full occlusion), SM1 (heavy hand wrap)
  - YCBInEOAT: cracker_box_reorient (90-deg robot suction reorient)
  - YCBMultiTrack-Real: 006+010+005 (K=3 multi-object), 006+010_easy (K=2)

Variants:
  1. Surfel-EM Only                (enable_xfeat=False, enable_roma=False)
  2. Sparse RoMa-PGO + ICP Only    (KinectFusion-ICP inner loop + sync stride-8 RoMa-PGO, no Surfel-EM!)
  3. Surfel-EM + Tier-1 XFeat Only (enable_xfeat=True,  enable_roma=False)
  4. Full BayesSurfel-PGO (Sync)   (async_pgo=False)
  5. Full BayesSurfel-PGO (Async)  (async_pgo=True)
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import json
import os
import sys
import time

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import torch

from bayessurfel.baselines_5090 import KinectFusionICPBaseline
from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker, _mask_bbox
from bayessurfel.roma_pgo import FastRoMaMatcher, OnlineSE3PoseGraph
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc


MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")


class SparseRoMaICPBaseline:
    """Ablation Variant #2: Standard Point-to-Plane ICP inner loop + Stride-8 RoMa-336 PGO (NO Surfel-EM!)."""

    def __init__(self, K, H, W, K_obj, roma: FastRoMaMatcher, stride: int = 8):
        self.icp = KinectFusionICPBaseline(K, H=H, W=W, K_obj=K_obj)
        self.roma = roma
        self.K = K
        self.K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        self.H, self.W, self.K_obj, self.stride = H, W, K_obj, stride
        self.kfs = [[] for _ in range(K_obj)]
        self.pgos = [OnlineSE3PoseGraph(device="cuda") for _ in range(K_obj)]
        self.steps = [0] * K_obj

    @property
    def initialized(self):
        return self.icp.initialized

    @torch.no_grad()
    def initialize_object(self, m, rgb, depth, mask):
        Tp0 = self.icp.initialize_object(m, rgb, depth, mask)
        rgb_t = torch.as_tensor(rgb, device="cuda", dtype=torch.float32) / 255.0
        d_t = torch.as_tensor(depth, device="cuda", dtype=torch.float32)
        m_t = torch.as_tensor(mask > 0, device="cuda", dtype=torch.bool)
        R0 = torch.as_tensor(Tp0[:3, :3], device="cuda", dtype=torch.float32)
        t0 = torch.as_tensor(Tp0[:3, 3], device="cuda", dtype=torch.float32)
        bb = _mask_bbox(m_t, self.H, self.W)
        pyr0, meta0 = self.roma.encode_roi(rgb_t, m_t, bb, roll_rad=0.0, mask_bg=True)
        self.pgos[m] = OnlineSE3PoseGraph(device="cuda")
        self.pgos[m].add_node(R0, t0)
        self.kfs[m] = [{"R": R0, "t": t0, "pyr": pyr0, "meta": meta0, "d": d_t, "m": m_t}]
        return Tp0

    @torch.no_grad()
    def step(self, rgb, depth, masks):
        ts = time.perf_counter()
        poses, info = self.icp.step(rgb, depth, masks)
        rgb_t = torch.as_tensor(rgb, device="cuda", dtype=torch.float32) / 255.0
        d_t = torch.as_tensor(depth, device="cuda", dtype=torch.float32)
        for m in range(self.K_obj):
            if not self.icp.initialized[m] or masks is None or masks[m] is None:
                continue
            self.steps[m] += 1
            if self.steps[m] % self.stride != 0:
                continue
            m_t = torch.as_tensor(masks[m] > 0, device="cuda", dtype=torch.bool)
            if int(m_t.sum().item()) < 350:
                continue
            bb = _mask_bbox(m_t, self.H, self.W)
            qp, qm = self.roma.encode_roi(rgb_t, m_t, bb, roll_rad=0.0, mask_bg=True)
            kf = self.kfs[m][-1]
            R_rel, t_rel, nr, cr = self.roma.match_pyramids_to_3d(
                kf["pyr"], kf["meta"], kf["d"], kf["m"],
                qp, qm, d_t, m_t, self.K_params,
                T_a_to_canon=None, cert_thresh=0.05, max_pts=512, inl_thresh_m=0.015,
            )
            if R_rel is not None and nr >= 50 and cr >= 0.08:
                Rc = R_rel @ kf["R"]
                tc = R_rel @ kf["t"] + t_rel
                self.icp.R[m] = Rc.clone()
                self.icp.t[m] = tc.clone()
                poses[m] = self.icp.get_pose(m)
                if len(self.kfs[m]) < 32:
                    nid = self.pgos[m].add_node(Rc, tc)
                    self.pgos[m].add_edge(len(self.kfs[m]) - 1, nid, R_rel, t_rel, weight=1.0)
                    self.pgos[m].optimize(n_iters=6)
                    self.kfs[m].append({"R": self.pgos[m].nodes_R[nid].clone(), "t": self.pgos[m].nodes_t[nid].clone(), "pyr": qp, "meta": qm, "d": d_t.clone(), "m": m_t.clone()})
        torch.cuda.current_stream().synchronize()
        info["ms"] = (time.perf_counter() - ts) * 1000.0
        return poses, info

    def close(self):
        pass


def eval_variant(variant_name: str, make_trk, eng, xf, rm):
    results = {}

    # A. 3 HO3D-v3 sequences (AP12, MPM13, SM1)
    for sn in ["AP12", "MPM13", "SM1"]:
        seq = HO3DSequence(f"{_REPO_ROOT}/datasets/HO3D_v3/evaluation/{sn}", MODELS)
        t0 = int(np.argmax(seq.valid_gt))
        dat = np.load(f"{_REPO_ROOT}/results/ho3d_sam2_masks/{sn}_s1.npz")
        H, W = int(dat["H"]), int(dat["W"])
        mks = [np.unpackbits(dat["masks_packed"][i])[: H * W].reshape(H, W) for i in range(dat["masks_packed"].shape[0])]
        sam_ms = dat["sam2_ms"]
        trk = make_trk(seq.K, H, W, 1)
        Tp0 = trk.initialize_object(0, seq.get_rgb(t0), seq.get_depth(t0), mks[0])
        Toff = np.linalg.inv(Tp0) @ seq.gt_poses[t0]
        preds, ms = [Tp0 @ Toff], []
        for ri in range(1, len(mks)):
            ps, inf = trk.step(seq.get_rgb(t0 + ri), seq.get_depth(t0 + ri), [mks[ri]])
            ms.append(inf["ms"])
            preds.append(ps[0] @ Toff)
        trk.close()
        vr = [f - t0 for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
        a, s, r, t = compute_add_adds_batch([preds[i] for i in vr], [seq.gt_poses[t0 + i] for i in vr], seq.model_pts)
        tm = np.asarray(ms); e2e = tm + sam_ms[: len(tm)]
        results[f"HO3D/{sn}"] = {
            "add": round(compute_bop_auc(a, 0.1), 2), "adds": round(compute_bop_auc(s, 0.1), 2),
            "trk_fps_mean": round(1000.0 / tm.mean(), 1), "e2e_fps_mean": round(1000.0 / e2e.mean(), 1),
            "p95_ms": round(float(np.percentile(tm, 95)), 1), "p99_ms": round(float(np.percentile(tm, 99)), 1),
        }

    # B. YCBInEOAT cracker_box_reorient
    seq = YCBInEOATSequence(os.path.join(_REPO_ROOT, "datasets/YCBInEOAT/cracker_box_reorient"), MODELS)
    trk = make_trk(seq.K, 480, 640, 1)
    Tp0 = trk.initialize_object(0, seq.get_rgb(0), seq.get_depth(0), seq.get_mask(0))
    Toff = np.linalg.inv(Tp0) @ seq.gt_poses[0]
    preds, ms = [Tp0 @ Toff], []
    for i in range(1, seq.num_frames):
        ps, inf = trk.step(seq.get_rgb(i), seq.get_depth(i), [seq.get_mask(i)])
        ms.append(inf["ms"]); preds.append(ps[0] @ Toff)
    trk.close()
    a, s, r, t = compute_add_adds_batch(preds, seq.gt_poses, seq.model_pts)
    tm = np.asarray(ms)
    results["YCBInEOAT/cracker_box_reorient"] = {
        "add": round(compute_bop_auc(a, 0.1), 2), "adds": round(compute_bop_auc(s, 0.1), 2),
        "trk_fps_mean": round(1000.0 / tm.mean(), 1), "e2e_fps_mean": round(1000.0 / tm.mean(), 1),
        "p95_ms": round(float(np.percentile(tm, 95)), 1), "p99_ms": round(float(np.percentile(tm, 99)), 1),
    }

    # C. 2 YCBMultiTrack-Real sequences (K=3 + K=2)
    for sn in ["006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can", "006_mustard_bottle_010_potted_meat_can_easy"]:
        seq = YCBMultiTrackSequence(f"{_REPO_ROOT}/datasets/YCBMultiTrack/YCBMultiTrack-Real/{sn}", MODELS)
        K = len(seq.objects)
        trk = make_trk(seq.K, 480, 640, K)
        t0s = [int(np.argmax(seq.observable[o])) for o in seq.objects]
        Toffs = [None] * K; pe = [[] for _ in range(K)]; ge = [[] for _ in range(K)]; ms = []
        for f in range(seq.num_frames):
            rgb, d = seq.get_rgb(f), seq.get_depth(f)
            mks = [seq.get_mask(f, o) for o in seq.objects]
            ni = []
            for m, o in enumerate(seq.objects):
                if (not trk.initialized[m]) and f >= t0s[m] and seq.observable[o][f]:
                    Tp0 = trk.initialize_object(m, rgb, d, mks[m]); Tg0 = seq.get_gt_pose(f, o)
                    Toffs[m] = np.linalg.inv(Tp0) @ Tg0; pe[m].append(Tp0 @ Toffs[m]); ge[m].append(Tg0); ni.append(m)
            if any(trk.initialized[m] and m not in ni for m in range(K)):
                ps, inf = trk.step(rgb, d, mks); ms.append(inf["ms"])
                for m, o in enumerate(seq.objects):
                    if trk.initialized[m] and m not in ni and Toffs[m] is not None and seq.observable[o][f]:
                        pe[m].append(ps[m] @ Toffs[m]); ge[m].append(seq.get_gt_pose(f, o))
        trk.close()
        al, sl = [], []
        for m, o in enumerate(seq.objects):
            a, s, _, _ = compute_add_adds_batch(pe[m], ge[m], seq.model_pts[o])
            al.append(compute_bop_auc(a, 0.1)); sl.append(compute_bop_auc(s, 0.1))
        tm = np.asarray(ms)
        tag = "YCBMulti/K3_006+010+005" if K == 3 else "YCBMulti/K2_006+010"
        results[tag] = {
            "add": round(float(np.mean(al)), 2), "adds": round(float(np.mean(sl)), 2),
            "trk_fps_mean": round(1000.0 / tm.mean(), 1), "e2e_fps_mean": round(1000.0 / tm.mean(), 1),
            "p95_ms": round(float(np.percentile(tm, 95)), 1), "p99_ms": round(float(np.percentile(tm, 99)), 1),
        }

    mean_add = round(float(np.mean([v["add"] for v in results.values()])), 2)
    mean_adds = round(float(np.mean([v["adds"] for v in results.values()])), 2)
    mean_fps = round(float(np.mean([v["trk_fps_mean"] for v in results.values()])), 1)
    mean_p99 = round(float(np.mean([v["p99_ms"] for v in results.values()])), 1)
    print(f"  [{variant_name:34s}] 6-Seq Mean: ADD={mean_add:5.2f}% | ADD-S={mean_adds:5.2f}% | TrkMean={mean_fps:5.1f} FPS | P99={mean_p99:5.1f}ms", flush=True)
    for k, v in results.items():
        print(f"      {k:32s}: ADD={v['add']:5.2f}% ADD-S={v['adds']:5.2f}% TrkMean={v['trk_fps_mean']:5.1f} FPS P99={v['p99_ms']:5.1f}ms", flush=True)
    return {"summary": {"mean_add": mean_add, "mean_adds": mean_adds, "mean_trk_fps": mean_fps, "mean_p99_ms": mean_p99}, "per_seq": results}


def main():
    eng = FusedBayesSurfelCUDA()
    xf = GPUXFeatAnchor.get()
    rm = FastRoMaMatcher.get(res=336)

    variants = [
        ("1_SurfelEM_Only", lambda K, H, W, Kobj: BayesSurfelPGOTracker(K, H, W, Kobj, cfg=BayesSurfelPGOConfig(enable_xfeat=False, enable_roma=False, async_pgo=False), cuda_engine=eng, xfeat_anchor=xf)),
        ("2_SparseRoMaPGO_plus_ICP_NoEM", lambda K, H, W, Kobj: SparseRoMaICPBaseline(K, H, W, Kobj, roma=rm, stride=8)),
        ("3_SurfelEM_plus_XFeat_NoRoMa", lambda K, H, W, Kobj: BayesSurfelPGOTracker(K, H, W, Kobj, cfg=BayesSurfelPGOConfig(enable_xfeat=True, enable_roma=False, async_pgo=False), cuda_engine=eng, xfeat_anchor=xf)),
        ("4_Full_BayesSurfelPGO_Sync", lambda K, H, W, Kobj: BayesSurfelPGOTracker(K, H, W, Kobj, cfg=BayesSurfelPGOConfig(enable_xfeat=True, enable_roma=True, async_pgo=False), cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)),
        ("5_Full_BayesSurfelPGO_Async_v81", lambda K, H, W, Kobj: BayesSurfelPGOTracker(K, H, W, Kobj, cfg=BayesSurfelPGOConfig(enable_xfeat=True, enable_roma=True, async_pgo=True), cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)),
    ]

    out = {"version": "BayesSurfel-PGO v8.1 Core Ablation Suite", "variants": {}}
    for name, fn in variants:
        print(f"\n=== Running Ablation Variant: {name} ===", flush=True)
        out["variants"][name] = eval_variant(name, fn, eng, xf, rm)
        with open(os.path.join(_REPO_ROOT, "results/ablation_v80_sota.json"), "w") as f:
            json.dump(out, f, indent=2)
    print("\nSaved ablation suite -> <repo_root>/results/ablation_v80_sota.json", flush=True)


if __name__ == "__main__":
    main()
