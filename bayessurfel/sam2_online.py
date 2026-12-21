"""Zero-Dependency Pure-PyTorch Multi-Object Online SAM2.1-Hiera-Tiny Propagator on RTX 5090 (bf16).

v9.0 Upgrades:
  1. Single-pass shared Hiera-Tiny image encoder across K_obj >= 1 objects (~8.5 ms encoder + ~2.5 ms/obj decoder).
  2. Zero-CAD-Leakage Frame-0 initialization directly from a 2D bounding box `[x0, y0, x1, y1]` (no CAD mesh rendering!).
  3. Dynamic per-object entry at any frame_idx (supports YCBMultiTrack objects entering mid-sequence) with bounded O(1) memory.
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import math
import os
import sys
import threading
import time
import types
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SAM2_ROOT = os.path.join(_REPO_ROOT, "third_party/sam2_pkg")
if SAM2_ROOT not in sys.path:
    sys.path.insert(0, SAM2_ROOT)

if "sam2" not in sys.modules:
    _pkg = types.ModuleType("sam2")
    _pkg.__path__ = [os.path.join(SAM2_ROOT, "sam2")]
    sys.modules["sam2"] = _pkg

from sam2.modeling.backbones.hieradet import Hiera
from sam2.modeling.backbones.image_encoder import FpnNeck, ImageEncoder
from sam2.modeling.memory_attention import MemoryAttention, MemoryAttentionLayer
from sam2.modeling.memory_encoder import CXBlock, Fuser, MaskDownSampler, MemoryEncoder
from sam2.modeling.position_encoding import PositionEmbeddingSine
from sam2.modeling.sam.transformer import RoPEAttention
from sam2.modeling.sam2_base import SAM2Base
from sam2.modeling.sam2_utils import get_1d_sine_pe, select_closest_cond_frames


def build_sam21_tiny_online(
    ckpt_path: str = os.path.join(_REPO_ROOT, "weights/sam2/sam2.1_hiera_tiny.pt"),
    device: str = "cuda",
) -> SAM2Base:
    trunk = Hiera(
        embed_dim=96, num_heads=1, stages=[1, 2, 7, 2],
        global_att_blocks=[5, 7, 9], window_pos_embed_bkg_spatial_size=[7, 7],
    )
    neck = FpnNeck(
        position_encoding=PositionEmbeddingSine(num_pos_feats=256, normalize=True, scale=None, temperature=10000),
        d_model=256, backbone_channel_list=[768, 384, 192, 96],
        fpn_top_down_levels=[2, 3], fpn_interp_model="nearest",
    )
    image_encoder = ImageEncoder(trunk=trunk, neck=neck, scalp=1)
    mem_attn = MemoryAttention(
        d_model=256, pos_enc_at_input=True, num_layers=4,
        layer=MemoryAttentionLayer(
            activation="relu", dim_feedforward=2048, dropout=0.1, pos_enc_at_attn=False,
            self_attention=RoPEAttention(rope_theta=10000.0, feat_sizes=[32, 32], embedding_dim=256, num_heads=1, downsample_rate=1, dropout=0.1),
            d_model=256, pos_enc_at_cross_attn_keys=True, pos_enc_at_cross_attn_queries=False,
            cross_attention=RoPEAttention(rope_theta=10000.0, feat_sizes=[32, 32], rope_k_repeat=True, embedding_dim=256, num_heads=1, downsample_rate=1, dropout=0.1, kv_in_dim=64),
        ),
    )
    mem_enc = MemoryEncoder(
        out_dim=64,
        position_encoding=PositionEmbeddingSine(num_pos_feats=64, normalize=True, scale=None, temperature=10000),
        mask_downsampler=MaskDownSampler(kernel_size=3, stride=2, padding=1),
        fuser=Fuser(layer=CXBlock(dim=256, kernel_size=7, padding=3, layer_scale_init_value=1e-6, use_dwconv=True), num_layers=2),
    )
    model = SAM2Base(
        image_encoder=image_encoder, memory_attention=mem_attn, memory_encoder=mem_enc,
        num_maskmem=7, image_size=1024,
        sigmoid_scale_for_mem_enc=20.0, sigmoid_bias_for_mem_enc=-10.0,
        use_mask_input_as_output_without_sam=True,
        directly_add_no_mem_embed=True, no_obj_embed_spatial=True,
        use_high_res_features_in_sam=True, multimask_output_in_sam=True,
        iou_prediction_use_sigmoid=True,
        use_obj_ptrs_in_encoder=True, add_tpos_enc_to_obj_ptrs=True,
        proj_tpos_enc_in_obj_ptrs=True, use_signed_tpos_enc_to_obj_ptrs=True,
        only_obj_ptrs_in_the_past_for_eval=True,
        pred_obj_scores=True, pred_obj_scores_mlp=True, fixed_no_obj_ptr=True,
        multimask_output_for_tracking=True, use_multimask_token_for_obj_ptr=True,
        multimask_min_pt_num=0, multimask_max_pt_num=1, use_mlp_for_obj_ptr_proj=True,
        compile_image_encoder=False,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "model" in sd:
        sd = sd["model"]
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"missing={missing} unexpected={unexpected}"
    return model.to(device).eval()


class OnlineMultiObjSAM2Tracker:
    """Strictly Causal Multi-Object SAM2.1-Hiera-Tiny Video Propagator (Single Shared Encoder, bf16 on RTX 5090).

    Supports BOTH:
      - `init_object_from_mask(m, ...)` (when dataset provides an official Frame-0 2D init mask)
      - `init_object_from_bbox(m, ...)` (ZERO-CAD-LEAKAGE Frame-0 mask from a 2D box `[x0, y0, x1, y1]`!)
    """
    _shared_model: Optional[SAM2Base] = None

    @classmethod
    def get_model(cls, device: str = "cuda") -> SAM2Base:
        if cls._shared_model is None:
            cls._shared_model = build_sam21_tiny_online(device=device)
        return cls._shared_model

    def __init__(self, K_obj: int = 1, device: str = "cuda", model: Optional[SAM2Base] = None):
        self.device = device
        self.K_obj = K_obj
        self.model = model if model is not None else self.get_model(device=device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.img_size = self.model.image_size  # 1024
        self.reset(K_obj)

    def _new_empty_state(self, K: int) -> dict:
        return {
            "cond_outputs": [{} for _ in range(K)],
            "non_cond_outputs": [{} for _ in range(K)],
            "obj_inited": [False] * K,
            "mem_step": [0] * K,
            "obs_step": [0] * K,
            "init_area": [2000.0] * K,
            "promoted_count": [0] * K,
            "track_calls": [0] * K,
            "last_rejected": [False] * K,
            "absent_streak": [0] * K,
            "_pending_promo": [None] * K,
            "last_z_med": [None] * K,
            "last_trusted_mask": [None] * K,
            "last_trusted_depth": [None] * K,
            "last_mask_reasons": ["UNSAMPLED"] * K,
        }

    # P0-H: Single coherent state container so ALL SAM publications are ONE atomic Python reference assignment!
    @property
    def cond_outputs(self) -> List[Dict[int, dict]]:
        return self._state["cond_outputs"]

    @cond_outputs.setter
    def cond_outputs(self, v):
        self._state["cond_outputs"] = v

    @property
    def non_cond_outputs(self) -> List[Dict[int, dict]]:
        return self._state["non_cond_outputs"]

    @non_cond_outputs.setter
    def non_cond_outputs(self, v):
        self._state["non_cond_outputs"] = v

    @property
    def obj_inited(self) -> List[bool]:
        return self._state["obj_inited"]

    @obj_inited.setter
    def obj_inited(self, v):
        self._state["obj_inited"] = v

    @property
    def mem_step(self) -> List[int]:
        return self._state["mem_step"]

    @mem_step.setter
    def mem_step(self, v):
        self._state["mem_step"] = v

    @property
    def obs_step(self) -> List[int]:
        return self._state["obs_step"]

    @obs_step.setter
    def obs_step(self, v):
        self._state["obs_step"] = v

    @property
    def obj_step(self) -> List[int]:
        return self._state["mem_step"]

    @obj_step.setter
    def obj_step(self, v):
        self._state["mem_step"] = v

    @property
    def init_area(self) -> List[float]:
        return self._state["init_area"]

    @init_area.setter
    def init_area(self, v):
        self._state["init_area"] = v

    @property
    def promoted_count(self) -> List[int]:
        return self._state["promoted_count"]

    @promoted_count.setter
    def promoted_count(self, v):
        self._state["promoted_count"] = v

    @property
    def track_calls(self) -> List[int]:
        return self._state["track_calls"]

    @track_calls.setter
    def track_calls(self, v):
        self._state["track_calls"] = v

    @property
    def last_rejected(self) -> List[bool]:
        return self._state["last_rejected"]

    @last_rejected.setter
    def last_rejected(self, v):
        self._state["last_rejected"] = v

    @property
    def absent_streak(self) -> List[int]:
        return self._state["absent_streak"]

    @absent_streak.setter
    def absent_streak(self, v):
        self._state["absent_streak"] = v

    @property
    def _pending_promo(self) -> List[Optional[dict]]:
        return self._state["_pending_promo"]

    @_pending_promo.setter
    def _pending_promo(self, v):
        self._state["_pending_promo"] = v

    @property
    def last_z_med(self) -> List[Optional[float]]:
        return self._state["last_z_med"]

    @last_z_med.setter
    def last_z_med(self, v):
        self._state["last_z_med"] = v

    @property
    def last_trusted_mask(self) -> List[Optional[np.ndarray]]:
        return self._state["last_trusted_mask"]

    @last_trusted_mask.setter
    def last_trusted_mask(self, v):
        self._state["last_trusted_mask"] = v

    @property
    def last_trusted_depth(self) -> List[Optional[np.ndarray]]:
        if "last_trusted_depth" not in self._state:
            self._state["last_trusted_depth"] = [None] * self.K_obj
        return self._state["last_trusted_depth"]

    @last_trusted_depth.setter
    def last_trusted_depth(self, v):
        self._state["last_trusted_depth"] = v

    @property
    def last_mask_reasons(self) -> List[str]:
        return self._state["last_mask_reasons"]

    @last_mask_reasons.setter
    def last_mask_reasons(self, v):
        self._state["last_mask_reasons"] = v

    def snapshot_state(self) -> dict:
        """Capture an isolated, rollback-safe snapshot of the complete SAM2 multi-object state."""
        st = self._state
        return {
            "cond_outputs": [dict(d) for d in st["cond_outputs"]],
            "non_cond_outputs": [dict(d) for d in st["non_cond_outputs"]],
            "obj_inited": list(st["obj_inited"]),
            "mem_step": list(st["mem_step"]),
            "obs_step": list(st["obs_step"]),
            "init_area": list(st["init_area"]),
            "promoted_count": list(st["promoted_count"]),
            "track_calls": list(st["track_calls"]),
            "last_rejected": list(st["last_rejected"]),
            "absent_streak": list(st.get("absent_streak", [0] * self.K_obj)),
            "_pending_promo": [
                (
                    {
                        **p,
                        "mask": p["mask"].copy() if p.get("mask") is not None else None,
                        "ord_mask": p["ord_mask"].copy() if p.get("ord_mask") is not None else None,
                    }
                    if p is not None
                    else None
                )
                for p in st["_pending_promo"]
            ],
            "last_z_med": list(st["last_z_med"]),
            "last_trusted_mask": [(m.copy() if m is not None else None) for m in st["last_trusted_mask"]],
            # `last_trusted_depth` arrays are strictly read-only/copy-on-write after publication (0-copy snapshot!).
            "last_trusted_depth": list(st.get("last_trusted_depth", [None] * self.K_obj)),
            "last_mask_reasons": list(st["last_mask_reasons"]),
        }

    def restore_state(self, snap: dict) -> None:
        """Atomically restore the complete SAM2 multi-object state via a single reference swap."""
        self._state = snap

    def reset(self, K_obj: Optional[int] = None) -> None:
        # Stage replacement state BEFORE mutating K_obj or memory budget so failures never tear cardinality!
        k_new = int(K_obj) if K_obj is not None else int(self.K_obj)
        next_max_nc = 6 if k_new <= 1 else 4
        next_state = self._new_empty_state(k_new)
        next_cache = (-1, None)
        # NEVER mutate shared self.model.num_maskmem (keep trained =7 so conditioning frame ALWAYS uses trained slot 6!).
        self.K_obj = k_new
        self._max_non_cond_mem = next_max_nc
        self._state = next_state
        self._enc_cache = next_cache

    @property
    def _cached_frame_id(self) -> int:
        return int(self._enc_cache[0])

    @property
    def _cached_enc(self):
        return self._enc_cache[1]

    def clear_object(self, m: int, reason: str = "UNSAMPLED") -> None:
        """Atomically roll back all SAM2 conditioning/non-conditioning state for object m (single reference swap)."""
        if 0 <= m < self.K_obj:
            ns = self.snapshot_state()
            ns["cond_outputs"][m] = {}
            ns["non_cond_outputs"][m] = {}
            ns["obj_inited"][m] = False
            ns["mem_step"][m] = 0
            ns["obs_step"][m] = 0
            ns["init_area"][m] = 2000.0
            ns["promoted_count"][m] = 0
            ns["track_calls"][m] = 0
            ns["last_rejected"][m] = True
            ns["absent_streak"][m] = 0
            ns["_pending_promo"][m] = None
            ns["last_z_med"][m] = None
            ns["last_trusted_mask"][m] = None
            ns["last_trusted_depth"][m] = None
            ns["last_mask_reasons"][m] = str(reason)
            self._state = ns

    @staticmethod
    def _is_valid_mem_entry(mem_entry: Optional[dict]) -> bool:
        """P1-E: Unified memory-entry validity contract checking EVERY tensor consumed by future memory attention."""
        if mem_entry is None:
            return False
        pm = mem_entry.get("pred_masks")
        mf = mem_entry.get("maskmem_features")
        if (not isinstance(pm, torch.Tensor)) or pm.numel() == 0:
            return False
        if (not isinstance(mf, torch.Tensor)) or mf.numel() == 0:
            return False
        if (not bool(torch.isfinite(pm).all().item())) or (not bool((pm > 0.0).any().item())):
            return False
        if not bool(torch.isfinite(mf).all().item()):
            return False
        mpos = mem_entry.get("maskmem_pos_enc")
        if mpos is None:
            return False
        if isinstance(mpos, (list, tuple)):
            if len(mpos) == 0:
                return False
            for pe in mpos:
                if (not isinstance(pe, torch.Tensor)) or pe.numel() == 0 or (not bool(torch.isfinite(pe).all().item())):
                    return False
        elif isinstance(mpos, torch.Tensor):
            if mpos.numel() == 0 or (not bool(torch.isfinite(mpos).all().item())):
                return False
        else:
            return False
        if not bool(mem_entry.get("skip_obj_ptr", False)):
            ptr = mem_entry.get("obj_ptr")
            if (not isinstance(ptr, torch.Tensor)) or ptr.numel() == 0 or (not bool(torch.isfinite(ptr).all().item())):
                return False
        osl = mem_entry.get("object_score_logits")
        if osl is not None:
            if (not isinstance(osl, torch.Tensor)) or osl.numel() == 0 or (not bool(torch.isfinite(osl).all().item())):
                return False
        return True

    def _prune_non_cond_dict(self, m: int, nc_in: dict) -> dict:
        """Pure non-mutating history pruning returning a new dict with at most _max_non_cond_mem most recent entries."""
        _ = m
        lim = int(getattr(self, "_max_non_cond_mem", 6))
        if len(nc_in) <= lim:
            return dict(nc_in)
        keep_keys = sorted(nc_in.keys())[-lim:]
        return {k: nc_in[k] for k in keep_keys}

    def _prune_non_cond(self, m: int) -> None:
        """Session-local history pruning keeping only the most recent _max_non_cond_mem frames without mutating model.num_maskmem."""
        nc = self.non_cond_outputs[m]
        lim = int(getattr(self, "_max_non_cond_mem", 6))
        while len(nc) > lim:
            oldest = min(nc.keys())
            del nc[oldest]

    def _prep_image(self, rgb_u8: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(rgb_u8).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        t = F.interpolate(t, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return (t - self.mean) / self.std

    @torch.inference_mode()
    def encode_frame(self, rgb_u8: np.ndarray, frame_id: int = -1):
        """Encode RGB frame ONCE per frame_id and reuse across all K objects (single atomic cache tuple)."""
        c_fid, c_enc = self._enc_cache
        if frame_id >= 0 and frame_id == c_fid and c_enc is not None:
            return c_enc
        inp = self._prep_image(rgb_u8)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bb = self.model.forward_image(inp)
            _, vision_feats, vision_pos_embeds, feat_sizes = self.model._prepare_backbone_features(bb)
        enc = (vision_feats, vision_pos_embeds, feat_sizes)
        if frame_id >= 0:
            self._enc_cache = (int(frame_id), enc)
        return enc

    @staticmethod
    def resolve_disjoint_masks(
        entries: Dict[int, np.ndarray],
        depth_m: Optional[np.ndarray] = None,
    ) -> Dict[int, np.ndarray]:
        """Resolve any overlapping pixels among simultaneous entrants deterministically BEFORE init/memory encoding!
        When depth_m is provided, entrants without usable RGB-D depth (<12 valid pixels) cannot claim pixels from
        valid overlapping entrants (atomic ownership consistency with surfel initialization).
        """
        if not entries:
            return {}
        obj_ids = sorted(entries.keys())
        sample = next(iter(entries.values()))
        H, W = sample.shape[:2]
        bin_map = {m: (entries[m] > 0) for m in obj_ids}
        areas = {m: int(bin_map[m].sum()) for m in obj_ids}
        # Priority: closer median depth (when available), else smaller mask area, else lower obj_id
        med_z: Dict[int, float] = {}
        depth_ok: Dict[int, bool] = {m: True for m in obj_ids}
        if depth_m is not None:
            v_d = (depth_m > 0.10) & (depth_m < 2.8)
            for m in obj_ids:
                zm = depth_m[bin_map[m] & v_d]
                if zm.size < 12:
                    depth_ok[m] = False
                    med_z[m] = 1e9
                else:
                    med_z[m] = float(np.median(zm))
        order = sorted(obj_ids, key=lambda m: (0 if depth_ok[m] else 1, med_z.get(m, 1e6), areas[m], m))
        claimed = np.zeros((H, W), dtype=bool)
        resolved: Dict[int, np.ndarray] = {}
        for m in order:
            if not depth_ok[m]:
                resolved[m] = np.zeros((H, W), dtype=np.uint8)
                continue
            owned = bin_map[m] & (~claimed)
            claimed |= owned
            resolved[m] = owned.astype(np.uint8)
        return resolved

    def _reconcile_incumbents_in_state(
        self,
        next_ltm: list,
        next_pend: list,
        committed_ent_ids: set,
        committed_ent_union: Optional[np.ndarray],
    ) -> None:
        """Trim incumbent historical trusted masks & invalidate overlapping pending promos against committed entrants."""
        if committed_ent_union is None:
            return
        for j in range(self.K_obj):
            if j in committed_ent_ids:
                continue
            if next_ltm[j] is not None and next_ltm[j].shape == committed_ent_union.shape:
                trimmed_j = np.where(committed_ent_union, np.uint8(0), next_ltm[j])
                next_ltm[j] = trimmed_j if int(trimmed_j.sum()) >= 16 else None
            if next_pend[j] is not None and isinstance(next_pend[j], dict) and next_pend[j].get("mask") is not None:
                pm_j = next_pend[j]["mask"]
                if pm_j.shape == committed_ent_union.shape and bool(((pm_j > 0) & committed_ent_union).any()):
                    next_pend[j] = None

    def reconcile_incumbents_with_masks(self, committed_masks: Dict[int, np.ndarray]) -> None:
        """Atomically reconcile incumbent historical trusted & pending masks against finalized entrant masks (P1-3)."""
        committed_ent_union: Optional[np.ndarray] = None
        committed_ent_ids: set = set()
        for m, mk in committed_masks.items():
            if mk is None:
                continue
            eb = mk > 0
            if int(eb.sum()) < 16:
                continue
            committed_ent_ids.add(int(m))
            committed_ent_union = eb.copy() if committed_ent_union is None else (committed_ent_union | eb)
        if committed_ent_union is None:
            return
        ns = self.snapshot_state()
        self._reconcile_incumbents_in_state(
            ns["last_trusted_mask"], ns["_pending_promo"], committed_ent_ids, committed_ent_union
        )
        self._state = ns

    @torch.inference_mode()
    def init_objects_from_masks(
        self,
        entries: Dict[int, np.ndarray],
        rgb_u8: np.ndarray,
        frame_id: int = 0,
        depth_m: Optional[np.ndarray] = None,
        reconcile_incumbents: bool = True,
    ) -> Dict[int, np.ndarray]:
        """Atomically resolve non-overlapping ownership and stage ALL entrant conditioning memories before committing."""
        disjoint = self.resolve_disjoint_masks(entries, depth_m=depth_m)
        m_list = sorted(disjoint.keys())
        if not m_list:
            return {}
        valid_d = ((depth_m > 0.08) & (depth_m < 3.0) & np.isfinite(depth_m)) if depth_m is not None else None
        # Phase 1 (Prepare): Encode RGB once & build every entrant's memory entry AND complete replacement state lists
        # with ZERO mutation to self.* until every allocation and validity check succeeds!
        vision_feats = vision_pos_embeds = feat_sizes = None
        staged: Dict[int, dict] = {}
        out: Dict[int, np.ndarray] = {}
        for m in m_list:
            m_bin = (disjoint[m] > 0).astype(np.uint8)
            area_m = int(m_bin.sum())
            if area_m < 16:
                staged[m] = {"valid": False, "mask": np.zeros_like(m_bin, dtype=np.uint8), "cond": {}, "non_cond": {}}
                out[m] = staged[m]["mask"]
                continue
            H, W = m_bin.shape[:2]
            if vision_feats is None:
                vision_feats, vision_pos_embeds, feat_sizes = self.encode_frame(rgb_u8, frame_id=frame_id)
            own_t = torch.from_numpy(m_bin > 0).to(self.device)
            mem_entry = self._regen_owned_memory_and_ptr(
                vision_feats, vision_pos_embeds, feat_sizes, m_bin, own_t, H, W, is_mask_from_pts=False
            )
            if not self._is_valid_mem_entry(mem_entry):
                staged[m] = {"valid": False, "mask": np.zeros_like(m_bin, dtype=np.uint8), "cond": {}, "non_cond": {}}
                out[m] = staged[m]["mask"]
                continue
            z_med_m: Optional[float] = None
            ltd_m: Optional[np.ndarray] = None
            if valid_d is not None:
                vd_m = depth_m[(m_bin > 0) & valid_d]
                if vd_m.size >= 16:
                    z_med_m = float(np.median(vd_m))
                ltd_m = np.where((m_bin > 0) & valid_d, depth_m.astype(np.float32), np.float32(0.0))
                ltd_m.setflags(write=False)
            staged[m] = {
                "valid": True,
                "mask": m_bin,
                "cond": {0: mem_entry},
                "non_cond": {},
                "init_area": max(400.0, float(area_m)),
                "trusted_mask": m_bin.copy(),
                "trusted_depth": ltd_m,
                "z_med": z_med_m,
            }
            out[m] = m_bin
        # Pre-construct COMPLETE replacement state lists BEFORE touching self.* (P0-10: zero fallible allocations during swap!)
        next_cond = list(self.cond_outputs)
        next_non_cond = list(self.non_cond_outputs)
        next_inited = list(self.obj_inited)
        next_mem_step = list(self.mem_step)
        next_obs_step = list(self.obs_step)
        next_promo_cnt = list(self.promoted_count)
        next_tc = list(self.track_calls)
        next_rej = list(self.last_rejected)
        next_abs = list(self.absent_streak)
        next_pend = list(self._pending_promo)
        next_ia = list(self.init_area)
        next_zm = list(self.last_z_med)
        next_ltm = list(self.last_trusted_mask)
        next_ltd = list(self.last_trusted_depth)
        next_rsn = list(self.last_mask_reasons)
        for m in m_list:
            st = staged[m]
            next_cond[m] = st["cond"]
            next_non_cond[m] = st["non_cond"]
            if not st["valid"]:
                next_inited[m] = False
                next_mem_step[m] = 0
                next_obs_step[m] = 0
                next_promo_cnt[m] = 0
                next_tc[m] = 0
                next_rej[m] = True
                next_abs[m] = 0
                next_pend[m] = None
                next_zm[m] = None
                next_ltm[m] = None
                next_ltd[m] = None
                next_rsn[m] = "ABSENT"
            else:
                next_inited[m] = True
                next_mem_step[m] = 1
                next_obs_step[m] = 1
                next_promo_cnt[m] = 0
                next_tc[m] = 0
                next_rej[m] = False
                next_abs[m] = 0
                next_pend[m] = None
                next_ia[m] = st["init_area"]
                next_ltm[m] = st["trusted_mask"]
                next_ltd[m] = st["trusted_depth"]
                # Explicitly clear stale last_z_med when depth is not supplied on reinit!
                next_zm[m] = float(st["z_med"]) if st["z_med"] is not None else None
                next_rsn[m] = "PRESENT"
        # P0-H2 / P1-3: Reconcile existing objects' historical trusted & pending masks against newly committed entrants
        # inside the SAME atomic transaction when reconcile_incumbents=True (deferred by joint SAM+tracker tx until geometry succeeds!).
        if reconcile_incumbents:
            committed_ent_union: Optional[np.ndarray] = None
            committed_ent_ids: set = set()
            for m in m_list:
                st = staged[m]
                if st["valid"] and st["trusted_mask"] is not None:
                    committed_ent_ids.add(m)
                    eb = st["trusted_mask"] > 0
                    committed_ent_union = eb.copy() if committed_ent_union is None else (committed_ent_union | eb)
            self._reconcile_incumbents_in_state(next_ltm, next_pend, committed_ent_ids, committed_ent_union)
            if committed_ent_union is not None:
                for k_e in range(self.K_obj):
                    if k_e not in committed_ent_ids and next_ltd[k_e] is not None:
                        if next_ltm[k_e] is None:
                            next_ltd[k_e] = None
                        elif next_ltd[k_e].shape == committed_ent_union.shape:
                            ltd_re = np.where(next_ltm[k_e] > 0, next_ltd[k_e], np.float32(0.0))
                            ltd_re.setflags(write=False)
                            next_ltd[k_e] = ltd_re
        # Phase 2 (Single Atomic Reference Swap): ZERO window between clocks, banks, and metadata (P0-H)!
        next_state = {
            "cond_outputs": next_cond,
            "non_cond_outputs": next_non_cond,
            "obj_inited": next_inited,
            "mem_step": next_mem_step,
            "obs_step": next_obs_step,
            "promoted_count": next_promo_cnt,
            "track_calls": next_tc,
            "last_rejected": next_rej,
            "absent_streak": next_abs,
            "_pending_promo": next_pend,
            "init_area": next_ia,
            "last_z_med": next_zm,
            "last_trusted_mask": next_ltm,
            "last_trusted_depth": next_ltd,
            "last_mask_reasons": next_rsn,
        }
        self._state = next_state
        return out

    def _regen_owned_memory_and_ptr(
        self,
        vision_feats: list,
        vision_pos_embeds: list,
        feat_sizes: list,
        own_u8: np.ndarray,
        own_t: torch.Tensor,
        H: int,
        W: int,
        is_mask_from_pts: bool = False,
    ) -> dict:
        """Regenerate BOTH spatial memory and presence-conditioned obj_ptr strictly from the final owned binary mask.

        Avoids upstream SAM2 `_use_mask_as_output` returning `no_obj_ptr` on mask-only conditioning by supplying an
        interior positive point inside `own_u8` alongside `mask_downsample(own_bin_hi)` to `_forward_sam_heads`.
        If the model still yields `no_obj_ptr` for a non-empty mask, sets `skip_obj_ptr=True` so memory attention
        retains valid owned spatial memory without attending to an absence pointer.
        """
        own_hi = F.interpolate(
            own_t.float()[None, None], size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False,
        )
        own_bin_hi = (own_hi > 0.5).float()
        if hasattr(self.model, "_forward_sam_heads") and hasattr(self.model, "mask_downsample"):
            pix_feat = vision_feats[-1].permute(1, 2, 0).view(-1, self.model.hidden_dim, *feat_sizes[-1])
            hi_res = (
                [x.permute(1, 2, 0).view(x.size(1), x.size(2), *s) for x, s in zip(vision_feats[:-1], feat_sizes[:-1])]
                if len(vision_feats) > 1
                else None
            )
            dist = cv2.distanceTransform(own_u8.astype(np.uint8), cv2.DIST_L2, 5)
            py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
            sx, sy = float(self.img_size) / float(W), float(self.img_size) / float(H)
            pts = torch.tensor([[[px * sx, py * sy]]], device=self.device, dtype=torch.float32)
            lbls = torch.tensor([[1]], device=self.device, dtype=torch.int32)
            hr_owned = own_bin_hi * 20.0 - 10.0
            lr_owned = F.interpolate(
                hr_owned, size=(self.img_size // 4, self.img_size // 4),
                mode="bilinear", align_corners=False, antialias=True,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, _, _, _, ptr_re, sc_re = self.model._forward_sam_heads(
                    backbone_features=pix_feat,
                    point_inputs={"point_coords": pts, "point_labels": lbls},
                    mask_inputs=self.model.mask_downsample(own_bin_hi),
                    high_res_features=hi_res,
                    multimask_output=False,
                )
                # Ensure spatial memory presence matches the accepted non-empty owned mask (NEVER add
                # `no_obj_embed_spatial` when encoding a verified positive mask, even if head logit <= 0!).
                sc_mem_enc = (
                    torch.where(sc_re > 0.0, sc_re, torch.full_like(sc_re, 10.0))
                    if bool(own_u8.any())
                    else sc_re
                )
                mm_feats, mm_pos = self.model._encode_new_memory(
                    current_vision_feats=vision_feats,
                    feat_sizes=feat_sizes,
                    pred_masks_high_res=hr_owned,
                    object_score_logits=sc_mem_enc,
                    is_mask_from_pts=is_mask_from_pts,
                )
            pred_lr = self._mask_out_non_owned_logits(lr_owned.float(), own_t).to(dtype=lr_owned.dtype)
            obj_ptr_out = ptr_re
            obj_sc_out = sc_re
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_re = self.model.track_step(
                    frame_idx=0, is_init_cond_frame=True,
                    current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes, point_inputs=None, mask_inputs=own_bin_hi,
                    output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                    num_frames=1, track_in_reverse=False, run_mem_encoder=True,
                )
            mm_feats = out_re["maskmem_features"]
            mm_pos = out_re["maskmem_pos_enc"]
            pred_lr = self._mask_out_non_owned_logits(out_re["pred_masks"].float(), own_t).to(dtype=out_re["pred_masks"].dtype)
            obj_ptr_out = out_re["obj_ptr"]
            obj_sc_out = out_re["object_score_logits"]

        skip_ptr = False
        if bool(own_u8.any()):
            if float(obj_sc_out.float().min().item()) <= 0.0:
                skip_ptr = True
            elif hasattr(self.model, "no_obj_ptr"):
                no_ptr = self.model.no_obj_ptr.float().flatten()
                if obj_ptr_out.numel() == no_ptr.numel() and torch.allclose(obj_ptr_out.float().flatten(), no_ptr, atol=1e-4):
                    skip_ptr = True
        return {
            "maskmem_features": mm_feats,
            "maskmem_pos_enc": mm_pos,
            "pred_masks": pred_lr,
            "obj_ptr": obj_ptr_out,
            "object_score_logits": obj_sc_out,
            "skip_obj_ptr": skip_ptr,
        }

    @torch.inference_mode()
    def init_object_from_mask(
        self, m: int, rgb_u8: np.ndarray, mask_u8: np.ndarray, frame_id: int = 0
    ) -> np.ndarray:
        m_bin = (mask_u8 > 0).astype(np.uint8)
        area_m = int(m_bin.sum())
        if area_m < 16:
            # Empty/degenerate entry mask: atomically clear via single reference swap!
            ns = self.snapshot_state()
            ns["cond_outputs"][m] = {}
            ns["non_cond_outputs"][m] = {}
            ns["obj_inited"][m] = False
            ns["mem_step"][m] = 0
            ns["obs_step"][m] = 0
            ns["promoted_count"][m] = 0
            ns["track_calls"][m] = 0
            ns["last_rejected"][m] = True
            ns["absent_streak"][m] = 0
            ns["_pending_promo"][m] = None
            ns["last_z_med"][m] = None
            ns["last_trusted_mask"][m] = None
            ns["last_mask_reasons"][m] = "ABSENT"
            empty_ret = np.zeros_like(m_bin, dtype=np.uint8)
            self._state = ns
            return empty_ret
        H, W = m_bin.shape[:2]
        vision_feats, vision_pos_embeds, feat_sizes = self.encode_frame(rgb_u8, frame_id=frame_id)
        own_t = torch.from_numpy(m_bin > 0).to(self.device)
        mem_entry = self._regen_owned_memory_and_ptr(
            vision_feats, vision_pos_embeds, feat_sizes, m_bin, own_t, H, W, is_mask_from_pts=False
        )
        if not self._is_valid_mem_entry(mem_entry):
            # P1-3: Allocate replacement state AND return mask BEFORE atomic swap (zero mutation on OOM!).
            ns = self.snapshot_state()
            ns["cond_outputs"][m] = {}
            ns["non_cond_outputs"][m] = {}
            ns["obj_inited"][m] = False
            ns["mem_step"][m] = 0
            ns["obs_step"][m] = 0
            ns["init_area"][m] = 2000.0
            ns["promoted_count"][m] = 0
            ns["track_calls"][m] = 0
            ns["last_rejected"][m] = True
            ns["absent_streak"][m] = 0
            ns["_pending_promo"][m] = None
            ns["last_z_med"][m] = None
            ns["last_trusted_mask"][m] = None
            ns["last_trusted_depth"][m] = None
            ns["last_mask_reasons"][m] = "ABSENT"
            empty_ret = np.zeros_like(m_bin, dtype=np.uint8)
            self._state = ns
            return empty_ret
        ns = self.snapshot_state()
        ns["cond_outputs"][m] = {0: mem_entry}
        ns["non_cond_outputs"][m] = {}
        ns["obj_inited"][m] = True
        ns["mem_step"][m] = 1
        ns["obs_step"][m] = 1
        ns["promoted_count"][m] = 0
        ns["track_calls"][m] = 0
        ns["last_rejected"][m] = False
        ns["absent_streak"][m] = 0
        ns["_pending_promo"][m] = None
        ns["init_area"][m] = max(400.0, float(area_m))
        ns["last_z_med"][m] = None
        ns["last_trusted_mask"][m] = m_bin.copy()
        ns["last_trusted_depth"][m] = None
        ns["last_mask_reasons"][m] = "PRESENT"
        # P1-3: Apply shared incumbent reconciliation on single-mask init as well!
        self._reconcile_incumbents_in_state(
            ns["last_trusted_mask"], ns["_pending_promo"], {m}, m_bin > 0
        )
        self._state = ns
        return m_bin

    @torch.inference_mode()
    def init_object_from_bbox(
        self, m: int, rgb_u8: np.ndarray, bbox_xyxy: Tuple[float, float, float, float], frame_id: int = 0
    ) -> np.ndarray:
        """Zero-CAD-Leakage Frame-0 mask prediction directly from RGB + 2D box `[x0, y0, x1, y1]`!
        Staged atomically: encodes & validates BEFORE mutating any existing object banks!
        """
        H, W = rgb_u8.shape[:2]
        vision_feats, vision_pos_embeds, feat_sizes = self.encode_frame(rgb_u8, frame_id=frame_id)
        x0, y0, x1, y1 = bbox_xyxy
        sx = float(self.img_size) / float(W)
        sy = float(self.img_size) / float(H)
        # SAM2 box prompt format: 2 corners with labels [2, 3]
        pts = torch.tensor([[[x0 * sx, y0 * sy], [x1 * sx, y1 * sy]]], device=self.device, dtype=torch.float32)
        lbls = torch.tensor([[2, 3]], device=self.device, dtype=torch.int32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.track_step(
                frame_idx=0, is_init_cond_frame=True,
                current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes, point_inputs={"point_coords": pts, "point_labels": lbls},
                mask_inputs=None,
                output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                num_frames=1, track_in_reverse=False, run_mem_encoder=True,
            )
        pred_hi = F.interpolate(out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        mask_u8 = (pred_hi > 0.0).to(torch.uint8).cpu().numpy()
        ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
        ix1, iy1 = min(W, int(round(x1))), min(H, int(round(y1)))
        bbox_area = max(1.0, float((ix1 - ix0) * (iy1 - iy0)))
        in_box_0 = float(mask_u8[iy0:iy1, ix0:ix1].sum())
        if in_box_0 < 0.15 * bbox_area:
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            pts_c = torch.tensor(
                [[[x0 * sx, y0 * sy], [x1 * sx, y1 * sy], [cx * sx, cy * sy]]],
                device=self.device, dtype=torch.float32,
            )
            lbls_c = torch.tensor([[2, 3, 1]], device=self.device, dtype=torch.int32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_c = self.model.track_step(
                    frame_idx=0, is_init_cond_frame=True,
                    current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes, point_inputs={"point_coords": pts_c, "point_labels": lbls_c},
                    mask_inputs=None,
                    output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                    num_frames=1, track_in_reverse=False, run_mem_encoder=True,
                )
            pred_c = F.interpolate(out_c["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            mask_c = (pred_c > 0.0).to(torch.uint8).cpu().numpy()
            in_box_c = float(mask_c[iy0:iy1, ix0:ix1].sum())
            tot_c = max(1.0, float(mask_c.sum()))
            if (in_box_c > in_box_0) and (in_box_c / tot_c >= 0.70):
                out = out_c
                mask_u8 = mask_c
        area_b = int(mask_u8.sum())
        if area_b < 16:
            # P1-3: Preallocate replacement state AND empty return mask BEFORE atomic swap (zero mutation on OOM!).
            ns = self.snapshot_state()
            ns["cond_outputs"][m] = {}
            ns["non_cond_outputs"][m] = {}
            ns["obj_inited"][m] = False
            ns["mem_step"][m] = 0
            ns["obs_step"][m] = 0
            ns["init_area"][m] = 2000.0
            ns["promoted_count"][m] = 0
            ns["track_calls"][m] = 0
            ns["last_rejected"][m] = True
            ns["absent_streak"][m] = 0
            ns["_pending_promo"][m] = None
            ns["last_z_med"][m] = None
            ns["last_trusted_mask"][m] = None
            ns["last_mask_reasons"][m] = "ABSENT"
            empty_ret_b = np.zeros((H, W), dtype=np.uint8)
            self._state = ns
            return empty_ret_b
        bbox_skip_ptr = False
        bbox_mm_feats = out["maskmem_features"]
        bbox_mm_pos = out["maskmem_pos_enc"]
        if float(out["object_score_logits"].float().min().item()) <= 0.0:
            bbox_skip_ptr = True
        elif hasattr(self.model, "no_obj_ptr"):
            no_ptr_b = self.model.no_obj_ptr.float().flatten()
            if out["obj_ptr"].numel() == no_ptr_b.numel() and torch.allclose(out["obj_ptr"].float().flatten(), no_ptr_b, atol=1e-4):
                bbox_skip_ptr = True
        if bbox_skip_ptr and hasattr(self.model, "_encode_new_memory"):
            hr_b = out.get("pred_masks_high_res")
            if hr_b is None:
                hr_b = F.interpolate(out["pred_masks"].float(), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bbox_mm_feats, bbox_mm_pos = self.model._encode_new_memory(
                    current_vision_feats=vision_feats,
                    feat_sizes=feat_sizes,
                    pred_masks_high_res=hr_b,
                    object_score_logits=torch.full_like(out["object_score_logits"], 10.0),
                    is_mask_from_pts=True,
                )
        mem_entry_b = {
            "maskmem_features": bbox_mm_feats,
            "maskmem_pos_enc": bbox_mm_pos,
            "pred_masks": out["pred_masks"],
            "obj_ptr": out["obj_ptr"],
            "object_score_logits": out["object_score_logits"],
            "skip_obj_ptr": bbox_skip_ptr,
        }
        if not self._is_valid_mem_entry(mem_entry_b):
            ns = self.snapshot_state()
            ns["cond_outputs"][m] = {}
            ns["non_cond_outputs"][m] = {}
            ns["obj_inited"][m] = False
            ns["mem_step"][m] = 0
            ns["obs_step"][m] = 0
            ns["init_area"][m] = 2000.0
            ns["promoted_count"][m] = 0
            ns["track_calls"][m] = 0
            ns["last_rejected"][m] = True
            ns["absent_streak"][m] = 0
            ns["_pending_promo"][m] = None
            ns["last_z_med"][m] = None
            ns["last_trusted_mask"][m] = None
            ns["last_trusted_depth"][m] = None
            ns["last_mask_reasons"][m] = "ABSENT"
            empty_ret_b = np.zeros((H, W), dtype=np.uint8)
            self._state = ns
            return empty_ret_b
        ns = self.snapshot_state()
        ns["cond_outputs"][m] = {0: mem_entry_b}
        ns["non_cond_outputs"][m] = {}
        ns["obj_inited"][m] = True
        ns["mem_step"][m] = 1
        ns["obs_step"][m] = 1
        ns["promoted_count"][m] = 0
        ns["track_calls"][m] = 0
        ns["last_rejected"][m] = False
        ns["absent_streak"][m] = 0
        ns["_pending_promo"][m] = None
        ns["init_area"][m] = max(400.0, float(area_b))
        ns["last_z_med"][m] = None
        ns["last_trusted_mask"][m] = mask_u8.copy()
        ns["last_trusted_depth"][m] = None
        ns["last_mask_reasons"][m] = "PRESENT"
        # P1-3: Apply shared incumbent reconciliation on single-bbox init as well!
        self._reconcile_incumbents_in_state(
            ns["last_trusted_mask"], ns["_pending_promo"], {m}, mask_u8 > 0
        )
        self._state = ns
        return mask_u8

    def _mask_out_non_owned_logits(
        self, logits_4d: torch.Tensor, owned_hw: torch.Tensor
    ) -> torch.Tensor:
        """Clamp logits outside final owned mask to <= -10.0 so output, stored pred_masks, and memory agree 100%."""
        oh, ow = logits_4d.shape[-2], logits_4d.shape[-1]
        owned_resized = F.interpolate(
            owned_hw.float()[None, None], size=(oh, ow), mode="nearest"
        ) > 0.5
        neg_floor = torch.full_like(logits_4d, -10.0)
        return torch.where(owned_resized, logits_4d, torch.minimum(logits_4d, neg_floor))

    @staticmethod
    def _validate_promotion_mask(
        pm_p: np.ndarray,
        pm_ord: np.ndarray,
        depth_m: np.ndarray,
        H: int,
        W: int,
    ) -> Tuple[bool, np.ndarray]:
        """Strengthened causal RGB-D whole-object self-healing gate:
        Requires connected component touching pm_ord, >=60% valid depth coverage on new_ring,
        seam depth continuity, and tight depth median/IQR agreement.
        """
        ord_bool = pm_ord > 0
        area = float(ord_bool.sum())
        if area < 140.0 or not pm_p.any():
            return False, pm_p
        # 1. Keep ONLY connected components touching original mask (blocks disconnected background/hand blobs!)
        n_cc, labels = cv2.connectedComponents(pm_p.astype(np.uint8), connectivity=8)
        touch_ids = np.unique(labels[ord_bool])
        touch_ids = touch_ids[touch_ids > 0]
        if touch_ids.size == 0:
            return False, pm_p
        pm_conn = np.isin(labels, touch_ids)
        a_prb = float(pm_conn.sum())
        cov = float((pm_conn & ord_bool).sum()) / max(1.0, area)
        if not (max(600.0, 2.0 * area) <= a_prb <= min(12.0 * area, 0.12 * float(H * W))):
            return False, pm_conn
        if cov < 0.85:
            return False, pm_conn

        new_ring = pm_conn & (~ord_bool)
        ring_px = int(new_ring.sum())
        if ring_px < 100:
            return False, pm_conn

        valid_d_map = (depth_m > 0.08) & (depth_m < 3.0)
        d_cur = depth_m[ord_bool & valid_d_map]
        d_new = depth_m[new_ring & valid_d_map]
        # Require >=60% valid depth coverage across new_ring (never pass a mostly-invalid ring with just 50 px!)
        if d_cur.size < 25 or d_new.size < 50 or float(d_new.size) < 0.60 * float(ring_px):
            return False, pm_conn

        z_cur = float(np.median(d_cur))
        z_new = float(np.median(d_new))
        iqr_new = float(np.percentile(d_new, 75) - np.percentile(d_new, 25))
        if abs(z_new - z_cur) >= 0.028 or iqr_new >= 0.060:
            return False, pm_conn

        # Seam depth continuity directly adjacent to pm_ord
        k5 = np.ones((5, 5), np.uint8)
        seam = (cv2.dilate(ord_bool.astype(np.uint8), k5, iterations=1) > 0) & new_ring & valid_d_map
        if int(seam.sum()) >= 15:
            z_seam = float(np.median(depth_m[seam]))
            if abs(z_seam - z_cur) >= 0.024:
                return False, pm_conn

        return True, pm_conn

    @staticmethod
    def _is_rival_truly_moved(
        r_prev_b: np.ndarray,
        r_active_b: np.ndarray,
        r_omitted: np.ndarray,
        min_cred_r: int,
        depth_m: Optional[np.ndarray],
        d_ok_np: Optional[np.ndarray],
        zr_hist: Optional[float],
        zr_ref: Optional[float],
        ltd_r: Optional[np.ndarray],
    ) -> bool:
        """P0-6: Conservative depth-corroborated rival movement check shared across Phase 3 & Phase 4.
        - Requires MEASURED destination depth support (`dok == True`, within 45 mm of historical depth) — never
          counts unmeasured/zero depth or distant background (`0.600 m` / `0.900 m`) as physical movement!
        - Checks unchanged historical surface (`last_trusted_depth`) on omitted pixels unconditionally (no 85%
          purity cliff!), exempting ONLY degenerate locally-flat uniform depth planes where foreground & local
          background share identical constant depth (`< 12 mm` contrast & internal spread) with >=98% pure destination.
        """
        r_prev_area = int(r_prev_b.sum())
        if r_prev_area < 32 or (not bool(r_omitted.any())):
            return False
        H, W = r_prev_b.shape
        n_raw_r = int(r_active_b.sum())
        if n_raw_r < min_cred_r:
            return False
        has_d = (depth_m is not None) and (d_ok_np is not None)
        r_phys_b = r_active_b
        if has_d and (zr_hist is not None):
            ys_ra0, xs_ra0 = np.nonzero(r_active_b)
            d_ra0 = depth_m[ys_ra0, xs_ra0]
            dok_ra0 = d_ok_np[ys_ra0, xs_ra0]
            keep_ra0 = dok_ra0 & (np.abs(d_ra0 - float(zr_hist)) <= 0.045)
            if (zr_ref is not None) and (abs(float(zr_ref) - float(zr_hist)) <= 0.060):
                keep_ra0 = keep_ra0 | (dok_ra0 & (np.abs(d_ra0 - float(zr_ref)) <= 0.045))
            r_phys_b = np.zeros((H, W), dtype=bool)
            if bool(keep_ra0.any()):
                r_phys_b[ys_ra0[keep_ra0], xs_ra0[keep_ra0]] = True
        n_phys_r = int(r_phys_b.sum())
        if (n_phys_r < min_cred_r) or (float(n_phys_r) < 0.70 * float(max(1, n_raw_r))):
            return False
        n_out_r = int((r_phys_b & (~r_prev_b)).sum())
        ys_rp, xs_rp = np.nonzero(r_prev_b)
        ys_ra, xs_ra = np.nonzero(r_phys_b)
        c_shift_r = math.hypot(float(xs_ra.mean() - xs_rp.mean()), float(ys_ra.mean() - ys_rp.mean()))
        if not ((c_shift_r >= 0.45 * math.sqrt(float(r_prev_area))) and (n_out_r >= int(0.45 * float(r_prev_area)))):
            return False
        if has_d and (ltd_r is not None) and (ltd_r.shape == depth_m.shape):
            ys_om, xs_om = np.nonzero(r_omitted)
            ltd_om = ltd_r[ys_om, xs_om]
            dok_om = d_ok_np[ys_om, xs_om]
            meas_om = (ltd_om > 0.08) & dok_om
            if int(meas_om.sum()) >= 16:
                d_om = depth_m[ys_om[meas_om], xs_om[meas_om]]
                ltd_m = ltd_om[meas_om]
                unch_frac = float(np.mean(np.abs(d_om - ltd_m) <= 0.015))
                if unch_frac >= 0.40:
                    # P0-6: Fail-closed flat-background exemption! ONLY exempt when >= 16 valid background-ring pixels
                    # affirmatively confirm a locally uniform flat depth plane (`>= 90%` within 12 mm of `ltd_m`)!
                    # Insufficient background measurements (< 16 samples) MUST preserve historical ownership!
                    pure_dest = float(n_phys_r) >= 0.98 * float(max(1, n_raw_r))
                    ltd_spread = float(np.percentile(ltd_m, 90) - np.percentile(ltd_m, 10))
                    flat_bg_confirmed = False
                    if pure_dest and (ltd_spread < 0.012):
                        dil_prev = cv2.dilate(r_prev_b.astype(np.uint8), np.ones((9, 9), dtype=np.uint8), iterations=1) > 0
                        bg_ring = dil_prev & (~r_prev_b) & (~r_active_b) & d_ok_np
                        if int(bg_ring.sum()) >= 16:
                            d_bg_ring = depth_m[bg_ring]
                            z_ltd_med = float(np.median(ltd_m))
                            z_bg_ring = float(np.median(d_bg_ring))
                            flat_bg_confirmed = (
                                (float(np.mean(np.abs(d_bg_ring - z_ltd_med) < 0.012)) >= 0.90)
                                and (float(np.mean(np.abs(ltd_m - z_bg_ring) < 0.012)) >= 0.90)
                            )
                    if not flat_bg_confirmed:
                        return False
        return True

    @staticmethod
    def _validate_confirmation_mask(
        pm_p: np.ndarray,
        pend: dict,
        depth_m: np.ndarray,
        H: int,
        W: int,
        ord_mask: Optional[np.ndarray] = None,
        prompt_xy: Optional[Tuple[int, int]] = None,
        motion_xy: Optional[Tuple[float, float]] = None,
    ) -> Tuple[bool, np.ndarray]:
        """2nd-frame causal confirmation of a provisional promotion (P0-5 hardened):
        - NEVER self-justifies displacement using candidate-derived centroid shifts!
        - Requires current owned prompt evidence (positive click containment + ordinary-mask overlap when available).
        - Validates direct overlap with provisional mask (accepts genuine +16 px moving 40x30 target at IoU=0.43),
          or motion-compensated overlap using ONLY an independently estimated displacement vector (external motion_xy
          or ordinary-mask displacement), plus strict depth/area continuity.
        """
        pend_mask = pend["mask"] > 0
        if not pm_p.any() or not pend_mask.any():
            return False, pm_p
        a_prev = float(pend["area"])
        py_p, px_p = np.nonzero(pend_mask)
        r_prev = float(np.sqrt(max(1.0, a_prev)))
        max_shift = max(24.0, 0.55 * r_prev)

        ord_bool = (ord_mask > 0) if (ord_mask is not None) else None
        ord_area = float(ord_bool.sum()) if (ord_bool is not None) else 0.0

        # Compute independent motion vector strictly from external motion_xy OR ordinary-mask centroid delta!
        ind_motion: Optional[Tuple[float, float]] = None
        if motion_xy is not None:
            ind_motion = (float(motion_xy[0]), float(motion_xy[1]))
        elif ord_bool is not None and ord_area >= 32.0 and pend.get("ord_mask") is not None:
            p_ord = pend["ord_mask"] > 0
            if int(p_ord.sum()) >= 32:
                oy1, ox1 = np.nonzero(ord_bool)
                oy0, ox0 = np.nonzero(p_ord)
                ind_motion = (float(ox1.mean() - ox0.mean()), float(oy1.mean() - oy0.mean()))

        # Select ONLY the SINGLE connected component anchored on the positive click (blocks disconnected neighbor inclusion!)
        n_cc, labels = cv2.connectedComponents(pm_p.astype(np.uint8), connectivity=8)
        if prompt_xy is not None:
            px_i = int(np.clip(round(prompt_xy[0]), 0, W - 1))
            py_i = int(np.clip(round(prompt_xy[1]), 0, H - 1))
            exact_lbl = int(labels[py_i, px_i])
            if exact_lbl > 0:
                sel_lbl = exact_lbl
            else:
                # Allow only a 1-px click tolerance (3x3), picking strictly the SINGLE nearest positive label!
                y0_c, y1_c = max(0, py_i - 1), min(H, py_i + 2)
                x0_c, x1_c = max(0, px_i - 1), min(W, px_i + 2)
                patch = labels[y0_c:y1_c, x0_c:x1_c]
                py_loc, px_loc = np.nonzero(patch > 0)
                if py_loc.size == 0:
                    # Candidate excludes the positive click placed on the target -> reject neighbor switch!
                    return False, pm_p
                d2 = (py_loc + y0_c - py_i) ** 2 + (px_loc + x0_c - px_i) ** 2
                best_k = int(np.argmin(d2))
                sel_lbl = int(patch[py_loc[best_k], px_loc[best_k]])
            pm_conn = (labels == sel_lbl)
        else:
            ov_ids = np.unique(labels[pend_mask])
            ov_ids = ov_ids[ov_ids > 0]
            if ov_ids.size > 0:
                # Pick strictly the single component with largest overlap with provisional mask
                best_lbl = max(ov_ids.tolist(), key=lambda lid: int(((labels == lid) & pend_mask).sum()))
                pm_conn = (labels == best_lbl)
            elif ord_bool is not None and ord_area >= 32.0 and ind_motion is not None:
                ov_ord = np.unique(labels[ord_bool])
                ov_ord = ov_ord[ov_ord > 0]
                if ov_ord.size == 0:
                    return False, pm_p
                best_lbl = max(ov_ord.tolist(), key=lambda lid: int(((labels == lid) & ord_bool).sum()))
                pm_conn = (labels == best_lbl)
            else:
                return False, pm_p

        a_now = float(pm_conn.sum())
        if not (0.60 * a_prev <= a_now <= 1.65 * a_prev and a_now <= 0.12 * float(H * W)):
            return False, pm_conn

        # Require overlap with current ordinary mask when ordinary mask is present (blocks neighboring identity!)
        if ord_bool is not None and ord_area >= 32.0:
            ov_ord_px = float((pm_conn & ord_bool).sum())
            if ov_ord_px < max(16.0, 0.20 * min(a_now, ord_area)):
                return False, pm_conn

        inter = float((pm_conn & pend_mask).sum())
        union = float((pm_conn | pend_mask).sum())
        iou = inter / max(1.0, union)
        min_cov = inter / max(1.0, min(a_now, a_prev))
        spatial_ok = (iou >= 0.28) or (min_cov >= 0.42)
        if (not spatial_ok) and (ind_motion is not None):
            # Motion-compensated IoU STRICTLY using independently estimated motion (NEVER candidate-derived!)
            dx, dy = ind_motion
            shift_px = float(np.hypot(dx, dy))
            if shift_px <= max_shift:
                idx_x = np.round(px_p + dx).astype(np.int32)
                idx_y = np.round(py_p + dy).astype(np.int32)
                inb = (idx_x >= 0) & (idx_x < W) & (idx_y >= 0) & (idx_y < H)
                warped_prev = np.zeros((H, W), dtype=bool)
                warped_prev[idx_y[inb], idx_x[inb]] = True
                w_inter = float((pm_conn & warped_prev).sum())
                w_union = float((pm_conn | warped_prev).sum())
                w_iou = w_inter / max(1.0, w_union)
                if w_iou >= 0.55 and (0.70 * a_prev <= a_now <= 1.45 * a_prev):
                    spatial_ok = True
        if not spatial_ok:
            return False, pm_conn

        valid_d = (depth_m > 0.08) & (depth_m < 3.0)
        d_now = depth_m[pm_conn & valid_d]
        if d_now.size < 50 or float(d_now.size) < 0.60 * a_now:
            return False, pm_conn
        z_now = float(np.median(d_now))
        iqr_now = float(np.percentile(d_now, 75) - np.percentile(d_now, 25))
        if abs(z_now - float(pend["z_med"])) >= 0.045 or iqr_now >= 0.060:
            return False, pm_conn
        return True, pm_conn

    def _build_obj_memory_tensors(
        self, m: int, fi: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Build exact per-object (memory, memory_pos, num_obj_ptr_tokens) matching upstream SAM2Base:524-665
        while keeping model.num_maskmem untouched at trained=7 so conditioning always uses trained slot 6!
        """
        mdl = self.model
        C = mdl.hidden_dim
        num_frames = fi + 1
        cond_outputs = self.cond_outputs[m]
        non_cond_outputs = self.non_cond_outputs[m]
        selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
            fi, cond_outputs, mdl.max_cond_frames_in_attn
        )
        t_pos_and_prevs = [(0, out) for out in selected_cond_outputs.values()]
        stride = 1 if mdl.training else mdl.memory_temporal_stride_for_eval
        for t_pos in range(1, mdl.num_maskmem):
            t_rel = mdl.num_maskmem - t_pos
            if t_rel == 1:
                prev_frame_idx = fi - 1
            else:
                prev_frame_idx = ((fi - 2) // stride) * stride - (t_rel - 2) * stride
            out = non_cond_outputs.get(prev_frame_idx, None)
            if out is None:
                out = unselected_cond_outputs.get(prev_frame_idx, None)
            t_pos_and_prevs.append((t_pos, out))

        to_cat_memory, to_cat_memory_pos_embed = [], []
        for t_pos, prev in t_pos_and_prevs:
            if prev is None:
                continue
            feats = prev["maskmem_features"].to(device, non_blocking=True)
            to_cat_memory.append(feats.flatten(2).permute(2, 0, 1))
            maskmem_enc = prev["maskmem_pos_enc"][-1].to(device)
            maskmem_enc = maskmem_enc.flatten(2).permute(2, 0, 1)
            maskmem_enc = maskmem_enc + mdl.maskmem_tpos_enc[mdl.num_maskmem - t_pos - 1]
            to_cat_memory_pos_embed.append(maskmem_enc)

        num_obj_ptr_tokens = 0
        if mdl.use_obj_ptrs_in_encoder:
            max_obj_ptrs_in_encoder = min(num_frames, mdl.max_obj_ptrs_in_encoder)
            if (not mdl.training) and mdl.only_obj_ptrs_in_the_past_for_eval:
                ptr_cond_outputs = {t: out for t, out in selected_cond_outputs.items() if t <= fi}
            else:
                ptr_cond_outputs = selected_cond_outputs
            pos_and_ptrs = [
                (((fi - t) if mdl.use_signed_tpos_enc_to_obj_ptrs else abs(fi - t)), out["obj_ptr"])
                for t, out in ptr_cond_outputs.items()
                if not out.get("skip_obj_ptr", False)
            ]
            for t_diff in range(1, max_obj_ptrs_in_encoder):
                t = fi - t_diff
                if t < 0:
                    break
                out = non_cond_outputs.get(t, unselected_cond_outputs.get(t, None))
                if out is not None and (not out.get("skip_obj_ptr", False)):
                    pos_and_ptrs.append((t_diff, out["obj_ptr"]))
            if len(pos_and_ptrs) > 0:
                pos_list, ptrs_list = zip(*pos_and_ptrs)
                obj_ptrs = torch.stack(ptrs_list, dim=0)  # (P, 1, C)
                if mdl.add_tpos_enc_to_obj_ptrs:
                    t_diff_max = max(1, max_obj_ptrs_in_encoder - 1)
                    tpos_dim = C if mdl.proj_tpos_enc_in_obj_ptrs else mdl.mem_dim
                    obj_pos = torch.tensor(pos_list, device=device)
                    obj_pos = get_1d_sine_pe(obj_pos / t_diff_max, dim=tpos_dim)
                    obj_pos = mdl.obj_ptr_tpos_proj(obj_pos)
                    obj_pos = obj_pos.unsqueeze(1).expand(-1, 1, mdl.mem_dim)
                else:
                    obj_pos = obj_ptrs.new_zeros(len(pos_list), 1, mdl.mem_dim)
                if mdl.mem_dim < C:
                    obj_ptrs = obj_ptrs.reshape(-1, 1, C // mdl.mem_dim, mdl.mem_dim)
                    obj_ptrs = obj_ptrs.permute(0, 2, 1, 3).flatten(0, 1)
                    obj_pos = obj_pos.repeat_interleave(C // mdl.mem_dim, dim=0)
                to_cat_memory.append(obj_ptrs)
                to_cat_memory_pos_embed.append(obj_pos)
                num_obj_ptr_tokens = int(obj_ptrs.shape[0])

        memory = torch.cat(to_cat_memory, dim=0)
        memory_pos = torch.cat(to_cat_memory_pos_embed, dim=0)
        return memory, memory_pos, num_obj_ptr_tokens

    @torch.inference_mode()
    def track_objects(
        self,
        rgb_u8: np.ndarray,
        obj_ids: Optional[List[int]] = None,
        frame_id: int = -1,
        depth_m: Optional[np.ndarray] = None,
        entrant_masks: Optional[Dict[int, np.ndarray]] = None,
        sync_stream: Optional[torch.cuda.Stream] = None,
    ) -> List[Optional[np.ndarray]]:
        """Propagate all initialized objects causally using ONE shared Hiera-Tiny image encode, with:
          1. Decode-first (`run_mem_encoder=False`), joint non-overlapping ownership across ALL ordinary
             masks, simultaneous promotions, AND same-frame entrants before memory encoding!
          2. Post-competition memory admission + masked `_encode_new_memory` so output masks, stored
             `pred_masks`, and encoded spatial memories agree 100%.
          3. Explicit rejection/absence (`last_rejected[m]=True`, empty mask) for `obj_score <= 0` or
             exploded masks, with monotonic observation clock `obj_step[m]` independent of admission.
          4. 2-step causally confirmed RGB-D whole-object self-healing (transient non-cond on probe frame,
             permanent conditioning only after causal confirmation on the following tracked observation).
        """
        H, W = rgb_u8.shape[:2]
        target_ids = [m for m in (obj_ids if obj_ids is not None else range(self.K_obj)) if self.obj_inited[m]]
        out_masks: List[Optional[np.ndarray]] = [None] * self.K_obj
        if not target_ids:
            # P1-3: Apply omitted-object absence continuity reset atomically even on explicit empty target sets (`obj_ids=[]`)!
            if hasattr(self, "absent_streak"):
                self.absent_streak = [0 if self.obj_inited[k] else int(self.absent_streak[k]) for k in range(self.K_obj)]
            return out_masks
        vision_feats, vision_pos_embeds, feat_sizes = self.encode_frame(rgb_u8, frame_id=frame_id)

        # Optional fixed pixel ownership of same-frame newly initialized entrants
        entrant_claim_t: Optional[torch.Tensor] = None
        entrant_claim_np: Optional[np.ndarray] = None
        if entrant_masks:
            e_union = np.zeros((H, W), dtype=bool)
            for em, em_u8 in entrant_masks.items():
                if em not in target_ids and em_u8 is not None:
                    e_union |= (em_u8 > 0)
            if e_union.any():
                entrant_claim_np = e_union
                entrant_claim_t = torch.from_numpy(e_union).to(self.device)

        # Phase 1: Decode ALL ordinary proposals WITHOUT encoding memory yet!
        # When K >= 2 on real SAM2Base, group objects with identical (L_mem, num_obj_ptr_tokens) into ONE batched
        # memory_attention(B=B_g) call AND ONE batched _forward_sam_heads(B=K) call (exact numerics, ~2x faster K=3!).
        max_fg_area = 0.45 * float(H * W)
        logits_ord: Dict[int, torch.Tensor] = {}
        raw_area_tensors_ord: List[torch.Tensor] = []
        outs_ord: Dict[int, dict] = {}
        score_tensors_ord: List[torch.Tensor] = []
        # Use _build_obj_memory_tensors + memory_attention + _forward_sam_heads for BOTH K=1 (singleton)
        # AND K>=2 (batched) whenever running on real SAM2Base, so `skip_obj_ptr` exclusion is honored
        # identically in singleton and multi-object attention (zero learned absence-pointer leakage)!
        can_batch_heads = (
            len(target_ids) >= 1
            and hasattr(self.model, "_prepare_memory_conditioned_features")
            and hasattr(self.model, "_forward_sam_heads")
            and hasattr(self.model, "_use_multimask")
        )
        can_batch_mem_attn = (
            can_batch_heads
            and hasattr(self.model, "memory_attention")
            and hasattr(self.model, "maskmem_tpos_enc")
            and hasattr(self.model, "num_maskmem")
            and int(self.model.num_maskmem) > 0
        )
        if can_batch_heads:
            B_ord = len(target_ids)
            pix_by_m: Dict[int, torch.Tensor] = {}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if can_batch_mem_attn:
                    C_hid = self.model.hidden_dim
                    Hf, Wf = feat_sizes[-1]
                    dev_f = vision_feats[-1].device
                    groups: Dict[Tuple[int, int], List[Tuple[int, torch.Tensor, torch.Tensor]]] = {}
                    for m in target_ids:
                        fi = self.mem_step[m]
                        mem_m, pos_m, n_ptr_m = self._build_obj_memory_tensors(m, fi, dev_f)
                        key = (int(mem_m.shape[0]), int(n_ptr_m))
                        groups.setdefault(key, []).append((m, mem_m, pos_m))
                    for (_, n_ptr_g), items in groups.items():
                        Bg = len(items)
                        mem_g = torch.cat([it[1] for it in items], dim=1)
                        pos_g = torch.cat([it[2] for it in items], dim=1)
                        curr_g = [vision_feats[-1].expand(-1, Bg, -1)]
                        curr_pos_g = [vision_pos_embeds[-1].expand(-1, Bg, -1)]
                        pix_g = self.model.memory_attention(
                            curr=curr_g,
                            curr_pos=curr_pos_g,
                            memory=mem_g,
                            memory_pos=pos_g,
                            num_obj_ptr_tokens=n_ptr_g,
                        )
                        pix_g = pix_g.permute(1, 2, 0).view(Bg, C_hid, Hf, Wf)
                        for gi, (m, _, _) in enumerate(items):
                            pix_by_m[m] = pix_g[gi : gi + 1]
                    pix_b = torch.cat([pix_by_m[m] for m in target_ids], dim=0)
                else:
                    pix_list = []
                    for m in target_ids:
                        fi = self.mem_step[m]
                        pix_m = self.model._prepare_memory_conditioned_features(
                            frame_idx=fi,
                            is_init_cond_frame=False,
                            current_vision_feats=vision_feats[-1:],
                            current_vision_pos_embeds=vision_pos_embeds[-1:],
                            feat_sizes=feat_sizes[-1:],
                            output_dict={"cond_frame_outputs": self.cond_outputs[m], "non_cond_frame_outputs": self.non_cond_outputs[m]},
                            num_frames=fi + 1,
                            track_in_reverse=False,
                        )
                        pix_list.append(pix_m)
                    pix_b = torch.cat(pix_list, dim=0)
                if len(vision_feats) > 1:
                    high_res_b = [
                        x.expand(-1, B_ord, -1).permute(1, 2, 0).view(B_ord, x.size(2), *s)
                        for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
                    ]
                else:
                    high_res_b = None
                multimask_out = self.model._use_multimask(False, None)
                (_, _, _, low_res_b, high_res_b_masks, obj_ptr_b, obj_score_b) = self.model._forward_sam_heads(
                    backbone_features=pix_b,
                    point_inputs=None,
                    mask_inputs=None,
                    high_res_features=high_res_b,
                    multimask_output=multimask_out,
                )
            logits_hw_b = F.interpolate(low_res_b.float(), size=(H, W), mode="bilinear", align_corners=False)
            for bi, m in enumerate(target_ids):
                outs_ord[m] = {
                    "pred_masks": low_res_b[bi : bi + 1],
                    "pred_masks_high_res": high_res_b_masks[bi : bi + 1],
                    "obj_ptr": obj_ptr_b[bi : bi + 1],
                    "object_score_logits": obj_score_b[bi : bi + 1],
                }
                score_tensors_ord.append(obj_score_b[bi].reshape(()))
                l_hw = logits_hw_b[bi, 0]
                # Measure true raw decoder area STRICTLY BEFORE entrant_claim_t subtraction (closes P0-5 clipping loophole!)
                raw_area_tensors_ord.append((l_hw > 0.0).sum())
                if entrant_claim_t is not None:
                    l_hw = torch.where(entrant_claim_t, torch.full_like(l_hw, -10.0), l_hw)
                logits_ord[m] = l_hw
        else:
            for m in target_ids:
                fi = self.mem_step[m]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model.track_step(
                        frame_idx=fi, is_init_cond_frame=False,
                        current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes, point_inputs=None, mask_inputs=None,
                        output_dict={"cond_frame_outputs": self.cond_outputs[m], "non_cond_frame_outputs": self.non_cond_outputs[m]},
                        num_frames=fi + 1, track_in_reverse=False, run_mem_encoder=False,
                    )
                outs_ord[m] = out
                score_tensors_ord.append(out["object_score_logits"].reshape(()))
                l_hw = F.interpolate(out["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                # Measure true raw decoder area STRICTLY BEFORE entrant_claim_t subtraction (closes P0-5 clipping loophole!)
                raw_area_tensors_ord.append((l_hw > 0.0).sum())
                if entrant_claim_t is not None:
                    l_hw = torch.where(entrant_claim_t, torch.full_like(l_hw, -10.0), l_hw)
                logits_ord[m] = l_hw

        # Single batched GPU->CPU transfer for ALL object scores, finiteness flags & PRE-CLIP raw areas BEFORE competition!
        # P1-E: Validate decoder finiteness BEFORE area calculation & ownership arbitration so nonfinite logits
        # NEVER suppress valid rivals or get misclassified as ABSENT!
        finite_tensors_ord: List[torch.Tensor] = [
            (torch.isfinite(outs_ord[m]["pred_masks"]).all() & torch.isfinite(outs_ord[m]["object_score_logits"]).all() & torch.isfinite(logits_ord[m]).all()).float()
            for m in target_ids
        ]
        meta_ord_list = torch.cat([
            torch.stack(score_tensors_ord, dim=0).float(),
            torch.stack(raw_area_tensors_ord, dim=0).float(),
            torch.stack(finite_tensors_ord, dim=0).float(),
        ], dim=0).cpu().tolist()
        n_tgt_ord = len(target_ids)
        obj_scores_ord: Dict[int, float] = {m: float(meta_ord_list[i]) for i, m in enumerate(target_ids)}
        raw_area_ord: Dict[int, float] = {m: float(meta_ord_list[n_tgt_ord + i]) for i, m in enumerate(target_ids)}
        ord_finite: Dict[int, bool] = {m: (float(meta_ord_list[2 * n_tgt_ord + i]) > 0.5) and math.isfinite(obj_scores_ord[m]) for i, m in enumerate(target_ids)}
        neg_plane = torch.full((H, W), -10.0, device=self.device, dtype=torch.float32)
        for m in target_ids:
            if not ord_finite[m]:
                logits_ord[m] = neg_plane
        ord_valid: Dict[int, bool] = {
            m: ord_finite[m] and (obj_scores_ord[m] > 0.0) and (raw_area_ord[m] <= max_fg_area)
            for m in target_ids
        }

        # Initial ordinary non-overlapping ownership across VALID proposals only,
        # with SYMMETRIC live-depth + trusted-core dispute arbitration BEFORE logit argmax so foreign depth-distinct
        # stripes AND same-depth spills onto active rivals' trusted cores NEVER steal pixels into recent memory!
        # Per-object local depth references are strictly decoupled from global overlap flags (P0-8C).
        d_hw_t: Optional[torch.Tensor] = None
        d_ok_t: Optional[torch.Tensor] = None
        d_ok_global_np: Optional[np.ndarray] = (
            ((depth_m > 0.08) & (depth_m < 3.0) & np.isfinite(depth_m)) if depth_m is not None else None
        )
        z_ref_ord: Dict[int, Optional[float]] = {}
        ambig_shared_t: Optional[torch.Tensor] = None
        suppress_ord_t: Dict[int, torch.Tensor] = {}
        pos_ord_u8: Optional[torch.Tensor] = None
        claim_cnt: Optional[torch.Tensor] = None
        has_ord_overlap = False
        if len(target_ids) >= 2:
            pos_ord_u8 = torch.stack(
                [(logits_ord[m] > 0.0) if ord_valid[m] else torch.zeros((H, W), device=self.device, dtype=torch.bool) for m in target_ids],
                dim=0,
            )
            claim_cnt = pos_ord_u8.sum(dim=0)
            has_ord_overlap = bool((claim_cnt >= 2).any().item())

        def _extract_depth_modes_np(d_vals: np.ndarray) -> List[Tuple[float, int]]:
            """P0-3A: 10-mm binned unimodal CPU depth mode extraction with empty-gap bimodal splitting
            so nearby distinct depth populations (e.g. 0.455 / 0.479 m) NEVER merge into an unsupported midpoint!"""
            n_tot = int(d_vals.size)
            if n_tot < 16:
                return []
            min_mode_cnt = max(12, int(0.08 * n_tot))
            bins = np.clip(((d_vals - 0.08) * 100.0).astype(np.int32), 0, 299)
            hist = np.bincount(bins, minlength=300)
            min_bin_cnt = max(6, int(0.04 * n_tot))
            modes: List[Tuple[float, int]] = []

            def _emit_unimodal_cluster(d_c: np.ndarray, depth_rec: int = 0) -> None:
                cnt_c = int(d_c.size)
                if cnt_c < min_mode_cnt:
                    return
                z_c = float(np.median(d_c))
                n_core8 = int((np.abs(d_c - z_c) <= 0.008).sum())
                if n_core8 >= max(8, int(0.35 * cnt_c)):
                    modes.append((z_c, cnt_c))
                elif depth_rec < 3:
                    lo = d_c[d_c < z_c]
                    hi = d_c[d_c >= z_c]
                    if lo.size > 0 and hi.size > 0:
                        _emit_unimodal_cluster(lo, depth_rec + 1)
                        _emit_unimodal_cluster(hi, depth_rec + 1)

            bi = 0
            while bi < 300:
                if hist[bi] < min_bin_cnt:
                    bi += 1
                    continue
                b_start = bi
                while bi + 1 < 300 and hist[bi + 1] >= min_bin_cnt:
                    bi += 1
                b_end = bi
                in_c = (bins >= b_start) & (bins <= b_end)
                if int(in_c.sum()) >= min_mode_cnt:
                    _emit_unimodal_cluster(d_vals[in_c], 0)
                bi += 1
            if not modes:
                _emit_unimodal_cluster(d_vals, 0)
            if not modes:
                modes.append((float(np.median(d_vals)), n_tot))
            modes.sort(key=lambda x: x[1], reverse=True)
            return modes

        def _estimate_self_depth_ref(
            obj_j: int,
            mask_j_bool: np.ndarray,
            prev_z_override_j: Optional[float] = None,
        ) -> Tuple[Optional[float], bool]:
            """Pure per-object local depth reference (100% independent of all other objects & global overlap!).
            Returns (z_ref, core_anchored) where core_anchored=True iff estimated from a coherent overlap with last_trusted_mask[obj_j].
            """
            if depth_m is None or d_ok_global_np is None:
                return None, False
            all_d_j = mask_j_bool & d_ok_global_np
            ltm_j = self.last_trusted_mask[obj_j] if (hasattr(self, "last_trusted_mask") and obj_j < len(self.last_trusted_mask)) else None
            if ltm_j is not None:
                core_j = all_d_j & (ltm_j > 0)
                n_core_j = int(core_j.sum())
                if n_core_j >= 32:
                    d_core_j = depth_m[core_j]
                    z_core_j = float(np.median(d_core_j))
                    if float(np.mean(np.abs(d_core_j - z_core_j) <= 0.035)) >= 0.60:
                        return z_core_j, True
            if int(all_d_j.sum()) >= 16:
                # P0-4A: A tiny disjoint fragment below trusted-history admission floor CANNOT redefine an initialized
                # object's historical depth reference (closes 16-px @ 0.90m fragment releasing 200-px @ 0.50m core!).
                min_cred_d_j = max(180, int(0.35 * self.init_area[obj_j])) if obj_j < len(self.init_area) else 180
                if (ltm_j is not None) and (int((all_d_j & (ltm_j > 0)).sum()) < 32) and (int(mask_j_bool.sum()) < min_cred_d_j):
                    if prev_z_override_j is not None:
                        return float(prev_z_override_j), False
                    if hasattr(self, "last_z_med") and obj_j < len(self.last_z_med) and self.last_z_med[obj_j] is not None:
                        return float(self.last_z_med[obj_j]), False
                am_j = _extract_depth_modes_np(depth_m[all_d_j])
                if am_j:
                    return float(am_j[0][0]), False
            if prev_z_override_j is not None:
                return float(prev_z_override_j), False
            if hasattr(self, "last_z_med") and obj_j < len(self.last_z_med) and self.last_z_med[obj_j] is not None:
                return float(self.last_z_med[obj_j]), False
            return None, False

        def _estimate_joint_depth_refs(
            cand_planes: List[torch.Tensor],
            cand_valid_flags: Dict[int, bool],
            prev_z_override: Optional[Dict[int, Optional[float]]] = None,
            ord_support_planes: Optional[List[torch.Tensor]] = None,
        ) -> Tuple[Dict[int, Optional[float]], Optional[torch.Tensor], Dict[int, torch.Tensor]]:
            """Spatially localized, cliff-free joint spatial-core + uncontested + mode depth association.
            - Objects with ZERO overlapping valid rivals use `_estimate_self_depth_ref` directly (100% invariant to
              overlap between unrelated objects, fixing P0-8C!).
            - No 25% uncontested cutoff cliff (fixing P0-8A!).
            - Explicitly returns per-object `suppress_claims_t[j]` for pixels where a rival owns the mode or
              holds an active live trusted core without decisive depth advantage for j (fixing P0-8B & P0-9!).
            """
            pos_c = torch.stack(
                [(cand_planes[idx_j] > 0.0) if cand_valid_flags.get(j, False) else torch.zeros((H, W), device=self.device, dtype=torch.bool)
                 for idx_j, j in enumerate(target_ids)],
                dim=0,
            )
            pos_c_np = pos_c.cpu().numpy()
            ord_sup_np = (
                torch.stack(
                    [(ord_support_planes[idx_j] > 0.0) if ord_valid[j] else torch.zeros((H, W), device=self.device, dtype=torch.bool)
                     for idx_j, j in enumerate(target_ids)],
                    dim=0,
                ).cpu().numpy()
                if ord_support_planes is not None
                else None
            )
            cc_c = pos_c_np.sum(axis=0)
            has_depth = (depth_m is not None) and (d_ok_global_np is not None)
            d_ok_np = d_ok_global_np if has_depth else np.zeros((H, W), dtype=bool)
            uncont_c = pos_c_np & (cc_c == 1)[None, :, :] & d_ok_np[None, :, :]
            all_d_c = pos_c_np & d_ok_np[None, :, :]
            cnt_u = uncont_c.reshape(len(target_ids), -1).sum(axis=1).tolist()
            cnt_a = all_d_c.reshape(len(target_ids), -1).sum(axis=1).tolist()

            z_hist_map: Dict[int, Optional[float]] = {}
            z_live_map: Dict[int, Optional[float]] = {}
            for idx_j, j in enumerate(target_ids):
                z_hj: Optional[float] = None
                if prev_z_override is not None and prev_z_override.get(j) is not None:
                    z_hj = float(prev_z_override[j])
                elif hasattr(self, "last_z_med") and j < len(self.last_z_med) and self.last_z_med[j] is not None:
                    z_hj = float(self.last_z_med[j])
                z_hist_map[j] = z_hj
                z_lj: Optional[float] = None
                if has_depth and cand_valid_flags.get(j, False):
                    if int(cnt_u[idx_j]) >= 8:
                        z_lj = float(np.median(depth_m[uncont_c[idx_j]]))
                    elif int(cnt_a[idx_j]) >= 8:
                        z_lj = float(np.median(depth_m[all_d_c[idx_j]]))
                z_live_map[j] = z_lj

            def _obj_depth_cands(obj_id: int) -> List[float]:
                out_z: List[float] = []
                zh = z_hist_map.get(obj_id)
                zl = z_live_map.get(obj_id)
                if zh is not None:
                    out_z.append(float(zh))
                if (zl is not None) and ((zh is None) or (abs(float(zl) - float(zh)) <= 0.150)):
                    if all(abs(float(zl) - ze) >= 1e-4 for ze in out_z):
                        out_z.append(float(zl))
                return out_z

            u_modes_map: Dict[int, List[Tuple[float, int]]] = {}
            a_modes_map: Dict[int, List[Tuple[float, int]]] = {}
            overlaps_any_rival: Dict[int, bool] = {}
            for idx_j, j in enumerate(target_ids):
                zj_cands = _obj_depth_cands(j)
                ov_cnt_j = int((pos_c_np[idx_j] & (cc_c >= 2)).sum()) if cand_valid_flags.get(j, False) else 0
                ov_j = ov_cnt_j >= 16
                # P0-5A/B: Eliminate arbitrary 15-vs-16 pixel cliff AND evaluate BOTH historical & credible live depths
                # consistently! Even 1..15 px overlap activates depth-mode arbitration whenever the overlap contains >=1
                # pixel that is unmeasured OR outside `j`'s depth AND `j`'s mask holds >=16 pixels at rival `k`'s
                # distinct historical OR live depth!
                if (not ov_j) and (ov_cnt_j >= 1) and has_depth and zj_cands and cand_valid_flags.get(j, False):
                    d_j_all = depth_m[all_d_c[idx_j]]
                    if d_j_all.size >= 16:
                        for idx_k, k in enumerate(target_ids):
                            if k == j or (not cand_valid_flags.get(k, False)):
                                continue
                            ov_jk = pos_c_np[idx_j] & pos_c_np[idx_k]
                            if not bool(ov_jk.any()):
                                continue
                            zk_cands = _obj_depth_cands(k)
                            matched_jk = False
                            for zj_c in zj_cands:
                                for zk_c in zk_cands:
                                    dz_jk = abs(zk_c - zj_c)
                                    if dz_jk < 0.015:
                                        continue
                                    tol_jk = min(0.030, max(0.012, 0.45 * dz_jk))
                                    ov_not_own_k = bool(
                                        (ov_jk & ((~d_ok_np) | (np.abs(depth_m - zj_c) > tol_jk))).any()
                                    )
                                    if ov_not_own_k and (int((np.abs(d_j_all - zk_c) <= tol_jk).sum()) >= 16):
                                        matched_jk = True
                                        break
                                if matched_jk:
                                    break
                            if matched_jk:
                                ov_j = True
                                break
                overlaps_any_rival[j] = ov_j
                if has_depth and ov_j and cand_valid_flags.get(j, False) and int(cnt_u[idx_j]) >= 16:
                    u_modes_map[j] = _extract_depth_modes_np(depth_m[uncont_c[idx_j]])
                else:
                    u_modes_map[j] = []
                if has_depth and ov_j and cand_valid_flags.get(j, False) and int(cnt_a[idx_j]) >= 16:
                    a_modes_map[j] = _extract_depth_modes_np(depth_m[all_d_c[idx_j]])
                else:
                    a_modes_map[j] = []

            def _spatial_core_hits(obj_j: int, idx_j: int, z_mode: float, tol: float = 0.025) -> int:
                ltm = self.last_trusted_mask[obj_j] if (hasattr(self, "last_trusted_mask") and obj_j < len(self.last_trusted_mask)) else None
                if ltm is None or not has_depth:
                    return -1
                return int((all_d_c[idx_j] & (np.abs(depth_m - z_mode) <= tol) & (ltm > 0)).sum())

            def _uncont_hits(idx_j: int, z_mode: float, tol: float = 0.025) -> int:
                if not has_depth:
                    return 0
                return int((uncont_c[idx_j] & (np.abs(depth_m - z_mode) <= tol)).sum())

            def _overlapping_rivals_at_mode(idx_j: int, j: int, z_mode: float) -> List[Tuple[int, int]]:
                if not has_depth:
                    return []
                band_j = all_d_c[idx_j] & (np.abs(depth_m - z_mode) <= 0.035)
                n_band_j = int(band_j.sum())
                if n_band_j < 1:
                    return []
                zj_cands_m = _obj_depth_cands(j)
                out_r: List[Tuple[int, int]] = []
                for idx_k, k in enumerate(target_ids):
                    if k == j or (not cand_valid_flags.get(k, False)):
                        continue
                    ov_jk_m = pos_c_np[idx_j] & pos_c_np[idx_k]
                    if not bool(ov_jk_m.any()):
                        continue
                    ov_bk = int((band_j & pos_c_np[idx_k]).sum())
                    zk_cands_m = _obj_depth_cands(k)
                    ov_not_own_bk = int((ov_jk_m & (~d_ok_np)).sum())
                    for zj_c in zj_cands_m:
                        for zk_c in zk_cands_m:
                            if abs(zk_c - zj_c) >= 0.015:
                                tol_mjk = min(0.030, max(0.012, 0.45 * abs(zk_c - zj_c)))
                                cnt_no = int((ov_jk_m & ((~d_ok_np) | (np.abs(depth_m - zj_c) > tol_mjk))).sum())
                                if cnt_no > ov_not_own_bk:
                                    ov_not_own_bk = cnt_no
                    mode_matches_k = any(abs(float(z_mode) - zk_c) <= 0.035 for zk_c in zk_cands_m)
                    if (ov_bk >= 16) or (
                        ((ov_bk >= 1) or (ov_not_own_bk >= 1))
                        and (n_band_j >= 16)
                        and mode_matches_k
                    ):
                        out_r.append((idx_k, k))
                return out_r

            z_out: Dict[int, Optional[float]] = {}
            ambig_mask_np = np.zeros((H, W), dtype=bool)
            has_any_ambig = False
            suppress_np: Dict[int, np.ndarray] = {}

            for idx_j, j in enumerate(target_ids):
                if not cand_valid_flags.get(j, False):
                    z_out[j] = None
                    continue
                if not overlaps_any_rival[j]:
                    # Spatially disjoint from every active rival -> pure local depth ref (100% invariant to B/C overlap!)
                    z_self_j, _ = _estimate_self_depth_ref(j, pos_c_np[idx_j], prev_z_override_j=(prev_z_override.get(j) if prev_z_override is not None else None))
                    z_out[j] = z_self_j
                    continue
                if not has_depth:
                    z_out[j] = None
                    continue

                z_hj = z_hist_map[j]
                # P0-4: Enforce the EXACT SAME trusted-history admission floor in joint-mode arbitration as in
                # `_estimate_self_depth_ref` so a single stray overlap pixel on a tiny rival fragment NEVER redefines z_out!
                ltm_j_pre = self.last_trusted_mask[j] if (hasattr(self, "last_trusted_mask") and j < len(self.last_trusted_mask)) else None
                min_cred_j_pre = max(180, int(0.35 * self.init_area[j])) if j < len(self.init_area) else 180
                if (
                    (z_hj is not None)
                    and (ltm_j_pre is not None)
                    and (int((all_d_c[idx_j] & (ltm_j_pre > 0)).sum()) < 32)
                    and (int(pos_c_np[idx_j].sum()) < min_cred_j_pre)
                ):
                    z_out[j] = float(z_hj)
                    continue
                um = u_modes_map[j]
                am = a_modes_map[j]
                if not am:
                    z_out[j] = z_hj
                    continue

                # Step 1 (P0-E / P0-7 / P0-3): Evaluate separately supported prior modes AND rival explanations BEFORE
                # accepting a majority depth mode (zero 30mm early-exit cliff when two independently supported modes exist!).
                PRIOR_SEP_M = 0.030
                PRIOR_MATCH_M = 0.025

                def _rival_explains_depth_shift(idx_me: int, obj_me: int, z_cand: float, n_uncont_cand: int = 0) -> bool:
                    z_hme = z_hist_map.get(obj_me)
                    if z_hme is None:
                        return False
                    dz_me = abs(z_cand - float(z_hme))
                    if dz_me < 0.015:
                        return False
                    # Adaptive mode-separation tolerance strictly < 0.5*dz_me so rival-mode pixels never count as prior pixels!
                    tol_p = min(PRIOR_MATCH_M, max(0.008, 0.45 * dz_me))
                    n_uncont_prior = _uncont_hits(idx_me, float(z_hme), tol=tol_p)
                    # P0-3B / P0-5: Missing depth AND omitted historical-core pixels uncontested by any rival preserve
                    # prior uncertainty (NEVER drop protection when 4 pixels are missing depth OR omitted from proposal!).
                    n_uncont_holes = int((pos_c_np[idx_me] & (cc_c == 1) & (~d_ok_np)).sum())
                    n_hist_prior_or_hole = 0
                    ltm_me_r = self.last_trusted_mask[obj_me] if (hasattr(self, "last_trusted_mask") and obj_me < len(self.last_trusted_mask)) else None
                    if ltm_me_r is not None:
                        other_claimed_me = (cc_c >= 2) | ((cc_c == 1) & (~pos_c_np[idx_me]))
                        hist_uncont_me = (ltm_me_r > 0) & (~other_claimed_me)
                        if bool(hist_uncont_me.any()):
                            n_hist_prior_or_hole = int(
                                (hist_uncont_me & ((~d_ok_np) | (np.abs(depth_m - float(z_hme)) <= tol_p))).sum()
                            )
                    not_mixed_with_prior = (max(n_uncont_prior + n_uncont_holes, n_hist_prior_or_hole) < 12)
                    # Only exempt large pure uncontested body when NO separately supported prior mode or historical uncertainty remains!
                    if n_uncont_cand >= max(64, int(0.35 * max(1, int(cnt_a[idx_me])))) and not_mixed_with_prior:
                        return False
                    # P0-3A: Evaluate rival depth shifts using normal motion tolerance (`PRIOR_MATCH_M`) + relative
                    # proximity margin (`0.35*dz_me`) so a rival moving 11 mm (e.g. 0.444->0.455 vs B=0.479) still
                    # claims z_cand instead of hitting a sub-millimeter cliff against B's narrow `tol_p`!
                    mar_r = min(0.015, 0.35 * dz_me)
                    for r_idx, rk in _overlapping_rivals_at_mode(idx_me, obj_me, z_cand):
                        z_hr = z_hist_map.get(rk)
                        for zr_c in _obj_depth_cands(rk):
                            if (
                                abs(z_cand - zr_c) <= PRIOR_MATCH_M
                                and (abs(z_cand - zr_c) + mar_r <= dz_me)
                                and int((all_d_c[r_idx] & (np.abs(depth_m - z_cand) <= tol_p)).sum()) >= 16
                            ):
                                return True
                        if _uncont_hits(r_idx, z_cand, tol=tol_p) >= 12:
                            return True
                        if z_hr is None and _spatial_core_hits(rk, r_idx, z_cand, tol=tol_p) >= 16:
                            return True
                    return False

                def _is_true_unimodal_depth(d_arr: np.ndarray, z_med_v: float, min_tight: int) -> bool:
                    """P0-6A: Reject empty-gap bimodal midpoints (e.g. 0.455/0.484m -> midpoint 0.4695m with 0 samples within +-10mm!)."""
                    n_a = int(d_arr.size)
                    if n_a < min_tight:
                        return False
                    n_core10 = int((np.abs(d_arr - z_med_v) <= 0.010).sum())
                    n_tight15 = int((np.abs(d_arr - z_med_v) <= 0.015).sum())
                    n_mode25 = int((np.abs(d_arr - z_med_v) <= PRIOR_MATCH_M).sum())
                    return bool(
                        (n_core10 >= max(min_tight, int(0.35 * n_a)))
                        and (n_tight15 >= max(min_tight, int(0.45 * n_a)))
                        and (float(n_mode25) / float(n_a) >= 0.60)
                    )

                ltm_j = self.last_trusted_mask[j] if (hasattr(self, "last_trusted_mask") and j < len(self.last_trusted_mask)) else None
                if ltm_j is not None:
                    # 1a. Uncontested trusted core first: require genuine sample density at z_uc_j itself (+-10mm & +-15mm)
                    # so bimodal mixtures separated by 29mm NEVER commit an empty-gap midpoint (P0-6A)!
                    uncont_core_j = uncont_c[idx_j] & (ltm_j > 0)
                    n_uc_j = int(uncont_core_j.sum())
                    if n_uc_j >= 16:
                        d_uc_j = depth_m[uncont_core_j]
                        z_uc_j = float(np.median(d_uc_j))
                        if _is_true_unimodal_depth(d_uc_j, z_uc_j, min_tight=12):
                            n_uc_mode_all = _uncont_hits(idx_j, z_uc_j, tol=PRIOR_MATCH_M)
                            if _rival_explains_depth_shift(idx_j, j, z_uc_j, n_uncont_cand=n_uc_mode_all):
                                z_out[j] = float(z_hj)
                                continue
                            z_out[j] = z_uc_j
                            continue

                    # 1b. P0-3A: Isolate prior-mode samples with adaptive rival-separation tolerance so nearby rival depth
                    # modes (e.g. 0.455 vs 0.479 m = 24 mm) NEVER blend into an unsupported midpoint median!
                    if z_hj is not None:
                        tol_iso_1b = PRIOR_MATCH_M
                        for r_idx_i, rk_i in enumerate(target_ids):
                            if rk_i == j or (not cand_valid_flags.get(rk_i, False)):
                                continue
                            if not bool((pos_c_np[idx_j] & pos_c_np[r_idx_i]).any()):
                                continue
                            z_hr_i = z_hist_map.get(rk_i)
                            if z_hr_i is not None and abs(float(z_hr_i) - float(z_hj)) >= 0.015:
                                tol_iso_1b = min(tol_iso_1b, max(0.008, 0.45 * abs(float(z_hr_i) - float(z_hj))))
                            for zm_r, _ in u_modes_map.get(rk_i, []):
                                if abs(float(zm_r) - float(z_hj)) >= 0.015 and _uncont_hits(r_idx_i, float(zm_r), tol=0.010) >= 12:
                                    tol_iso_1b = min(tol_iso_1b, max(0.008, 0.45 * abs(float(zm_r) - float(z_hj))))
                        if _uncont_hits(idx_j, z_hj, tol=tol_iso_1b) >= 12:
                            u_near_h = uncont_c[idx_j] & (np.abs(depth_m - float(z_hj)) <= tol_iso_1b)
                            d_near_h = depth_m[u_near_h]
                            z_near_h = float(np.median(d_near_h))
                            if _is_true_unimodal_depth(d_near_h, z_near_h, min_tight=12):
                                z_out[j] = z_near_h
                            else:
                                z_out[j] = float(z_hj)
                            continue

                    # 1c. Full trusted core (may include disputed pixels): require unimodal tight support at z_core_j
                    # AND accept ONLY if NOT a rival-explained depth shift from z_hj!
                    core_j = all_d_c[idx_j] & (ltm_j > 0)
                    n_core_j = int(core_j.sum())
                    if n_core_j >= 32:
                        d_core_j = depth_m[core_j]
                        z_core_j = float(np.median(d_core_j))
                        if _is_true_unimodal_depth(d_core_j, z_core_j, min_tight=16):
                            core_disputed = bool((core_j & (cc_c >= 2)).any())
                            n_core_u_mode = _uncont_hits(idx_j, z_core_j, tol=PRIOR_MATCH_M)
                            if core_disputed and _rival_explains_depth_shift(idx_j, j, z_core_j, n_uncont_cand=n_core_u_mode):
                                z_out[j] = float(z_hj)
                                continue
                            z_out[j] = z_core_j
                            continue

                # Step 2: No coherent spatial-core overlap -> evaluate dominant mode strictly against its
                # SPATIALLY OVERLAPPING rivals with NO 25% cliff and EXPLICIT suppression of rival-owned disputed pixels!
                z_dom, c_dom = am[0]
                rivals_dom = _overlapping_rivals_at_mode(idx_j, j, z_dom)
                if not rivals_dom:
                    z_out[j] = z_dom
                    continue

                u_j_dom = _uncont_hits(idx_j, z_dom)
                sp_j_dom = _spatial_core_hits(j, idx_j, z_dom)
                r_u_map = {rk: _uncont_hits(r_idx, z_dom) for r_idx, rk in rivals_dom}
                # P0-E (E1 & E2): Use the SAME 30mm prior-relative margin & genuine uncontested body floor!
                # A small proposal gap (15-30 px < 35% of area) on rival rk's occluded core at j's depth NEVER overrides j's prior!
                r_sp_map = {}
                r_occ_map = {}
                for r_idx, rk in rivals_dom:
                    z_hr = z_hist_map.get(rk)
                    r_genuine_u_dom = r_u_map[rk] >= max(64, int(0.35 * max(1, int(cnt_a[r_idx]))))
                    r_occ_by_j = (
                        (z_hj is not None)
                        and (abs(z_dom - float(z_hj)) <= PRIOR_MATCH_M)
                        and (z_hr is not None)
                        and (abs(z_dom - float(z_hr)) > PRIOR_SEP_M)
                        and (abs(z_dom - float(z_hj)) + 0.020 <= abs(z_dom - float(z_hr)))
                        and (not r_genuine_u_dom)
                    )
                    r_occ_map[rk] = r_occ_by_j
                    r_sp_map[rk] = 0 if r_occ_by_j else _spatial_core_hits(rk, r_idx, z_dom)
                max_r_sp_dom = max(r_sp_map.values())
                max_r_u_dom = max(0 if r_occ_map[rk] else r_u_map[rk] for _, rk in rivals_dom)

                # No 25% cnt_a cutoff cliff (P0-8A) + symmetric prior-depth corroboration on foreground occlusion (P0-E):
                j_genuine_u_dom = u_j_dom >= max(64, int(0.35 * max(1, int(cnt_a[idx_j]))))
                rival_prior_owns = (
                    (z_hj is not None)
                    and (abs(z_dom - float(z_hj)) > PRIOR_SEP_M)
                    and (not j_genuine_u_dom)
                    and any(
                        (
                            z_hist_map.get(rk) is not None
                            and abs(float(z_hist_map[rk]) - z_dom) <= PRIOR_MATCH_M
                            and (abs(float(z_hist_map[rk]) - z_dom) + 0.020 <= abs(z_dom - float(z_hj)))
                        )
                        or (r_u_map[rk] >= 16 and (z_hist_map.get(rk) is None or abs(float(z_hist_map[rk]) - z_dom) <= PRIOR_SEP_M))
                        for _, rk in rivals_dom
                    )
                )
                j_prior_owns = (
                    (z_hj is not None)
                    and (abs(z_dom - float(z_hj)) <= PRIOR_MATCH_M)
                    and all(r_occ_map[rk] for _, rk in rivals_dom)
                )
                rival_sp_owns = max_r_sp_dom >= max(32, 2 * max(1, sp_j_dom))
                rival_u_owns = max_r_u_dom >= max(32, 2 * max(1, u_j_dom))
                rival_owns_dom = rival_sp_owns or rival_u_owns or rival_prior_owns
                j_sp_owns = (not rival_owns_dom) and (sp_j_dom >= max(32, 2 * max(1, max_r_sp_dom)))
                j_u_owns = (not rival_owns_dom) and (u_j_dom >= max(32, 2 * max(1, max_r_u_dom)))
                j_owns_dom = j_sp_owns or j_u_owns or ((not rival_owns_dom) and j_prior_owns)

                if j_owns_dom:
                    z_out[j] = z_dom
                elif rival_owns_dom:
                    # Explicitly suppress j's claim on disputed pixels at z_dom claimed by owning rival(s) BEFORE argmax (P0-8B)!
                    sup_j = np.zeros((H, W), dtype=bool)
                    band_dom = all_d_c[idx_j] & (np.abs(depth_m - z_dom) <= 0.045)
                    for r_idx, rk in rivals_dom:
                        r_pr_k = (
                            rival_prior_owns
                            and (
                                (z_hist_map.get(rk) is not None and abs(float(z_hist_map[rk]) - z_dom) <= 0.045)
                                or (r_u_map[rk] >= 16)
                            )
                        )
                        if (r_sp_map[rk] >= max(32, 2 * max(1, sp_j_dom))) or (r_u_map[rk] >= max(32, 2 * max(1, u_j_dom))) or r_pr_k:
                            sup_j |= (band_dom & pos_c_np[r_idx])
                    if bool(sup_j.any()):
                        suppress_np[j] = sup_j

                    # Pick j's strongest uncontested / non-rival-owned alternative mode (if any), else distinct history!
                    alt_modes = []
                    for z_u, c_u in um:
                        if abs(z_u - z_dom) <= 0.035:
                            continue
                        r_u = _overlapping_rivals_at_mode(idx_j, j, z_u)
                        r_owns_u = any(
                            (_spatial_core_hits(rk, r_idx, z_u) >= max(32, 2 * max(1, _spatial_core_hits(j, idx_j, z_u))))
                            or (_uncont_hits(r_idx, z_u) >= max(32, 2 * max(1, _uncont_hits(idx_j, z_u))))
                            for r_idx, rk in r_u
                        )
                        if not r_owns_u:
                            alt_modes.append((c_u, z_u))
                    if alt_modes:
                        alt_modes.sort(reverse=True)
                        z_out[j] = float(alt_modes[0][1])
                    elif z_hj is not None and abs(z_hj - z_dom) > 0.035:
                        z_out[j] = z_hj
                    else:
                        z_out[j] = None
                else:
                    # P0-E: Neither j nor overlapping rivals decisively own z_dom -> true mutual ambiguity abstention!
                    # Apply abstention CONSISTENTLY to BOTH returned masks (via suppress_np[j]) AND memory (via ambig_mask_np)!
                    shared_px = all_d_c[idx_j] & (cc_c >= 2) & (np.abs(depth_m - z_dom) <= 0.035)
                    if shared_px.any():
                        ambig_mask_np |= shared_px
                        has_any_ambig = True
                        if j in suppress_np:
                            suppress_np[j] |= shared_px
                        else:
                            suppress_np[j] = shared_px.copy()
                    z_out[j] = None

            # Unified Active & Retained Historical Trusted-Core Ownership Invariant (P0-8A/B, P0-E, P0-F):
            # Computed strictly from IMMUTABLE previous trusted masks + current proposals BEFORE returned masks,
            # non-conditioning memory, permanent conditioning, and trusted-history updates (100% order-independent!).
            # P0-6B/C: Protects ALL initialized rivals (active, stationary omitted core pixels without 15% cliff,
            # failed/nonfinite/exploded, first-frame transient dropout, AND rivals omitted from target_ids!) via ONE
            # consistent rule matching Phase 4B — unless live depth decisively favors j!
            zero_hw_np = np.zeros((H, W), dtype=bool)
            idx_by_obj = {obj_id: i_o for i_o, obj_id in enumerate(target_ids)}
            for idx_j, j in enumerate(target_ids):
                if not cand_valid_flags.get(j, False):
                    continue
                ltm_j = self.last_trusted_mask[j] if (hasattr(self, "last_trusted_mask") and j < len(self.last_trusted_mask)) else None
                j_not_own_core = (ltm_j == 0) if ltm_j is not None else np.ones((H, W), dtype=bool)
                zj_ref = z_out.get(j) if z_out.get(j) is not None else z_hist_map.get(j)
                sup_core = np.zeros((H, W), dtype=bool)
                for r in range(self.K_obj):
                    if r == j or (not self.obj_inited[r]):
                        continue
                    ltm_r = self.last_trusted_mask[r] if (hasattr(self, "last_trusted_mask") and r < len(self.last_trusted_mask)) else None
                    if ltm_r is None:
                        continue
                    r_in_tgt = r in idx_by_obj
                    r_obs_failed = r_in_tgt and ((not ord_finite[r]) or (raw_area_ord[r] > max_fg_area))
                    r_valid_any = r_in_tgt and bool(cand_valid_flags.get(r, False) or ord_valid[r])
                    # P0-4B: Track consecutive affirmative absences separately; invalid/failed/omitted observations preserve uncertainty!
                    r_prev_protected = int(self.absent_streak[r]) < 1
                    if not ((not r_in_tgt) or r_valid_any or r_obs_failed or r_prev_protected):
                        continue
                    r_prev_b = ltm_r > 0
                    zr_ref = z_out.get(r) if z_out.get(r) is not None else (
                        float(self.last_z_med[r]) if (r < len(self.last_z_med) and self.last_z_med[r] is not None) else None
                    )
                    zr_hist_r = z_hist_map.get(r)
                    ltd_r = self.last_trusted_depth[r] if (hasattr(self, "last_trusted_depth") and r < len(self.last_trusted_depth)) else None
                    unchanged_local_r = (
                        has_depth
                        and (ltd_r is not None)
                        and (ltd_r.shape == depth_m.shape)
                    )
                    r_omitted_mask = zero_hw_np
                    if (not r_in_tgt) or r_obs_failed or (not r_valid_any):
                        # P0-8B / P0-6C / P0-4B: Omitted rival, failed observation, OR first-frame transient dropout
                        # CANNOT prove vacation — protect r's historical core identically to Phase 4B!
                        r_protected_core = r_prev_b
                        r_omitted_mask = r_prev_b
                    else:
                        idx_r = idx_by_obj[r]
                        r_active_np = pos_c_np[idx_r] | (ord_sup_np[idx_r] if ord_sup_np is not None else zero_hw_np)
                        # P0-8A / P0-6B / P0-6: Retain stationary depth-compatible omitted core pixels unless r
                        # physically moved to a depth-corroborated destination AND actually vacated its old surface!
                        r_prev_area = int(r_prev_b.sum())
                        r_omitted = r_prev_b & (~r_active_np)
                        if r_prev_area >= 32 and bool(r_omitted.any()):
                            min_cred_r = max(180, int(0.35 * self.init_area[r])) if r < len(self.init_area) else 180
                            r_truly_moved = self._is_rival_truly_moved(
                                r_prev_b, r_active_np, r_omitted, min_cred_r,
                                depth_m if has_depth else None,
                                d_ok_np if has_depth else None,
                                zr_hist_r, zr_ref,
                                ltd_r if unchanged_local_r else None,
                            )
                            if not r_truly_moved:
                                if has_depth and ((zr_ref is not None) or (zr_hist_r is not None) or unchanged_local_r):
                                    ys_om, xs_om = np.nonzero(r_omitted)
                                    d_om = depth_m[ys_om, xs_om]
                                    dok_om = d_ok_np[ys_om, xs_om]
                                    comp_1d = ~dok_om
                                    if unchanged_local_r:
                                        ltd_om = ltd_r[ys_om, xs_om]
                                        comp_1d = comp_1d | ((ltd_om > 0.08) & dok_om & (np.abs(d_om - ltd_om) <= 0.015))
                                    if zr_ref is not None:
                                        comp_1d = comp_1d | ((d_om >= float(zr_ref) - 0.035) & (d_om <= float(zr_ref) + 0.045))
                                    if zr_hist_r is not None:
                                        comp_1d = comp_1d | ((d_om >= float(zr_hist_r) - 0.035) & (d_om <= float(zr_hist_r) + 0.045))
                                    r_omitted_ret = np.zeros((H, W), dtype=bool)
                                    if bool(comp_1d.any()):
                                        r_omitted_ret[ys_om[comp_1d], xs_om[comp_1d]] = True
                                else:
                                    r_omitted_ret = r_omitted
                                r_protected_core = (r_prev_b & r_active_np) | r_omitted_ret
                                r_omitted_mask = r_omitted_ret
                            else:
                                r_protected_core = r_prev_b & r_active_np
                        else:
                            r_protected_core = r_prev_b & r_active_np
                    ov_r_core = pos_c_np[idx_j] & r_protected_core & j_not_own_core
                    if not bool(ov_r_core.any()):
                        continue
                    if has_depth and (zj_ref is not None) and (zr_ref is not None) and (abs(float(zj_ref) - float(zr_ref)) >= 1e-3):
                        ys_ov, xs_ov = np.nonzero(ov_r_core)
                        d_ov = depth_m[ys_ov, xs_ov]
                        dok_ov = d_ok_np[ys_ov, xs_ov]
                        dz_jr = abs(float(zj_ref) - float(zr_ref))
                        tol_j = min(0.045, max(0.025, 0.35 * dz_jr))
                        margin_jr = min(0.035, max(0.018, 0.40 * dz_jr))
                        err_j = np.abs(d_ov - float(zj_ref))
                        err_r = np.abs(d_ov - float(zr_ref))
                        # j may take r's previous core pixels ONLY where live depth decisively favors j (physical occlusion!)
                        # P0-4 / P0-6: On omitted historical core pixels of a stationary rival, live depth MUST ALSO
                        # decisively beat r's historical depth `zr_hist_r` AND MUST NOT be an unchanged local surface (`ltd_r`)!
                        j_wins_1d = dok_ov & (err_j <= tol_j) & ((err_j + margin_jr) < err_r)
                        om_ov = r_omitted_mask[ys_ov, xs_ov]
                        if bool(om_ov.any()):
                            if unchanged_local_r:
                                ltd_ov = ltd_r[ys_ov, xs_ov]
                                unch_ov = (ltd_ov > 0.08) & dok_ov & (np.abs(d_ov - ltd_ov) <= 0.015)
                                j_wins_1d = j_wins_1d & ((~om_ov) | (~unch_ov))
                            if zr_hist_r is not None:
                                err_r_hist = np.abs(d_ov - float(zr_hist_r))
                                j_wins_hist = (err_j + margin_jr) < err_r_hist
                                j_wins_1d = j_wins_1d & ((~om_ov) | j_wins_hist)
                        if bool(j_wins_1d.any()):
                            ov_r_core = ov_r_core.copy()
                            ov_r_core[ys_ov[j_wins_1d], xs_ov[j_wins_1d]] = False
                    sup_core |= ov_r_core
                if bool(sup_core.any()):
                    if j in suppress_np:
                        suppress_np[j] |= sup_core
                    else:
                        suppress_np[j] = sup_core

            ambig_t = torch.from_numpy(ambig_mask_np).to(self.device) if has_any_ambig else None
            suppress_t = {j: torch.from_numpy(m_s).to(self.device) for j, m_s in suppress_np.items()}
            return z_out, ambig_t, suppress_t

        has_any_multi_obj = (len(target_ids) >= 2) or (sum(1 for k in range(self.K_obj) if self.obj_inited[k]) >= 2)

        def _ensure_depth_ctx() -> None:
            nonlocal d_hw_t, d_ok_t, z_ref_ord, ambig_shared_t, suppress_ord_t
            if not has_any_multi_obj:
                return
            if d_hw_t is None and depth_m is not None:
                d_hw_t = torch.from_numpy(depth_m).to(self.device, dtype=torch.float32)
                d_ok_t = (d_hw_t > 0.08) & (d_hw_t < 3.0) & torch.isfinite(d_hw_t)
            if not z_ref_ord and (not suppress_ord_t) and (ambig_shared_t is None):
                z_ref_ord, ambig_shared_t, suppress_ord_t = _estimate_joint_depth_refs(ord_raw_planes, ord_valid)

        def _apply_depth_dispute_sym(
            cand_planes: List[torch.Tensor],
            cand_valid_flags: Dict[int, bool],
            z_refs: Dict[int, Optional[float]],
            ord_support_planes: Optional[List[torch.Tensor]] = None,
            ambig_mask: Optional[torch.Tensor] = None,
            suppress_claims: Optional[Dict[int, torch.Tensor]] = None,
        ) -> List[torch.Tensor]:
            """Smooth relative-depth + explicit rival-ownership arbitration BEFORE logit argmax."""
            if not has_any_multi_obj:
                return cand_planes
            out_planes = list(cand_planes)
            # First apply explicit rival-ownership / trusted-core suppressions (works even at identical depth & len(target_ids)==1!)
            if suppress_claims:
                for idx_m, m in enumerate(target_ids):
                    sup_m = suppress_claims.get(m)
                    if sup_m is not None:
                        out_planes[idx_m] = torch.where(sup_m, neg_plane, out_planes[idx_m])
            if len(target_ids) < 2 or d_hw_t is None or d_ok_t is None:
                return out_planes
            for idx_m, m in enumerate(target_ids):
                if (not cand_valid_flags.get(m, False)) or (z_refs.get(m) is None):
                    continue
                zm_ref = float(z_refs[m])
                lp_cur = out_planes[idx_m]
                err_m_t: Optional[torch.Tensor] = None
                for idx_k, k in enumerate(target_ids):
                    if k == m or (not (cand_valid_flags.get(k, False) or ord_valid[k])) or (z_refs.get(k) is None):
                        continue
                    zk_ref = float(z_refs[k])
                    dz_ref = abs(zm_ref - zk_ref)
                    if dz_ref < 1e-3:
                        continue
                    rival_claim_k = cand_planes[idx_k] > 0.0
                    # Preserve depth-corroborated rival ordinary evidence when a confirmation releases pixels!
                    if ord_support_planes is not None and ord_valid[k]:
                        rival_claim_k = rival_claim_k | (ord_support_planes[idx_k] > 0.0)
                    if err_m_t is None:
                        err_m_t = torch.abs(d_hw_t - zm_ref)
                    err_k_t = torch.abs(d_hw_t - zk_ref)
                    # Smooth relative tolerances (handles 24 mm separation .450/.474 m AND large separations seamlessly!)
                    tol_k = min(0.045, max(0.025, 0.35 * dz_ref))
                    margin_d = min(0.035, max(0.018, 0.40 * dz_ref))
                    k_wins_depth = (lp_cur > 0.0) & rival_claim_k & d_ok_t & (err_k_t <= tol_k) & ((err_k_t + margin_d) < err_m_t)
                    if ambig_mask is not None:
                        k_wins_depth = k_wins_depth & (~ambig_mask)
                    lp_cur = torch.where(k_wins_depth, neg_plane, lp_cur)
                out_planes[idx_m] = lp_cur
            return out_planes

        def _strict_argmax_masks(planes: List[torch.Tensor]) -> List[torch.Tensor]:
            """P1-3: Symmetric order-independent ownership — equal positive max logits abstain instead of favoring index 0!"""
            if len(planes) == 1:
                return [planes[0] > 0.0]
            stk = torch.stack(planes, dim=0)
            max_v = stk.max(dim=0).values
            is_max = (stk == max_v.unsqueeze(0)) & (stk > 0.0)
            uniq_w = is_max.sum(dim=0) == 1
            return [is_max[i] & uniq_w for i in range(len(planes))]

        ord_raw_planes = [logits_ord[m] if ord_valid[m] else neg_plane for m in target_ids]
        target_set_ord = set(target_ids)
        has_ord_hist_overlap = False
        if has_any_multi_obj and (not has_ord_overlap):
            for r in range(self.K_obj):
                if not self.obj_inited[r]:
                    continue
                ltm_r = self.last_trusted_mask[r] if (hasattr(self, "last_trusted_mask") and r < len(self.last_trusted_mask)) else None
                if ltm_r is None:
                    continue
                r_prot = (
                    (r not in target_set_ord)
                    or ord_valid.get(r, False)
                    or (not ord_finite.get(r, True))
                    or (raw_area_ord.get(r, 0.0) > max_fg_area)
                    or (int(self.absent_streak[r]) < 1)
                )
                if not r_prot:
                    continue
                ltm_r_t = torch.from_numpy(ltm_r > 0).to(self.device)
                for idx_m, m in enumerate(target_ids):
                    if m != r and ord_valid[m]:
                        pos_m_t = pos_ord_u8[idx_m] if (pos_ord_u8 is not None) else (ord_raw_planes[idx_m] > 0.0)
                        if bool((pos_m_t & ltm_r_t).any().item()):
                            has_ord_hist_overlap = True
                            break
                if has_ord_hist_overlap:
                    break
        if has_ord_overlap or has_ord_hist_overlap:
            _ensure_depth_ctx()
            ord_eff = _apply_depth_dispute_sym(
                ord_raw_planes, ord_valid, z_ref_ord,
                ord_support_planes=None, ambig_mask=ambig_shared_t, suppress_claims=suppress_ord_t,
            )
        else:
            ord_eff = ord_raw_planes
        # Compute next track_calls/obs_step in local working map (committed atomically ONLY in Phase 4!).
        next_track_calls: Dict[int, int] = {m: self.track_calls[m] + 1 for m in target_ids}
        ord_bool_t = _strict_argmax_masks(ord_eff)
        ord_u8_batch = torch.stack(ord_bool_t, dim=0).to(torch.uint8).cpu().numpy()
        ord_u8: Dict[int, np.ndarray] = {m: ord_u8_batch[idx_m] for idx_m, m in enumerate(target_ids)}
        ord_area: Dict[int, float] = {m: float(ord_u8[m].sum()) for m in target_ids}

        # Phase 2: Decode self-healing probe proposals (initial probe OR 2nd-frame causal confirmation probe!)
        sx = float(self.img_size) / float(W)
        sy = float(self.img_size) / float(H)
        outs_probe: Dict[int, dict] = {}
        logits_probe: Dict[int, torch.Tensor] = {}
        obj_scores_probe: Dict[int, float] = {}
        raw_area_probe: Dict[int, float] = {}
        probe_prompt_xy: Dict[int, Tuple[int, int]] = {}
        probe_active: Dict[int, bool] = {m: False for m in target_ids}
        probe_is_confirm: Dict[int, bool] = {m: False for m in target_ids}
        if depth_m is not None:
            for m in target_ids:
                tc_m = next_track_calls[m]
                is_confirm_turn = (
                    self._pending_promo[m] is not None
                    and tc_m == self._pending_promo[m]["call"] + 1
                )
                is_periodic_turn = (self._pending_promo[m] is None) and (tc_m % 8 == 0)
                if (
                    self.init_area[m] < 2500.0
                    and self.promoted_count[m] < 2
                    and (is_confirm_turn or is_periodic_turn)
                    and ord_valid[m]
                    and ord_area[m] >= 140.0
                ):
                    dist = cv2.distanceTransform(ord_u8[m], cv2.DIST_L2, 5)
                    py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
                    pts = torch.tensor([[[px * sx, py * sy]]], device=self.device, dtype=torch.float32)
                    lbls = torch.tensor([[1]], device=self.device, dtype=torch.int32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_p = self.model.track_step(
                            frame_idx=0, is_init_cond_frame=True,
                            current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos_embeds,
                            feat_sizes=feat_sizes, point_inputs={"point_coords": pts, "point_labels": lbls},
                            mask_inputs=None,
                            output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                            num_frames=1, track_in_reverse=False, run_mem_encoder=False,
                        )
                    p_fin = bool(
                        torch.isfinite(out_p["pred_masks"]).all().item()
                        and torch.isfinite(out_p["object_score_logits"]).all().item()
                    )
                    if not p_fin:
                        continue
                    p_sc = float(out_p["object_score_logits"].item())
                    lp_hw = F.interpolate(out_p["pred_masks"].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                    if not bool(torch.isfinite(lp_hw).all().item()):
                        continue
                    # Measure probe raw area BEFORE entrant subtraction (prevents masked explosion or hidden clipping!)
                    p_raw_a = float((lp_hw > 0.0).sum().item())
                    if entrant_claim_t is not None:
                        lp_hw = torch.where(entrant_claim_t, torch.full_like(lp_hw, -10.0), lp_hw)
                    if math.isfinite(p_sc) and p_sc > 0.0 and p_raw_a <= max_fg_area:
                        outs_probe[m] = out_p
                        logits_probe[m] = lp_hw
                        obj_scores_probe[m] = p_sc
                        raw_area_probe[m] = p_raw_a
                        probe_prompt_xy[m] = (int(px), int(py))
                        probe_active[m] = True
                        probe_is_confirm[m] = is_confirm_turn

        # Phase 3: Joint Non-Overlapping Ownership Resolution across ALL valid ordinary + promoted proposals!
        # Re-runs ownership cleanly whenever any probe reverts OR trims disconnected blobs so released pixels return!
        final_owned_t: Dict[int, torch.Tensor] = {}
        final_u8_map: Dict[int, np.ndarray] = {}
        if not any(probe_active.values()):
            for idx_m, m in enumerate(target_ids):
                final_owned_t[m] = ord_bool_t[idx_m]
                final_u8_map[m] = ord_u8[m]
        else:
            # Stage 3: Unified Live-Depth + Trusted-Core + Exact-Argmax Joint Resolution across ALL valid ordinary & probe masks!
            # 1. Precompute per-object reference depths & rival-core suppressions via the SAME unified joint estimator!
            z_ref_p3: Dict[int, Optional[float]] = {}
            ambig_p3_t: Optional[torch.Tensor] = ambig_shared_t
            suppress_p3_t: Dict[int, torch.Tensor] = {}
            raw_logits_probe: Dict[int, torch.Tensor] = {
                m: logits_probe[m].clone() for m in target_ids if probe_active[m]
            }

            def _refresh_p3_depth_refs(use_planes: Optional[Dict[int, torch.Tensor]] = None) -> None:
                nonlocal z_ref_p3, ambig_p3_t, suppress_p3_t
                if not has_any_multi_obj:
                    z_ref_p3 = {}
                    ambig_p3_t = ambig_shared_t
                    suppress_p3_t = {}
                    return
                if not any(probe_active.values()):
                    z_ref_p3 = dict(z_ref_ord)
                    ambig_p3_t = ambig_shared_t
                    suppress_p3_t = dict(suppress_ord_t)
                    return
                _ensure_depth_ctx()
                p3_est_planes = [
                    (use_planes[m] if (use_planes is not None and m in use_planes) else raw_logits_probe[m])
                    if probe_active[m]
                    else (ord_eff[idx_m] if ord_valid[m] else neg_plane)
                    for idx_m, m in enumerate(target_ids)
                ]
                p3_est_valid = {m: bool(probe_active[m] or ord_valid[m]) for m in target_ids}
                p3_override = {
                    j: float(self._pending_promo[j]["z_med"])
                    for j in target_ids
                    if probe_active[j] and probe_is_confirm[j] and self._pending_promo[j] is not None
                }
                z_ref_p3, ambig_p3_t, suppress_p3_t = _estimate_joint_depth_refs(
                    p3_est_planes, p3_est_valid, prev_z_override=p3_override, ord_support_planes=ord_eff,
                )

            _refresh_p3_depth_refs()

            # Stage 3A (P1-3): Evaluate ALL probes simultaneously against ONE frozen active snapshot (order-invariant!)
            probe_active_3a_snap = dict(probe_active)
            drop_3a: List[int] = []
            for idx_m, m in enumerate(target_ids):
                if not probe_active_3a_snap[m]:
                    continue
                scr_planes = [raw_logits_probe[m].clone() if k == m else (ord_eff[ik] if ord_valid[k] else neg_plane) for ik, k in enumerate(target_ids)]
                scr_valid = {k: bool(k == m or ord_valid[k]) for k in target_ids}
                scr_eff = _apply_depth_dispute_sym(
                    scr_planes, scr_valid, z_ref_p3,
                    ord_support_planes=ord_eff, ambig_mask=ambig_p3_t, suppress_claims=suppress_p3_t,
                )
                lp_scr = scr_eff[idx_m]
                screen_t = lp_scr > 0.0
                for idx_k, k in enumerate(target_ids):
                    if k != m and (not probe_active_3a_snap[k]) and ord_valid[k]:
                        k_ord_eff = ord_eff[idx_k]
                        # P1-3: Symmetric tie abstention (equal positive logits never favor lower index!)
                        k_beats_m = (k_ord_eff >= lp_scr)
                        screen_t = screen_t & (~((k_ord_eff > 0.0) & k_beats_m))
                screen_u8 = screen_t.to(torch.uint8).cpu().numpy()
                if probe_is_confirm[m] and self._pending_promo[m] is not None:
                    ok_u, _ = self._validate_confirmation_mask(
                        screen_u8 > 0, self._pending_promo[m], depth_m, H, W,
                        ord_mask=ord_u8[m], prompt_xy=probe_prompt_xy.get(m),
                    )
                else:
                    ok_u, _ = self._validate_promotion_mask(screen_u8 > 0, ord_u8[m], depth_m, H, W)
                if not ok_u:
                    ov_other_probe = any(
                        (k != m and probe_active_3a_snap[k] and bool((screen_t & (raw_logits_probe[k] > 0.0)).any().item()))
                        for k in target_ids
                    )
                    if not ov_other_probe:
                        drop_3a.append(m)
                    else:
                        p2_planes = [raw_logits_probe[k].clone() if probe_active_3a_snap[k] else (ord_eff[ik] if ord_valid[k] else neg_plane) for ik, k in enumerate(target_ids)]
                        p2_valid = {k: bool(probe_active_3a_snap[k] or ord_valid[k]) for k in target_ids}
                        p2_eff = _apply_depth_dispute_sym(
                            p2_planes, p2_valid, z_ref_p3,
                            ord_support_planes=ord_eff, ambig_mask=ambig_p3_t, suppress_claims=suppress_p3_t,
                        )
                        p2_own = _strict_argmax_masks(p2_eff)
                        scr2 = p2_own[idx_m]
                        scr2_u8 = scr2.to(torch.uint8).cpu().numpy()
                        if probe_is_confirm[m] and self._pending_promo[m] is not None:
                            ok_u2, _ = self._validate_confirmation_mask(
                                scr2_u8 > 0, self._pending_promo[m], depth_m, H, W,
                                ord_mask=ord_u8[m], prompt_xy=probe_prompt_xy.get(m),
                            )
                        else:
                            ok_u2, _ = self._validate_promotion_mask(scr2_u8 > 0, ord_u8[m], depth_m, H, W)
                        if not ok_u2:
                            drop_3a.append(m)

            if drop_3a:
                for dm in drop_3a:
                    probe_active[dm] = False
                _refresh_p3_depth_refs()

            # Stage 3B: Joint non-overlapping resolution across surviving probes + ordinary masks,
            # with SYMMETRIC smooth relative-depth + trusted-core arbitration and post-elimination recomputation!
            if not any(probe_active.values()):
                for idx_m, m in enumerate(target_ids):
                    final_owned_t[m] = ord_bool_t[idx_m]
                    final_u8_map[m] = ord_u8[m]
            else:
                work_logits_probe: Dict[int, torch.Tensor] = {
                    m: raw_logits_probe[m].clone() for m in target_ids if probe_active[m]
                }
                for _pass in range(2 * len(target_ids) + 4):
                    base_cands = []
                    cand_valid_p3: Dict[int, bool] = {}
                    for idx_m, m in enumerate(target_ids):
                        if probe_active[m]:
                            base_cands.append(work_logits_probe[m])
                            cand_valid_p3[m] = True
                        elif ord_valid[m]:
                            base_cands.append(ord_eff[idx_m])
                            cand_valid_p3[m] = True
                        else:
                            base_cands.append(neg_plane)
                            cand_valid_p3[m] = False
                    cand_list = _apply_depth_dispute_sym(
                        base_cands, cand_valid_p3, z_ref_p3,
                        ord_support_planes=ord_eff, ambig_mask=ambig_p3_t, suppress_claims=suppress_p3_t,
                    )
                    joint_own_list = _strict_argmax_masks(cand_list)
                    pass_own_t: Dict[int, torch.Tensor] = {}
                    pass_own_u8: Dict[int, np.ndarray] = {}
                    pass_conn: Dict[int, np.ndarray] = {}
                    failed_probes: List[int] = []
                    for idx_m, m in enumerate(target_ids):
                        own_t = joint_own_list[idx_m]
                        own_u8 = own_t.to(torch.uint8).cpu().numpy()
                        pass_own_t[m] = own_t
                        pass_own_u8[m] = own_u8
                        if probe_active[m]:
                            if probe_is_confirm[m] and self._pending_promo[m] is not None:
                                ok_p, conn_bool = self._validate_confirmation_mask(
                                    own_u8 > 0, self._pending_promo[m], depth_m, H, W,
                                    ord_mask=ord_u8[m], prompt_xy=probe_prompt_xy.get(m),
                                )
                            else:
                                ok_p, conn_bool = self._validate_promotion_mask(own_u8 > 0, ord_u8[m], depth_m, H, W)
                            if not ok_p:
                                failed_probes.append(m)
                            else:
                                pass_conn[m] = conn_bool
                    if failed_probes:
                        # P1-3: Simultaneous permutation-invariant removal of ALL failing probes tied at minimum area (ZERO slot-ID tiebreak!)
                        min_fail_area = min(int(pass_own_u8[mid].sum()) for mid in failed_probes)
                        for drop_m in failed_probes:
                            if int(pass_own_u8[drop_m].sum()) == min_fail_area:
                                probe_active[drop_m] = False
                        work_logits_probe = {
                            m: raw_logits_probe[m].clone() for m in target_ids if probe_active[m]
                        }
                        _refresh_p3_depth_refs(work_logits_probe)
                        if not any(probe_active.values()):
                            for idx_m, m in enumerate(target_ids):
                                final_owned_t[m] = ord_bool_t[idx_m]
                                final_u8_map[m] = ord_u8[m]
                            break
                        continue
                    any_trimmed = False
                    for m in target_ids:
                        if probe_active[m]:
                            conn_bool = pass_conn[m]
                            trimmed_px = int(((pass_own_u8[m] > 0) & (~conn_bool)).sum())
                            if trimmed_px > 0:
                                conn_t = torch.from_numpy(conn_bool).to(self.device)
                                trimmed_t = pass_own_t[m] & (~conn_t)
                                work_logits_probe[m] = torch.where(trimmed_t, neg_plane, work_logits_probe[m])
                                any_trimmed = True
                            final_u8_map[m] = conn_bool.astype(np.uint8)
                            final_owned_t[m] = torch.from_numpy(conn_bool).to(self.device)
                        else:
                            final_u8_map[m] = pass_own_u8[m]
                            final_owned_t[m] = pass_own_t[m]
                    if not any_trimmed:
                        break
                    _refresh_p3_depth_refs(work_logits_probe)

        # Phase 4: Transactional Post-Competition Admission, Vectorized Independent Depth Quarantine, & Atomic Commit!
        # Stage EVERY memory encoding, pointer, counter, and trusted-history update in local dicts FIRST,
        # synchronize `sync_stream` (if provided) BEFORE publishing ANY object mutation!
        batch_ord_mem: List[Tuple[int, int, torch.Tensor, torch.Tensor, dict]] = []
        single_mem: List[Tuple[int, int, bool, bool, bool, float, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, dict]] = []
        staged_updates: Dict[int, dict] = {}
        any_surviving_probe = any(probe_active.values())
        z_ref_fin = z_ref_p3 if any_surviving_probe else z_ref_ord
        ambig_fin_t = ambig_p3_t if any_surviving_probe else ambig_shared_t
        amb_fin_np = ambig_fin_t.cpu().numpy() if ambig_fin_t is not None else None

        for m in target_ids:
            fi = self.mem_step[m]
            tc_m = next_track_calls[m]
            is_promo = probe_active[m]
            is_confirmed_cond = is_promo and probe_is_confirm[m]
            pend_next = self._pending_promo[m]
            if (not is_promo) and (pend_next is not None) and (tc_m > pend_next["call"]):
                pend_next = None

            out_sel = outs_probe[m] if is_promo else outs_ord[m]
            obj_score = obj_scores_probe[m] if is_promo else obj_scores_ord[m]
            own_t = final_owned_t[m]
            own_u8 = final_u8_map[m]
            area = float(own_u8.sum())

            if (not is_promo) and ((not ord_valid[m]) or (area > max_fg_area) or (area < 1.0)):
                out_masks[m] = np.zeros((H, W), dtype=np.uint8)
                # P1-E / P1-6: Distinguish nonfinite invalid decoder output vs genuine SAM absence vs exploded vs ownership loss!
                if not ord_finite[m]:
                    m_rsn = "INVALID_NONFINITE"
                elif obj_scores_ord[m] <= 0.0:
                    m_rsn = "ABSENT"
                elif (raw_area_ord[m] > max_fg_area) or (area > max_fg_area):
                    m_rsn = "REJECTED_EXPLODED"
                elif raw_area_ord[m] >= 1.0 and area < 1.0:
                    m_rsn = "LOST_OWNERSHIP"
                else:
                    m_rsn = "ABSENT"
                staged_updates[m] = {
                    "rejected": True, "pending_promo": None,
                    "mem_entry": None, "is_confirmed_cond": False, "is_promo": False,
                    "new_z_med": None, "new_trusted_mask": None, "area": 0.0,
                    "mask_reason": m_rsn,
                }
                continue

            out_masks[m] = own_u8
            # Overlap-independent, O(A_ROI + N_ok log N_ok) vectorized memory quarantine (P0-8C, P1-4, Sec 6.4):
            # 1) Strip unresolved ambiguous pixels (post-probe-elimination!)
            # 2) Compute per-object local depth ref independently of global overlap flags
            # 3) Vectorized bincount + composite sort per-component stats (sub-millisecond even at 259+ CCs!)
            # 4) Explicit zero-border (BORDER_CONSTANT, borderValue=0) erosion & per-component far-depth check
            mem_own_t = own_t
            mem_own_u8 = own_u8
            mem_quarantined = False
            mem_b_np = own_u8 > 0
            z_rm_amb = z_ref_fin.get(m) if isinstance(z_ref_fin, dict) else None
            if (amb_fin_np is not None) and (z_rm_amb is None) and bool((mem_b_np & amb_fin_np).any()):
                mem_b_np = mem_b_np & (~amb_fin_np)
                mem_quarantined = True
            if depth_m is not None and d_ok_global_np is not None and bool(mem_b_np.any()):
                ys_q, xs_q = np.nonzero(mem_b_np)
                y0_q, y1_q = int(ys_q.min()), int(ys_q.max()) + 1
                x0_q, x1_q = int(xs_q.min()), int(xs_q.max()) + 1
                sub_m = mem_b_np[y0_q:y1_q, x0_q:x1_q]
                sub_d = depth_m[y0_q:y1_q, x0_q:x1_q]
                sub_ok = d_ok_global_np[y0_q:y1_q, x0_q:x1_q] & sub_m
                ltm_m = self.last_trusted_mask[m] if (hasattr(self, "last_trusted_mask") and m < len(self.last_trusted_mask)) else None
                sub_ltm = (ltm_m[y0_q:y1_q, x0_q:x1_q] > 0) if ltm_m is not None else None
                n_cc, labels_q = cv2.connectedComponents(sub_m.astype(np.uint8), connectivity=8)

                # Per-object local depth reference (100% invariant to unrelated objects overlapping!)
                z_self_m, core_anchored_m = _estimate_self_depth_ref(m, mem_b_np)
                z_rm = z_ref_fin.get(m) if (isinstance(z_ref_fin, dict) and (m in z_ref_fin) and (z_ref_fin[m] is not None)) else z_self_m

                if n_cc > 1:
                    lab_flat = labels_q.ravel()
                    ok_flat = sub_ok.ravel()
                    cc_areas = np.bincount(lab_flat, minlength=n_cc)
                    ok_labs = lab_flat[ok_flat]
                    ok_ds = sub_d.ravel()[ok_flat]
                    cc_nd = np.bincount(ok_labs, minlength=n_cc)
                    if sub_ltm is not None:
                        cc_ltm = np.bincount(lab_flat[sub_ltm.ravel()], minlength=n_cc)
                    else:
                        cc_ltm = np.zeros(n_cc, dtype=np.int64)
                    if z_rm is not None and ok_ds.size > 0:
                        cc_near_ref = np.bincount(ok_labs[np.abs(ok_ds - float(z_rm)) <= 0.045], minlength=n_cc)
                    else:
                        cc_near_ref = np.zeros(n_cc, dtype=np.int64)

                    # Exact grouped per-component median depth via single O(N_ok log N_ok) composite sort!
                    cc_med_z: List[Optional[float]] = [None] * n_cc
                    if ok_ds.size > 0:
                        # ok_ds strictly in (0.08, 3.0), so cid*4.0 + d preserves exact float32 depth precision in float64!
                        comp_key = ok_labs.astype(np.float64) * 4.0 + ok_ds.astype(np.float64)
                        comp_key.sort()
                        starts = np.empty(n_cc + 1, dtype=np.int64)
                        starts[0] = 0
                        np.cumsum(cc_nd, out=starts[1:])
                        valid_cids = np.nonzero(cc_nd[1:] >= 8)[0] + 1
                        for cid_i in valid_cids.tolist():
                            s0 = int(starts[cid_i])
                            cnt_i = int(cc_nd[cid_i])
                            mid_i = s0 + (cnt_i // 2)
                            base_c = 4.0 * float(cid_i)
                            if (cnt_i & 1) == 1:
                                cc_med_z[cid_i] = float(comp_key[mid_i] - base_c)
                            else:
                                cc_med_z[cid_i] = float(0.5 * (comp_key[mid_i - 1] + comp_key[mid_i]) - base_c)

                    # Select main component in O(n_cc) using scalar arrays (ZERO ROI scans per component!)
                    cids_all = range(1, n_cc)
                    if z_rm is not None and int(cc_near_ref[1:].max()) >= 16:
                        main_cid = max(cids_all, key=lambda c: (int(cc_near_ref[c]), int(cc_ltm[c]), int(cc_areas[c])))
                    elif int(cc_ltm[1:].max()) >= 32 and any(int(cc_ltm[c]) >= 32 and int(cc_nd[c]) >= 8 for c in cids_all):
                        main_cid = max([c for c in cids_all if int(cc_nd[c]) >= 8], key=lambda c: (int(cc_ltm[c]), int(cc_nd[c]), int(cc_areas[c])))
                    else:
                        main_cid = max(cids_all, key=lambda c: (int(cc_nd[c]), int(cc_areas[c])))

                    z_primary = float(z_rm) if z_rm is not None else cc_med_z[main_cid]
                    if z_primary is not None:
                        # Drop ALL far disconnected secondary components in ONE O(A_ROI) LUT indexing pass!
                        drop_cid = np.zeros(n_cc, dtype=bool)
                        for c in cids_all:
                            if c == main_cid:
                                continue
                            cz = cc_med_z[c]
                            if cz is not None and abs(cz - z_primary) > 0.045:
                                drop_cid[c] = True
                        drop_sub = drop_cid[labels_q]

                        # Quarantine genuine bimodal touching foreign depth spills inside main_cid:
                        # - Explicit BORDER_CONSTANT borderValue=0 on 3x3 erosion (zero ROI-extent dependence, P1-4!)
                        # - Per-component far-depth eroded interior check >= 48 (fragments cannot sum to 48, P1-4!)
                        # - When z_primary is anchored by m's own trusted spatial core, n_near_m >= 64 suffices even if spill > body (P0-8C)!
                        main_dok = (labels_q == main_cid) & sub_ok
                        n_md = int(main_dok.sum())
                        if n_md >= 64:
                            dz_main = np.abs(sub_d[main_dok] - z_primary)
                            n_near_m = int((dz_main <= 0.045).sum())
                            n_mid_m = int(((dz_main > 0.045) & (dz_main <= 0.080)).sum())
                            n_far_m = int((dz_main > 0.080).sum())
                            near_ok = (n_near_m >= 64) if core_anchored_m else (n_near_m >= int(0.55 * n_md))
                            mid_cap = max(16, int(0.25 * min(n_near_m, n_far_m))) if core_anchored_m else max(16, int(0.25 * n_far_m))
                            if near_ok and n_far_m >= max(64, int(0.10 * n_md)) and n_mid_m < mid_cap:
                                far_sub = (main_dok & (np.abs(sub_d - z_primary) > 0.080)).astype(np.uint8)
                                n_fc, fc_labels = cv2.connectedComponents(far_sub, connectivity=8)
                                if n_fc > 1:
                                    far_eroded = cv2.erode(
                                        far_sub,
                                        np.ones((3, 3), dtype=np.uint8),
                                        iterations=1,
                                        borderType=cv2.BORDER_CONSTANT,
                                        borderValue=0,
                                    )
                                    eroded_fc_cnt = np.bincount(fc_labels[far_eroded > 0], minlength=n_fc)
                                    drop_fc = np.zeros(n_fc, dtype=bool)
                                    drop_fc[1:] = eroded_fc_cnt[1:] >= 48
                                    if bool(drop_fc.any()):
                                        drop_sub |= drop_fc[fc_labels]
                        if bool(drop_sub.any()):
                            mem_b_np[y0_q:y1_q, x0_q:x1_q] = sub_m & (~drop_sub)
                            mem_quarantined = True

            # P0-9 / P0-8B / P0-6C / P0-4B/C: BOTH ordinary memory AND permanent conditioning (plus returned masks!)
            # MUST consume the EXACT SAME rival-core ownership protection (active, failed, first-frame dropout, OR omitted)!
            if has_any_multi_obj and bool(mem_b_np.any()):
                ltm_m_c = self.last_trusted_mask[m] if (hasattr(self, "last_trusted_mask") and m < len(self.last_trusted_mask)) else None
                m_not_own_c = (ltm_m_c == 0) if ltm_m_c is not None else np.ones((H, W), dtype=bool)
                zm_c = z_ref_fin.get(m) if (isinstance(z_ref_fin, dict) and z_ref_fin.get(m) is not None) else (self.last_z_med[m] if m < len(self.last_z_med) else None)
                rival_core_strip = np.zeros((H, W), dtype=bool)
                for r in range(self.K_obj):
                    if r == m or (not self.obj_inited[r]):
                        continue
                    r_prot_c = (
                        (r not in target_set_ord)
                        or (ord_valid.get(r, False) and raw_area_ord.get(r, 0.0) > 0.0)
                        or probe_active.get(r, False)
                        or (not ord_finite.get(r, True))
                        or (raw_area_ord.get(r, 0.0) > max_fg_area)
                        or (int(self.absent_streak[r]) < 1)
                    )
                    if not r_prot_c:
                        continue
                    ltm_r_c = self.last_trusted_mask[r] if (hasattr(self, "last_trusted_mask") and r < len(self.last_trusted_mask)) else None
                    if ltm_r_c is None:
                        continue
                    r_prev_c = ltm_r_c > 0
                    r_core_c = r_prev_c
                    r_om_c = r_prev_c
                    # P0-6: Release vacated pixels ONLY when rival r physically moved to a depth-corroborated
                    # destination AND its omitted historical surface is no longer unchanged at `last_trusted_depth`!
                    zr_hist_c = self.last_z_med[r] if (hasattr(self, "last_z_med") and r < len(self.last_z_med)) else None
                    zr_c = z_ref_fin.get(r) if (isinstance(z_ref_fin, dict) and z_ref_fin.get(r) is not None) else zr_hist_c
                    ltd_r_c = self.last_trusted_depth[r] if (hasattr(self, "last_trusted_depth") and r < len(self.last_trusted_depth)) else None
                    if (r in target_set_ord) and (ord_valid.get(r, False) or probe_active.get(r, False)):
                        r_cur_u8 = final_u8_map.get(r)
                        if r_cur_u8 is not None:
                            r_cur_b = r_cur_u8 > 0
                            r_pa = int(r_prev_c.sum())
                            r_om = r_prev_c & (~r_cur_b)
                            r_om_c = r_om
                            min_cred_rc = max(180, int(0.35 * self.init_area[r])) if r < len(self.init_area) else 180
                            if r_pa >= 32 and bool(r_om.any()):
                                moved_rc = self._is_rival_truly_moved(
                                    r_prev_c, r_cur_b, r_om, min_cred_rc,
                                    depth_m, d_ok_global_np, zr_hist_c, zr_c, ltd_r_c,
                                )
                                if moved_rc:
                                    r_core_c = r_prev_c & r_cur_b
                                    r_om_c = np.zeros((H, W), dtype=bool)
                    ov_rc = mem_b_np & r_core_c & m_not_own_c
                    if not bool(ov_rc.any()):
                        continue
                    if (
                        depth_m is not None
                        and d_ok_global_np is not None
                        and (zm_c is not None)
                        and (zr_c is not None)
                        and abs(float(zm_c) - float(zr_c)) >= 1e-3
                    ):
                        ys_rc, xs_rc = np.nonzero(ov_rc)
                        d_rc = depth_m[ys_rc, xs_rc]
                        dok_rc = d_ok_global_np[ys_rc, xs_rc]
                        dz_rc = abs(float(zm_c) - float(zr_c))
                        tol_m_c = min(0.045, max(0.025, 0.35 * dz_rc))
                        mar_c = min(0.035, max(0.018, 0.40 * dz_rc))
                        err_m_c = np.abs(d_rc - float(zm_c))
                        m_wins_1d = dok_rc & (err_m_c <= tol_m_c) & ((err_m_c + mar_c) < np.abs(d_rc - float(zr_c)))
                        om_rc = r_om_c[ys_rc, xs_rc]
                        if bool(om_rc.any()):
                            if ltd_r_c is not None and ltd_r_c.shape == depth_m.shape:
                                ltd_rc = ltd_r_c[ys_rc, xs_rc]
                                unch_rc = (ltd_rc > 0.08) & dok_rc & (np.abs(d_rc - ltd_rc) <= 0.015)
                                m_wins_1d = m_wins_1d & ((~om_rc) | (~unch_rc))
                            if zr_hist_c is not None:
                                m_wins_hc = (err_m_c + mar_c) < np.abs(d_rc - float(zr_hist_c))
                                m_wins_1d = m_wins_1d & ((~om_rc) | m_wins_hc)
                        if bool(m_wins_1d.any()):
                            ov_rc = ov_rc.copy()
                            ov_rc[ys_rc[m_wins_1d], xs_rc[m_wins_1d]] = False
                    rival_core_strip |= ov_rc
                if bool(rival_core_strip.any()):
                    mem_b_np = mem_b_np & (~rival_core_strip)
                    mem_quarantined = True
                    if out_masks[m] is not None:
                        out_masks[m] = np.where(rival_core_strip, np.uint8(0), out_masks[m])

            # P0-3B / P0-5 / P1-1: Fast bbox-gated, ROI-localized shared rival relevance across stripping & history!
            ltm_m3 = self.last_trusted_mask[m] if (hasattr(self, "last_trusted_mask") and m < len(self.last_trusted_mask)) else None
            m_scope_b = (mem_b_np | (ltm_m3 > 0)) if (ltm_m3 is not None) else mem_b_np
            _r_any = np.flatnonzero(m_scope_b.any(axis=1))
            if _r_any.size > 0:
                _c_any = np.flatnonzero(m_scope_b[_r_any[0] : _r_any[-1] + 1].any(axis=0))
                m_bb = (
                    max(0, int(_r_any[0]) - 1),
                    min(H, int(_r_any[-1]) + 2),
                    max(0, int(_c_any[0]) - 1),
                    min(W, int(_c_any[-1]) + 2),
                )
            else:
                m_bb = None
            idx_m_p4 = target_ids.index(m) if (m in target_ids) else -1
            rel_rivals_p4: Dict[int, np.ndarray] = {}
            def _rival_depth_cands_p4(r_id: int) -> List[float]:
                out_rz: List[float] = []
                zr_rf = z_ref_fin.get(r_id) if isinstance(z_ref_fin, dict) else None
                zr_hs = self.last_z_med[r_id] if (hasattr(self, "last_z_med") and r_id < len(self.last_z_med)) else None
                if zr_rf is not None:
                    out_rz.append(float(zr_rf))
                if (zr_hs is not None) and all(abs(float(zr_hs) - ze) >= 1e-4 for ze in out_rz):
                    out_rz.append(float(zr_hs))
                if (depth_m is not None) and (d_ok_global_np is not None):
                    r_live_m = final_u8_map.get(r_id)
                    r_live_b = (r_live_m > 0) if r_live_m is not None else None
                    if (r_live_b is None or int((r_live_b & d_ok_global_np).sum()) < 8) and (r_id in target_ids):
                        idx_rl = target_ids.index(r_id)
                        r_live_b = (ord_raw_planes[idx_rl] > 0.0).detach().cpu().numpy()
                    if r_live_b is not None:
                        r_unc_d = r_live_b & (~m_scope_b) & d_ok_global_np
                        if int(r_unc_d.sum()) >= 8:
                            zr_lv = float(np.median(depth_m[r_unc_d]))
                        else:
                            r_all_d = r_live_b & d_ok_global_np
                            zr_lv = float(np.median(depth_m[r_all_d])) if int(r_all_d.sum()) >= 8 else None
                        if (zr_lv is not None) and ((zr_hs is None) or (abs(zr_lv - float(zr_hs)) <= 0.150)):
                            if all(abs(zr_lv - ze) >= 1e-4 for ze in out_rz):
                                out_rz.append(zr_lv)
                return out_rz

            if m_bb is not None:
                my0, my1, mx0, mx1 = m_bb
                for r_m3 in range(self.K_obj):
                    if r_m3 == m or (not self.obj_inited[r_m3]):
                        continue
                    r_fin_m3 = final_u8_map.get(r_m3)
                    ltm_r_m3 = self.last_trusted_mask[r_m3] if (hasattr(self, "last_trusted_mask") and r_m3 < len(self.last_trusted_mask)) else None
                    # Fast ROI-only overlap count strictly inside object m's tight bounding box!
                    r_roi_m3: Optional[np.ndarray] = None
                    if r_fin_m3 is not None:
                        rf_sl = r_fin_m3[my0:my1, mx0:mx1] > 0
                        if bool(rf_sl.any()):
                            r_roi_m3 = rf_sl
                    if ltm_r_m3 is not None:
                        lr_sl = ltm_r_m3[my0:my1, mx0:mx1] > 0
                        if bool(lr_sl.any()):
                            r_roi_m3 = lr_sl if r_roi_m3 is None else (r_roi_m3 | lr_sl)
                    if has_ord_overlap and (idx_m_p4 >= 0) and (r_m3 in target_ids):
                        idx_r_p4 = target_ids.index(r_m3)
                        raw_ov_t = (ord_raw_planes[idx_m_p4][my0:my1, mx0:mx1] > 0.0) & (ord_raw_planes[idx_r_p4][my0:my1, mx0:mx1] > 0.0)
                        if int(raw_ov_t.sum().item()) >= 1:
                            raw_r_sl = (ord_raw_planes[idx_r_p4][my0:my1, mx0:mx1] > 0.0).detach().cpu().numpy()
                            r_roi_m3 = raw_r_sl if r_roi_m3 is None else (r_roi_m3 | raw_r_sl)
                    if r_roi_m3 is not None:
                        ov_p4_cnt = int((m_scope_b[my0:my1, mx0:mx1] & r_roi_m3).sum())
                        is_rel_r = ov_p4_cnt >= 16
                        # P0-5A/B: Also admit 1..15 px rival overlap when m's ROI holds >=16 pixels at rival's distinct
                        # depth — evaluating BOTH historical AND credible live depths of BOTH m AND rival consistently!
                        if (not is_rel_r) and (ov_p4_cnt >= 1) and (depth_m is not None) and (d_ok_global_np is not None):
                            zm_h3 = self.last_z_med[m] if (hasattr(self, "last_z_med") and m < len(self.last_z_med)) else None
                            zm_l3 = z_ref_fin.get(m) if isinstance(z_ref_fin, dict) else None
                            zm_cands_p4: List[float] = []
                            if zm_h3 is not None:
                                zm_cands_p4.append(float(zm_h3))
                            if (zm_l3 is not None) and ((zm_h3 is None) or (abs(float(zm_l3) - float(zm_h3)) <= 0.150)):
                                zm_cands_p4.append(float(zm_l3))
                            zr_cands_p4 = _rival_depth_cands_p4(r_m3)
                            if zr_cands_p4 and zm_cands_p4:
                                d_roi_p4 = depth_m[my0:my1, mx0:mx1]
                                dok_roi_p4 = d_ok_global_np[my0:my1, mx0:mx1]
                                ov_roi_p4 = m_scope_b[my0:my1, mx0:mx1] & r_roi_m3
                                dm_sl = d_roi_p4[mem_b_np[my0:my1, mx0:mx1] & dok_roi_p4]
                                for zm_c4 in zm_cands_p4:
                                    for zr_c4 in zr_cands_p4:
                                        dz_p4r = abs(zr_c4 - zm_c4)
                                        if dz_p4r < 0.015:
                                            continue
                                        tol_p4r = min(0.030, max(0.012, 0.45 * dz_p4r))
                                        ov_not_own_r4 = bool(
                                            (ov_roi_p4 & ((~dok_roi_p4) | (np.abs(d_roi_p4 - zm_c4) > tol_p4r))).any()
                                        )
                                        if ov_not_own_r4 and (int((np.abs(dm_sl - zr_c4) <= tol_p4r).sum()) >= 16):
                                            is_rel_r = True
                                            break
                                    if is_rel_r:
                                        break
                        if is_rel_r:
                            rel_rivals_p4[r_m3] = r_roi_m3

            if (depth_m is not None) and (d_ok_global_np is not None) and rel_rivals_p4 and (m_bb is not None):
                my0, my1, mx0, mx1 = m_bb
                prev_z_m3 = self.last_z_med[m] if (hasattr(self, "last_z_med") and m < len(self.last_z_med)) else None
                z_ref_m3 = z_ref_fin.get(m) if isinstance(z_ref_fin, dict) else None
                # P0-5: Preserve historical protection while consistently admitting credible live depth separation!
                z_prot_m3 = (
                    float(z_ref_m3)
                    if (prev_z_m3 is not None and z_ref_m3 is not None and abs(float(z_ref_m3) - float(prev_z_m3)) < 0.012)
                    else (float(prev_z_m3) if prev_z_m3 is not None else None)
                )
                z_live_cred_m3 = (
                    float(z_ref_m3)
                    if ((z_ref_m3 is not None) and ((z_prot_m3 is None) or (abs(float(z_ref_m3) - z_prot_m3) <= 0.150)))
                    else None
                )
                if (z_prot_m3 is not None) or (z_live_cred_m3 is not None):
                    rivals_m3 = []
                    for r_m3, r_roi_m3 in rel_rivals_p4.items():
                        for zr_f in _rival_depth_cands_p4(r_m3):
                            dz_h_m3 = abs(zr_f - z_prot_m3) if (z_prot_m3 is not None) else 0.0
                            dz_l_m3 = abs(zr_f - z_live_cred_m3) if (z_live_cred_m3 is not None) else 0.0
                            if max(dz_h_m3, dz_l_m3) >= 0.015:
                                tol_h_m3 = min(0.025, max(0.008, 0.45 * dz_h_m3)) if dz_h_m3 >= 0.015 else 0.025
                                tol_l_m3 = min(0.025, max(0.008, 0.45 * dz_l_m3)) if dz_l_m3 >= 0.015 else 0.025
                                rivals_m3.append((r_m3, zr_f, tol_h_m3, tol_l_m3, (dz_h_m3 >= 0.015), (dz_l_m3 >= 0.015), r_roi_m3))
                    if rivals_m3:
                        mem_roi_m3 = mem_b_np[my0:my1, mx0:mx1]
                        dok_roi_m3 = d_ok_global_np[my0:my1, mx0:mx1]
                        d_roi_m3 = depth_m[my0:my1, mx0:mx1]
                        ys_m3, xs_m3 = np.nonzero(mem_roi_m3 & dok_roi_m3)
                        n_holes_m3 = int((mem_roi_m3 & (~dok_roi_m3)).sum())
                        om_hist_ys = None
                        om_hist_xs = None
                        if ltm_m3 is not None:
                            om_b_roi = (ltm_m3[my0:my1, mx0:mx1] > 0) & (~mem_roi_m3)
                            for r_o3, r_f3 in final_u8_map.items():
                                if r_o3 != m and r_f3 is not None:
                                    om_b_roi = om_b_roi & (r_f3[my0:my1, mx0:mx1] == 0)
                            if bool(om_b_roi.any()):
                                om_hist_ys, om_hist_xs = np.nonzero(om_b_roi)
                        if ys_m3.size >= 16:
                            d_m3 = d_roi_m3[ys_m3, xs_m3]
                            strip_1d_m3 = np.zeros(d_m3.shape, dtype=bool)
                            rh_m3, rw_m3 = my1 - my0, mx1 - mx0
                            strip_bridge_2d = np.zeros((rh_m3, rw_m3), dtype=bool)
                            for _rm3, zr_m3, tol_h_m3, tol_l_m3, hist_sep_m3, live_sep_m3, r_roi_m3 in rivals_m3:
                                # P0-5A/B: Per-rival consistent historical/live reference selection!
                                # - Both separated: protect union of historical & live object surfaces.
                                # - Live separated only (e.g. hist 0.469 vs rival 0.455 = 14 mm, live 0.498 = 43 mm):
                                #   protect credible live surface (>=16 pixels) so historical proximity never shields rival!
                                # - Historical separated only: protect historical surface!
                                if hist_sep_m3 and live_sep_m3 and (z_prot_m3 is not None) and (z_live_cred_m3 is not None):
                                    tol_eff_m3 = min(tol_h_m3, tol_l_m3)
                                    dz_prot_r = np.minimum(np.abs(d_m3 - z_prot_m3), np.abs(d_m3 - z_live_cred_m3))
                                    use_ref_mode = "both"
                                elif live_sep_m3 and (z_live_cred_m3 is not None):
                                    tol_eff_m3 = tol_l_m3
                                    dz_prot_r = np.abs(d_m3 - z_live_cred_m3)
                                    if int((dz_prot_r <= tol_eff_m3).sum()) < 16:
                                        continue
                                    use_ref_mode = "live"
                                elif hist_sep_m3 and (z_prot_m3 is not None):
                                    tol_eff_m3 = tol_h_m3
                                    dz_prot_r = np.abs(d_m3 - z_prot_m3)
                                    use_ref_mode = "hist"
                                else:
                                    continue
                                n_prior_m3 = int((dz_prot_r <= tol_eff_m3).sum())
                                if om_hist_ys is not None:
                                    d_om_m3 = d_roi_m3[om_hist_ys, om_hist_xs]
                                    if use_ref_mode == "both":
                                        dz_om_m3 = np.minimum(np.abs(d_om_m3 - z_prot_m3), np.abs(d_om_m3 - z_live_cred_m3))
                                    elif use_ref_mode == "live":
                                        dz_om_m3 = np.abs(d_om_m3 - z_live_cred_m3)
                                    else:
                                        dz_om_m3 = np.abs(d_om_m3 - z_prot_m3)
                                    n_om_prior_m3 = int(((~dok_roi_m3[om_hist_ys, om_hist_xs]) | (dz_om_m3 <= tol_eff_m3)).sum())
                                else:
                                    n_om_prior_m3 = 0
                                if (n_prior_m3 + n_holes_m3 + n_om_prior_m3) >= 12:
                                    cand_1d_m3 = (np.abs(d_m3 - zr_m3) <= tol_eff_m3) & (dz_prot_r > tol_eff_m3)
                                    if int(cand_1d_m3.sum()) >= 16:
                                        # P1-1 / P0-5B: Restrict stripping to 8-connected components touching `r_roi_m3`
                                        # inside tight ROI, bridging bounded missing-depth holes through BOTH the
                                        # current/trusted historical footprint (`m_scope_b`) and a 2-px boundary around
                                        # rival/candidate — AND explicitly strip any uncertain missing-depth bridge
                                        # pixels inside those contaminating components so ZERO bridge holes enter memory!
                                        cand_2d_roi = np.zeros((rh_m3, rw_m3), dtype=np.uint8)
                                        cand_2d_roi[ys_m3[cand_1d_m3], xs_m3[cand_1d_m3]] = 1
                                        near_hole_roi = cv2.dilate((cand_2d_roi | r_roi_m3.astype(np.uint8)), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
                                        hole_bridge_roi = (m_scope_b[my0:my1, mx0:mx1] | near_hole_roi) & (~dok_roi_m3)
                                        bridge_2d_roi = cand_2d_roi | hole_bridge_roi.astype(np.uint8)
                                        r_dil_roi = cv2.dilate(r_roi_m3.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
                                        _, cc_lbl_roi = cv2.connectedComponents(bridge_2d_roi, connectivity=8)
                                        touch_lbls = set(np.unique(cc_lbl_roi[r_dil_roi & (cc_lbl_roi > 0)]).tolist())
                                        if touch_lbls:
                                            touch_arr = list(touch_lbls)
                                            keep_touch = np.isin(cc_lbl_roi[ys_m3, xs_m3], touch_arr)
                                            newly_stripped = cand_1d_m3 & keep_touch
                                            if bool(newly_stripped.any()):
                                                strip_1d_m3 |= newly_stripped
                                                strip_bridge_2d |= (mem_roi_m3 & (~dok_roi_m3) & np.isin(cc_lbl_roi, touch_arr))
                            if bool(strip_1d_m3.any()) or bool(strip_bridge_2d.any()):
                                mem_b_np = mem_b_np.copy()
                                if bool(strip_1d_m3.any()):
                                    mem_b_np[my0 + ys_m3[strip_1d_m3], mx0 + xs_m3[strip_1d_m3]] = False
                                if bool(strip_bridge_2d.any()):
                                    mem_b_np[my0:my1, mx0:mx1][strip_bridge_2d] = False
                                mem_quarantined = True

            if mem_quarantined:
                mem_own_u8 = mem_b_np.astype(np.uint8)
                mem_own_t = torch.from_numpy(mem_b_np).to(self.device)
            mem_area = float(mem_own_u8.sum()) if mem_quarantined else area

            # P0-F (F2): ALWAYS revalidate the EXACT final post-quarantine / post-strip memory mask BEFORE promotion
            # regeneration or permanent conditioning publication! If post-quarantine validation FAILS, discard the
            # rejected candidate COMPLETELY (`is_confirmed_cond=False`, `is_promo=False`, `pend_next=None`, skip memory
            # admission so it NEVER advances memory or seeds a new confirmation baseline on the next frame!).
            failed_post_quarantine = False
            if is_confirmed_cond:
                if (mem_area < max(64.0, 0.50 * area)) or (mem_area < 16.0):
                    is_confirmed_cond = False
                    is_promo = False
                    pend_next = None
                    failed_post_quarantine = True
                elif (self._pending_promo[m] is not None) and (depth_m is not None):
                    ok_post, conn_post = self._validate_confirmation_mask(
                        mem_own_u8 > 0, self._pending_promo[m], depth_m, H, W,
                        ord_mask=ord_u8[m], prompt_xy=probe_prompt_xy.get(m),
                    )
                    if not ok_post:
                        is_confirmed_cond = False
                        is_promo = False
                        pend_next = None
                        failed_post_quarantine = True
                    else:
                        post_trim = int(((mem_own_u8 > 0) & (~conn_post)).sum())
                        if post_trim > 0:
                            mem_b_np = conn_post
                            mem_own_u8 = conn_post.astype(np.uint8)
                            mem_own_t = torch.from_numpy(conn_post).to(self.device)
                            mem_area = float(mem_own_u8.sum())
                            mem_quarantined = True
                            if (mem_area < max(64.0, 0.50 * area)) or (mem_area < 16.0):
                                is_confirmed_cond = False
                                is_promo = False
                                pend_next = None
                                failed_post_quarantine = True
            elif is_promo and mem_quarantined and (depth_m is not None):
                ok_pro_post, conn_pro_post = self._validate_promotion_mask(mem_own_u8 > 0, ord_u8[m], depth_m, H, W)
                if not ok_pro_post:
                    is_promo = False
                    pend_next = None
                    failed_post_quarantine = True
                else:
                    if int(((mem_own_u8 > 0) & (~conn_pro_post)).sum()) > 0:
                        mem_b_np = conn_pro_post
                        mem_own_u8 = conn_pro_post.astype(np.uint8)
                        mem_own_t = torch.from_numpy(conn_pro_post).to(self.device)
                        mem_area = float(mem_own_u8.sum())

            not_heavily_clipped_ord = (raw_area_ord[m] <= 0.0) or (mem_area >= 0.75 * raw_area_ord[m])
            ord_clipped = (not is_promo) and ((raw_area_ord[m] > 0.0 and mem_area < raw_area_ord[m] - 0.5) or mem_quarantined)
            promo_clipped = is_promo and ((raw_area_probe.get(m, 0.0) > 0.0 and mem_area < raw_area_probe[m] - 0.5) or mem_quarantined)
            need_regen_ptr = ord_clipped or promo_clipped
            min_fg_area = max(180.0, 0.22 * self.init_area[m])
            admit_non_cond = (not failed_post_quarantine) and (mem_area >= 16.0) and (
                is_promo or ((obj_score > 0.0) and not_heavily_clipped_ord and (min_fg_area <= mem_area <= max_fg_area))
            )

            # Evaluate trusted depth-history update eligibility (STRICTLY gated on admitted, non-unconfirmed-promo,
            # substantial valid depth, >=75% depth purity, AND BOTH spatial continuity & depth consistency!).
            cand_new_z: Optional[float] = None
            cand_new_tm: Optional[np.ndarray] = None
            if (
                (not failed_post_quarantine)
                and (is_confirmed_cond or (admit_non_cond and (not is_promo)))
                and (depth_m is not None)
                and (mem_area >= max(min_fg_area, 0.35 * self.init_area[m]))
            ):
                vd_own = depth_m[(mem_own_u8 > 0) & (depth_m > 0.08) & (depth_m < 3.0) & np.isfinite(depth_m)]
                if vd_own.size >= max(64, int(0.25 * mem_area)):
                    z_cand = float(np.median(vd_own))
                    purity = float(np.mean(np.abs(vd_own - z_cand) <= 0.035))
                    if purity >= 0.75:
                        prev_z = self.last_z_med[m] if (hasattr(self, "last_z_med") and m < len(self.last_z_med)) else None
                        prev_tm = self.last_trusted_mask[m] if (hasattr(self, "last_trusted_mask") and m < len(self.last_trusted_mask)) else None
                        spatial_ok = True
                        depth_ok = True
                        if prev_tm is not None and int(prev_tm.sum()) >= 16:
                            inter_tm = int(((mem_own_u8 > 0) & (prev_tm > 0)).sum())
                            union_tm = int(((mem_own_u8 > 0) | (prev_tm > 0)).sum())
                            iou_tm = float(inter_tm) / float(max(1, union_tm))
                            if iou_tm < 0.05:
                                ys_n, xs_n = np.nonzero(mem_own_u8 > 0)
                                ys_p, xs_p = np.nonzero(prev_tm > 0)
                                c_shift = math.hypot(float(xs_n.mean() - xs_p.mean()), float(ys_n.mean() - ys_p.mean()))
                                rad_lim = max(40.0, 1.5 * math.sqrt(max(100.0, self.init_area[m]) / math.pi))
                                spatial_ok = (c_shift <= rad_lim) and is_confirmed_cond
                        if prev_z is not None:
                            depth_ok = (abs(z_cand - float(prev_z)) <= 0.12) or is_confirmed_cond
                        if spatial_ok and depth_ok:
                            # P0-3B / P1-4: NEVER let an unrestricted median in Phase 4 overwrite a rival-protected depth
                            # mode, while keeping spatially isolated objects (`not rel_rivals_p4`) 100% invariant to
                            # unrelated remote rival overlaps!
                            z_prot_m = z_ref_fin.get(m) if (isinstance(z_ref_fin, dict) and bool(rel_rivals_p4)) else None
                            keep_prot_z = False
                            if prev_z is not None and abs(z_cand - float(prev_z)) >= 0.015:
                                if (z_prot_m is not None) and (abs(float(z_prot_m) - float(prev_z)) < 0.012) and (abs(z_cand - float(z_prot_m)) >= 0.015):
                                    keep_prot_z = True
                                else:
                                    dz_p4 = abs(z_cand - float(prev_z))
                                    tol_p4 = min(0.025, max(0.008, 0.45 * dz_p4))
                                    n_prior_p4 = int((np.abs(vd_own - float(prev_z)) <= tol_p4).sum())
                                    if n_prior_p4 >= 12 and rel_rivals_p4:
                                        for r_p4 in rel_rivals_p4.keys():
                                            for zr_p4 in _rival_depth_cands_p4(r_p4):
                                                if abs(z_cand - zr_p4) <= tol_p4 and (abs(z_cand - zr_p4) + min(0.020, 0.45 * dz_p4) <= dz_p4):
                                                    keep_prot_z = True
                                                    break
                                            if keep_prot_z:
                                                break
                            cand_new_z = float(prev_z) if keep_prot_z else z_cand
                            # P0-F (F1) / P0-4A: Determine omitted historical pixels from exact set difference `prev_b & ~new_b`
                            # (NOT `mem_area < prev_area`, so equal-area deformations retain stationary omitted core pixels!).
                            tm_merged = mem_own_u8.copy()
                            if (not is_confirmed_cond) and (prev_tm is not None):
                                prev_b = prev_tm > 0
                                prev_area = int(prev_b.sum())
                                new_b = mem_own_u8 > 0
                                omitted = prev_b & (~new_b)
                                n_out = int((new_b & (~prev_b)).sum())
                                if (
                                    prev_area >= 32
                                    and bool(omitted.any())
                                    and ((d_ok_global_np is not None) or (int(omitted.sum()) >= int(0.10 * float(prev_area))))
                                    and int((prev_b & new_b).sum()) >= 16
                                ):
                                    # P0-6: Use the EXACT SAME unified `_is_rival_truly_moved` physical vacation check here
                                    # when updating `last_trusted_mask[m]` so an uncorroborated or stationary false shift
                                    # NEVER erases object m's own historical footprint on frame t for a rival to steal on t+1!
                                    min_cred_m = max(180, int(0.35 * self.init_area[m])) if m < len(self.init_area) else 180
                                    prev_ltd_m = self.last_trusted_depth[m] if (hasattr(self, "last_trusted_depth") and m < len(self.last_trusted_depth)) else None
                                    m_truly_moved = self._is_rival_truly_moved(
                                        prev_b, new_b, omitted, min_cred_m,
                                        depth_m, d_ok_global_np, prev_z, cand_new_z, prev_ltd_m,
                                    )
                                    if not m_truly_moved:
                                        if entrant_claim_np is not None:
                                            omitted = omitted & (~entrant_claim_np)
                                        if d_ok_global_np is not None and bool(omitted.any()):
                                            ys_om4, xs_om4 = np.nonzero(omitted)
                                            d_om4 = depth_m[ys_om4, xs_om4]
                                            dok_om4 = d_ok_global_np[ys_om4, xs_om4]
                                            prev_ltd_om = self.last_trusted_depth[m] if (hasattr(self, "last_trusted_depth") and m < len(self.last_trusted_depth)) else None
                                            dc_1d = (~dok_om4) | ((d_om4 >= cand_new_z - 0.035) & (d_om4 <= cand_new_z + 0.045))
                                            if prev_ltd_om is not None and prev_ltd_om.shape == depth_m.shape:
                                                ltd_om4 = prev_ltd_om[ys_om4, xs_om4]
                                                dc_1d = dc_1d | ((ltd_om4 > 0.08) & dok_om4 & (np.abs(d_om4 - ltd_om4) <= 0.015))
                                            omitted = np.zeros((H, W), dtype=bool)
                                            if bool(dc_1d.any()):
                                                omitted[ys_om4[dc_1d], xs_om4[dc_1d]] = True
                                        if bool(omitted.any()):
                                            tm_merged = (new_b | omitted).astype(np.uint8)
                            cand_new_tm = tm_merged

            staged_updates[m] = {
                "rejected": False,
                "pending_promo": pend_next,
                "mem_entry": None,
                "is_confirmed_cond": is_confirmed_cond,
                "is_promo": is_promo,
                "new_z_med": cand_new_z,
                "new_trusted_mask": cand_new_tm,
                "area": mem_area,
                "fi": fi,
                "tc": tc_m,
                "mask_reason": "PRESENT",
            }

            if (is_confirmed_cond or admit_non_cond) and (mem_area >= 16.0):
                hr_raw = out_sel.get("pred_masks_high_res")
                if hr_raw is None:
                    hr_raw = F.interpolate(
                        out_sel["pred_masks"].float(), size=(self.img_size, self.img_size),
                        mode="bilinear", align_corners=False,
                    )
                hr_masked = self._mask_out_non_owned_logits(hr_raw.float(), mem_own_t)
                lr_masked = self._mask_out_non_owned_logits(out_sel["pred_masks"].float(), mem_own_t)
                if (not is_promo) and (not is_confirmed_cond) and (not need_regen_ptr) and (not getattr(self.model, "non_overlap_masks_for_mem_enc", False)):
                    batch_ord_mem.append((m, fi, hr_masked, lr_masked, out_sel))
                else:
                    single_mem.append((m, fi, is_promo, is_confirmed_cond, need_regen_ptr, mem_area, mem_own_u8, mem_own_t, hr_masked, lr_masked, out_sel))

        # Phase 4A (Prepare): Execute ALL memory encodings into `staged_updates` with ZERO self.* mutation yet!
        if len(batch_ord_mem) >= 2:
            B_m = len(batch_ord_mem)
            vf_b = [v.expand(-1, B_m, -1).contiguous() for v in vision_feats]
            hr_b = torch.cat([x[2] for x in batch_ord_mem], dim=0)
            sc_b = torch.cat([x[4]["object_score_logits"] for x in batch_ord_mem], dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mm_feats_b, mm_pos_b = self.model._encode_new_memory(
                    current_vision_feats=vf_b,
                    feat_sizes=feat_sizes,
                    pred_masks_high_res=hr_b,
                    object_score_logits=sc_b,
                    is_mask_from_pts=False,
                )
            for bi, (m, fi, _, lr_masked, out_sel) in enumerate(batch_ord_mem):
                pos_i = [p[bi : bi + 1] for p in mm_pos_b] if isinstance(mm_pos_b, list) else mm_pos_b[bi : bi + 1]
                cand_entry = {
                    "maskmem_features": mm_feats_b[bi : bi + 1],
                    "maskmem_pos_enc": pos_i,
                    "pred_masks": lr_masked.to(dtype=out_sel["pred_masks"].dtype),
                    "obj_ptr": out_sel["obj_ptr"],
                    "object_score_logits": out_sel["object_score_logits"],
                }
                # P1-5: Identical final memory validity check across batched, single, regenerated, and entrant paths!
                if self._is_valid_mem_entry(cand_entry):
                    staged_updates[m]["mem_entry"] = cand_entry
                else:
                    staged_updates[m]["mem_entry"] = None
        elif len(batch_ord_mem) == 1:
            m, fi, hr_masked, lr_masked, out_sel = batch_ord_mem[0]
            single_mem.append((m, fi, False, False, False, staged_updates[m]["area"], final_u8_map[m], final_owned_t[m], hr_masked, lr_masked, out_sel))

        for m, fi, is_promo, is_confirmed_cond, need_regen_ptr, area, own_u8, own_t, hr_masked, lr_masked, out_sel in single_mem:
            if need_regen_ptr:
                mem_entry = self._regen_owned_memory_and_ptr(
                    vision_feats, vision_pos_embeds, feat_sizes, own_u8, own_t, H, W, is_mask_from_pts=is_promo
                )
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mm_feats, mm_pos = self.model._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=hr_masked,
                        object_score_logits=out_sel["object_score_logits"],
                        is_mask_from_pts=is_promo,
                    )
                mem_entry = {
                    "maskmem_features": mm_feats,
                    "maskmem_pos_enc": mm_pos,
                    "pred_masks": lr_masked.to(dtype=out_sel["pred_masks"].dtype),
                    "obj_ptr": out_sel["obj_ptr"],
                    "object_score_logits": out_sel["object_score_logits"],
                }
            # Final encoded memory sanity check: NEVER admit zero-positive-mask or non-finite features!
            if self._is_valid_mem_entry(mem_entry):
                staged_updates[m]["mem_entry"] = mem_entry
                if is_promo and (not is_confirmed_cond):
                    vd_p = depth_m[(own_u8 > 0) & (depth_m > 0.08) & (depth_m < 3.0)] if depth_m is not None else np.empty(0)
                    z_p = float(np.median(vd_p)) if vd_p.size > 0 else 0.7
                    staged_updates[m]["pending_promo"] = {
                        "mask": own_u8.copy(), "ord_mask": ord_u8[m].copy(),
                        "area": area, "z_med": z_p, "call": staged_updates[m]["tc"],
                    }
            else:
                staged_updates[m]["mem_entry"] = None
                staged_updates[m]["is_confirmed_cond"] = False

        # Synchronize worker stream BEFORE atomic state publication so CUDA failures never leave partial memory!
        if sync_stream is not None:
            sync_stream.synchronize()

        # Phase 4B (Pure Staging + Zero-Allocation Atomic Reference Swap — NEVER mutates self.* during staging!):
        next_cond = list(self.cond_outputs)
        next_non_cond = list(self.non_cond_outputs)
        next_tc = list(self.track_calls)
        next_obs = list(self.obs_step)
        next_mem = list(self.mem_step)
        next_rej = list(self.last_rejected)
        next_abs = list(self.absent_streak)
        # P0-4B: Omitted objects break affirmative consecutive absence continuity — preserve uncertainty!
        for _k_om in range(self.K_obj):
            if self.obj_inited[_k_om] and (_k_om not in target_set_ord):
                next_abs[_k_om] = 0
        next_ia = list(self.init_area)
        next_pc = list(self.promoted_count)
        next_pp = list(self._pending_promo)
        next_zm = list(self.last_z_med)
        next_ltm = list(self.last_trusted_mask)
        next_ltd = list(self.last_trusted_depth)
        next_rsn = list(self.last_mask_reasons)

        for m in target_ids:
            u = staged_updates[m]
            c_next = dict(self.cond_outputs[m])
            nc_next = dict(self.non_cond_outputs[m])
            if u["mem_entry"] is not None:
                fi = int(u["fi"])
                if u["is_confirmed_cond"]:
                    nc_next = {}
                    c_next[fi] = u["mem_entry"]
                else:
                    nc_next[fi] = u["mem_entry"]
                    nc_next = self._prune_non_cond_dict(m, nc_next)
            next_cond[m] = c_next
            next_non_cond[m] = nc_next
            next_tc[m] = next_track_calls[m]
            next_obs[m] = self.obs_step[m] + 1
            next_rej[m] = bool(u["rejected"])
            # P0-4B: Increment absent_streak ONLY on affirmative finite non-oversized absence; invalid/oversized preserves uncertainty!
            m_obs_failed = (not ord_finite.get(m, True)) or (raw_area_ord.get(m, 0.0) > max_fg_area)
            if (not u["rejected"]) or (ord_valid.get(m, False) and raw_area_ord.get(m, 0.0) > 0.0) or probe_active.get(m, False):
                next_abs[m] = 0
            elif m_obs_failed:
                next_abs[m] = 0
            else:
                next_abs[m] = int(self.absent_streak[m]) + 1
            next_rsn[m] = str(u.get("mask_reason", "ABSENT" if u["rejected"] else "PRESENT"))
            if u["mem_entry"] is not None:
                if u["is_confirmed_cond"]:
                    next_ia[m] = max(self.init_area[m], float(u["area"]))
                    next_pc[m] = self.promoted_count[m] + 1
                    next_pp[m] = None
                    next_mem[m] = self.mem_step[m] + 1
                else:
                    next_mem[m] = self.mem_step[m] + 1
                    next_pp[m] = u["pending_promo"]
                if u["new_z_med"] is not None:
                    next_zm[m] = float(u["new_z_med"])
                if u["new_trusted_mask"] is not None:
                    next_ltm[m] = u["new_trusted_mask"]
                    if (depth_m is not None) and (d_ok_global_np is not None):
                        prev_ltd_m = self.last_trusted_depth[m] if (hasattr(self, "last_trusted_depth") and m < len(self.last_trusted_depth)) else None
                        ntm_b = u["new_trusted_mask"] > 0
                        _ry_nt = np.flatnonzero(ntm_b.any(axis=1))
                        ltd_upd_m = np.zeros((H, W), dtype=np.float32)
                        if _ry_nt.size > 0:
                            ny0, ny1 = int(_ry_nt[0]), int(_ry_nt[-1]) + 1
                            _cx_nt = np.flatnonzero(ntm_b[ny0:ny1].any(axis=0))
                            nx0, nx1 = int(_cx_nt[0]), int(_cx_nt[-1]) + 1
                            nb_sl = ntm_b[ny0:ny1, nx0:nx1]
                            dok_sl = d_ok_global_np[ny0:ny1, nx0:nx1]
                            d_sl = depth_m[ny0:ny1, nx0:nx1]
                            if prev_ltd_m is not None and prev_ltd_m.shape == depth_m.shape:
                                ltd_upd_m[ny0:ny1, nx0:nx1] = np.where(
                                    nb_sl & dok_sl, d_sl, np.where(nb_sl, prev_ltd_m[ny0:ny1, nx0:nx1], np.float32(0.0))
                                )
                            else:
                                ltd_upd_m[ny0:ny1, nx0:nx1] = np.where(nb_sl & dok_sl, d_sl, np.float32(0.0))
                        ltd_upd_m.setflags(write=False)
                        next_ltd[m] = ltd_upd_m
            else:
                next_pp[m] = u["pending_promo"]

        # Maintain strict pairwise-disjoint invariant across ALL objects' last_trusted_mask SIMULTANEOUSLY &
        # ORDER-INDEPENDENTLY over immutable previous & candidate snapshots (P0-8A/B, P0-E, P0-F F1)!
        # Swapping object processing order [0, 1] <-> [1, 0] produces BIT-FOR-BIT IDENTICAL trusted masks!
        prev_ltm_snap = list(self.last_trusted_mask)
        cand_ltm = [next_ltm[k].copy() if next_ltm[k] is not None else None for k in range(self.K_obj)]
        out_ltm = [cand_ltm[k].copy() if cand_ltm[k] is not None else None for k in range(self.K_obj)]
        target_set = set(target_ids)
        for a in range(self.K_obj):
            if cand_ltm[a] is None:
                continue
            ca_b = cand_ltm[a] > 0
            a_active = bool(self.obj_inited[a]) and (
                (a not in target_set)
                or (ord_valid.get(a, False) and raw_area_ord.get(a, 0.0) > 0.0)
                or probe_active.get(a, False)
                or (not ord_finite.get(a, True))
                or (raw_area_ord.get(a, 0.0) > max_fg_area)
                or (int(self.absent_streak[a]) < 1)
            )
            a_conf = (a in target_set) and bool(staged_updates[a].get("is_confirmed_cond", False)) and (staged_updates[a].get("mem_entry") is not None)
            za_ref = next_zm[a] if next_zm[a] is not None else (self.last_z_med[a] if a < len(self.last_z_med) else None)
            prev_a_b = (prev_ltm_snap[a] > 0) if (a < len(prev_ltm_snap) and prev_ltm_snap[a] is not None) else None
            for b in range(a + 1, self.K_obj):
                if cand_ltm[b] is None:
                    continue
                cb_b = cand_ltm[b] > 0
                ov_ab = ca_b & cb_b
                if not bool(ov_ab.any()):
                    continue
                b_active = bool(self.obj_inited[b]) and (
                    (b not in target_set)
                    or (ord_valid.get(b, False) and raw_area_ord.get(b, 0.0) > 0.0)
                    or probe_active.get(b, False)
                    or (not ord_finite.get(b, True))
                    or (raw_area_ord.get(b, 0.0) > max_fg_area)
                    or (int(self.absent_streak[b]) < 1)
                )
                b_conf = (b in target_set) and bool(staged_updates[b].get("is_confirmed_cond", False)) and (staged_updates[b].get("mem_entry") is not None)
                zb_ref = next_zm[b] if next_zm[b] is not None else (self.last_z_med[b] if b < len(self.last_z_med) else None)
                prev_b_b = (prev_ltm_snap[b] > 0) if (b < len(prev_ltm_snap) and prev_ltm_snap[b] is not None) else None

                a_wins_d = np.zeros((H, W), dtype=bool)
                b_wins_d = np.zeros((H, W), dtype=bool)
                if (
                    depth_m is not None
                    and d_ok_global_np is not None
                    and (za_ref is not None)
                    and (zb_ref is not None)
                    and abs(float(za_ref) - float(zb_ref)) >= 1e-3
                ):
                    ys_ab, xs_ab = np.nonzero(ov_ab)
                    d_ab = depth_m[ys_ab, xs_ab]
                    dok_ab = d_ok_global_np[ys_ab, xs_ab]
                    dz_ab = abs(float(za_ref) - float(zb_ref))
                    tol_ab = min(0.045, max(0.025, 0.35 * dz_ab))
                    mar_ab = min(0.035, max(0.018, 0.40 * dz_ab))
                    ea_d = np.abs(d_ab - float(za_ref))
                    eb_d = np.abs(d_ab - float(zb_ref))
                    aw_1d = dok_ab & (ea_d <= tol_ab) & ((ea_d + mar_ab) < eb_d)
                    bw_1d = dok_ab & (eb_d <= tol_ab) & ((eb_d + mar_ab) < ea_d)
                    # P0-6: Unchanged local historical surface pixels (`last_trusted_depth`) NEVER lose to a scalar-median shift!
                    ltd_a_p = self.last_trusted_depth[a] if (hasattr(self, "last_trusted_depth") and a < len(self.last_trusted_depth)) else None
                    ltd_b_p = self.last_trusted_depth[b] if (hasattr(self, "last_trusted_depth") and b < len(self.last_trusted_depth)) else None
                    if (prev_b_b is not None) and (ltd_b_p is not None) and (ltd_b_p.shape == depth_m.shape):
                        ltd_bp = ltd_b_p[ys_ab, xs_ab]
                        unch_bp = prev_b_b[ys_ab, xs_ab] & (ltd_bp > 0.08) & dok_ab & (np.abs(d_ab - ltd_bp) <= 0.015)
                        aw_1d = aw_1d & (~unch_bp)
                    if (prev_a_b is not None) and (ltd_a_p is not None) and (ltd_a_p.shape == depth_m.shape):
                        ltd_ap = ltd_a_p[ys_ab, xs_ab]
                        unch_ap = prev_a_b[ys_ab, xs_ab] & (ltd_ap > 0.08) & dok_ab & (np.abs(d_ab - ltd_ap) <= 0.015)
                        bw_1d = bw_1d & (~unch_ap)
                    if bool(aw_1d.any()):
                        a_wins_d[ys_ab[aw_1d], xs_ab[aw_1d]] = True
                    if bool(bw_1d.any()):
                        b_wins_d[ys_ab[bw_1d], xs_ab[bw_1d]] = True

                rem = ov_ab & (~a_wins_d) & (~b_wins_d)
                pa_only = (prev_a_b if prev_a_b is not None else np.zeros((H, W), dtype=bool)) & (~(prev_b_b if prev_b_b is not None else np.zeros((H, W), dtype=bool)))
                pb_only = (prev_b_b if prev_b_b is not None else np.zeros((H, W), dtype=bool)) & (~(prev_a_b if prev_a_b is not None else np.zeros((H, W), dtype=bool)))
                a_keeps_hist = rem & pa_only & a_active
                b_keeps_hist = rem & pb_only & b_active
                rem2 = rem & (~a_keeps_hist) & (~b_keeps_hist)
                a_wins_act = rem2 if (a_active and (not b_active)) else np.zeros((H, W), dtype=bool)
                b_wins_act = rem2 if (b_active and (not a_active)) else np.zeros((H, W), dtype=bool)
                rem3 = rem2 & (~a_wins_act) & (~b_wins_act)
                a_wins_conf = rem3 if (a_conf and (not b_conf)) else np.zeros((H, W), dtype=bool)
                b_wins_conf = rem3 if (b_conf and (not a_conf)) else np.zeros((H, W), dtype=bool)
                rem_tie = rem3 & (~a_wins_conf) & (~b_wins_conf)

                strip_from_a = b_wins_d | b_keeps_hist | b_wins_act | b_wins_conf | rem_tie
                strip_from_b = a_wins_d | a_keeps_hist | a_wins_act | a_wins_conf | rem_tie
                if bool(strip_from_a.any()):
                    out_ltm[a] = np.where(strip_from_a, np.uint8(0), out_ltm[a])
                    if next_ltd[a] is not None and next_ltd[a].shape == strip_from_a.shape:
                        ltd_a_c = next_ltd[a].copy()
                        ltd_a_c[strip_from_a] = np.float32(0.0)
                        ltd_a_c.setflags(write=False)
                        next_ltd[a] = ltd_a_c
                if bool(strip_from_b.any()):
                    out_ltm[b] = np.where(strip_from_b, np.uint8(0), out_ltm[b])
                    if next_ltd[b] is not None and next_ltd[b].shape == strip_from_b.shape:
                        ltd_b_c = next_ltd[b].copy()
                        ltd_b_c[strip_from_b] = np.float32(0.0)
                        ltd_b_c.setflags(write=False)
                        next_ltd[b] = ltd_b_c
        next_ltm = out_ltm
        for k_ld in range(self.K_obj):
            if next_ltd[k_ld] is not None and next_ltm[k_ld] is None:
                next_ltd[k_ld] = None

        # P0-H2: Reconcile ALL tracked objects' historical trusted & pending masks against newly committed same-frame
        # entrants (`entrant_claim_np`) inside the SAME atomic state swap — independent of ordinary memory admission!
        if entrant_claim_np is not None:
            for m in target_ids:
                if next_ltm[m] is not None and next_ltm[m].shape == entrant_claim_np.shape:
                    trimmed_e = np.where(entrant_claim_np, np.uint8(0), next_ltm[m])
                    next_ltm[m] = trimmed_e if int(trimmed_e.sum()) >= 16 else None
                    if next_ltd[m] is not None and next_ltd[m].shape == entrant_claim_np.shape:
                        if next_ltm[m] is not None:
                            ltd_ent_m = np.where(next_ltm[m] > 0, next_ltd[m], np.float32(0.0))
                            ltd_ent_m.setflags(write=False)
                            next_ltd[m] = ltd_ent_m
                        else:
                            next_ltd[m] = None
                if next_pp[m] is not None and isinstance(next_pp[m], dict) and next_pp[m].get("mask") is not None:
                    pm_e = next_pp[m]["mask"]
                    if pm_e.shape == entrant_claim_np.shape and bool(((pm_e > 0) & entrant_claim_np).any()):
                        next_pp[m] = None

        # P1-5: Centrally enforce read-only immutability on EVERY published `last_trusted_depth` array (0-copy snapshot safe)!
        for k_ro in range(self.K_obj):
            if next_ltd[k_ro] is not None and next_ltd[k_ro].flags.writeable:
                next_ltd[k_ro].setflags(write=False)

        # Phase 4C (Single Atomic Reference Swap — ZERO tearing across any SAM field!):
        next_state = {
            "cond_outputs": next_cond,
            "non_cond_outputs": next_non_cond,
            "obj_inited": list(self.obj_inited),
            "mem_step": next_mem,
            "obs_step": next_obs,
            "init_area": next_ia,
            "promoted_count": next_pc,
            "track_calls": next_tc,
            "last_rejected": next_rej,
            "absent_streak": next_abs,
            "_pending_promo": next_pp,
            "last_z_med": next_zm,
            "last_trusted_mask": next_ltm,
            "last_trusted_depth": next_ltd,
            "last_mask_reasons": next_rsn,
        }
        self._state = next_state
        return out_masks


class AsyncSAM2Worker:
    """Non-blocking background SAM2 inference worker on a dedicated CUDA stream.

    Moves synchronous 16-26 ms SAM2 propagation OFF the 30 Hz pose delivery path:
      - `submit(frame_id, rgb_u8, obj_ids, depth_m)` copies inputs and wakes the worker in <0.25 ms.
      - Worker executes `sam.track_objects(...)` on its own CUDA stream and synchronizes that stream
        BEFORE publishing immutable CPU uint8 masks + exact source RGB-D + timing into `_latest_result`.
      - `poll_latest(cur_frame_id, max_age=2)` harvests completed results non-blockingly, enforcing strict
        causality (`src_frame_id < cur_frame_id`) and bounded age (`1 <= age <= max_age`).
      - `flush()` drains any in-flight job and discards pre-entry results before synchronous `reset` or entry init.
    """

    def __init__(self, sam: OnlineMultiObjSAM2Tracker):
        self.sam = sam
        self.device = sam.device
        self._sam_stream = torch.cuda.Stream(device=self.device) if str(self.device).startswith("cuda") else None
        self._lock = threading.Lock()
        self._sam_exec_lock = threading.Lock()
        self._job_ev = threading.Event()
        self._idle_ev = threading.Event()
        self._idle_ev.set()
        self._stop = False
        self._pending_job: Optional[dict] = None
        self._latest_result: Optional[dict] = None
        self._busy = False
        self._generation = 0
        self._worker_error: Optional[BaseException] = None
        self.submitted = 0
        self.completed = 0
        self.skipped_busy = 0
        self.stale_drops = 0
        self.worker_ms_hist: List[float] = []
        self._thread = threading.Thread(target=self._loop, name="AsyncSAM2Worker", daemon=True)
        self._thread.start()

    def reset_stats(self) -> None:
        with self._lock:
            self.submitted = 0
            self.completed = 0
            self.skipped_busy = 0
            self.stale_drops = 0
            self.worker_ms_hist.clear()

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy or (self._pending_job is not None)

    def flush(self, timeout: float = 30.0, raise_on_timeout: bool = True, raise_on_error: bool = True) -> bool:
        """Drain any in-flight SAM2 job (and its CUDA stream, even on exception!) and discard stale results.

        Explicitly confirms worker quiescence (outside `sam.track_objects`) before returning!
        Raises TimeoutError if the worker fails to quiesce within `timeout`, and propagates any deferred
        worker exception so callers never silently reuse failed state.
        """
        with self._lock:
            self._generation += 1
            self._pending_job = None
            self._latest_result = None
        quiesced = self._idle_ev.wait(timeout=timeout)
        if quiesced:
            # Confirm worker has completely exited _sam_exec_lock (after _sam_stream.synchronize()) before allowing caller to touch self.sam
            got_exec = self._sam_exec_lock.acquire(timeout=min(1.0, max(0.01, float(timeout))))
            if got_exec:
                self._sam_exec_lock.release()
            else:
                quiesced = False
        err: Optional[BaseException] = None
        with self._lock:
            if quiesced and (not self._busy) and (self._pending_job is None):
                self._latest_result = None
                err = self._worker_error
                if raise_on_error and err is not None:
                    self._worker_error = None
            else:
                quiesced = False
        if (not quiesced) and raise_on_timeout:
            raise TimeoutError(f"AsyncSAM2Worker.flush() timed out after {timeout}s while worker remained busy")
        if raise_on_error and err is not None:
            raise RuntimeError(f"AsyncSAM2Worker failed during execution: {err}") from err
        return bool(quiesced)

    def warmup_sync(
        self,
        frame_id: int,
        rgb_u8: np.ndarray,
        obj_ids: List[int],
        depth_m: Optional[np.ndarray] = None,
        timeout: float = 30.0,
    ) -> bool:
        """Submit a real warmup job with producer CUDA event ordering and wait for actual completion."""
        with self._lock:
            before = int(self.completed)
        if not self.submit(frame_id, rgb_u8, obj_ids, depth_m):
            return False
        quiesced = self._idle_ev.wait(timeout=timeout)
        if not quiesced:
            raise TimeoutError(f"AsyncSAM2Worker.warmup_sync() timed out after {timeout}s")
        err: Optional[BaseException] = None
        with self._lock:
            self._latest_result = None
            ran = int(self.completed) > before
            err = self._worker_error
            if err is not None:
                self._worker_error = None
        if err is not None:
            raise RuntimeError(f"AsyncSAM2Worker warmup failed: {err}") from err
        return ran

    def submit(
        self,
        frame_id: int,
        rgb_u8: np.ndarray,
        obj_ids: List[int],
        depth_m: Optional[np.ndarray] = None,
    ) -> bool:
        if not obj_ids:
            return False
        ev_prod = None
        if self._sam_stream is not None and torch.cuda.is_available():
            ev_prod = torch.cuda.Event()
            ev_prod.record(torch.cuda.current_stream())
        with self._lock:
            if self._worker_error is not None:
                err = self._worker_error
                self._worker_error = None
                raise RuntimeError(f"AsyncSAM2Worker encountered a prior error: {err}") from err
            if self._stop or self._busy or (self._pending_job is not None):
                self.skipped_busy += 1
                return False
            gen = self._generation
            self._pending_job = {
                "frame_id": int(frame_id),
                "rgb": rgb_u8.copy(),
                "obj_ids": list(obj_ids),
                "depth": depth_m.copy() if depth_m is not None else None,
                "gen": gen,
                "ev_prod": ev_prod,
            }
            self._idle_ev.clear()
            self.submitted += 1
            self._job_ev.set()
            return True

    def poll_latest(self, cur_frame_id: int, max_age: int = 2) -> Optional[dict]:
        """Non-blocking harvest of the latest completed SAM2 packet with strict causality & bounded age."""
        with self._lock:
            if self._worker_error is not None:
                err = self._worker_error
                self._worker_error = None
                raise RuntimeError(f"AsyncSAM2Worker failed: {err}") from err
            res = self._latest_result
            self._latest_result = None
        if res is None:
            return None
        age = int(cur_frame_id) - int(res["frame_id"])
        if age < 1 or age > int(max_age):
            with self._lock:
                self.stale_drops += 1
            return None
        res["age"] = age
        return res

    def _loop(self) -> None:
        while True:
            self._job_ev.wait(timeout=0.05)
            with self._lock:
                if self._stop:
                    self._idle_ev.set()
                    return
                job = self._pending_job
                self._pending_job = None
                if job is None:
                    self._job_ev.clear()
                    self._idle_ev.set()
                    continue
                self._busy = True
                self._idle_ev.clear()
            try:
                t0 = time.perf_counter()
                with self._sam_exec_lock:
                    if self._sam_stream is not None:
                        try:
                            ev_prod = job.get("ev_prod")
                            if ev_prod is not None:
                                self._sam_stream.wait_event(ev_prod)
                            with torch.cuda.stream(self._sam_stream):
                                masks = self.sam.track_objects(
                                    job["rgb"], obj_ids=job["obj_ids"], frame_id=job["frame_id"],
                                    depth_m=job["depth"], sync_stream=self._sam_stream,
                                )
                        finally:
                            # P0-6: ALWAYS drain _sam_stream (even on exception!) BEFORE releasing _sam_exec_lock / signaling idle!
                            self._sam_stream.synchronize()
                    else:
                        masks = self.sam.track_objects(
                            job["rgb"], obj_ids=job["obj_ids"], frame_id=job["frame_id"], depth_m=job["depth"]
                        )
                    reasons_dict = {
                        int(m): str(self.sam.last_mask_reasons[int(m)])
                        for m in job["obj_ids"]
                        if hasattr(self.sam, "last_mask_reasons") and 0 <= int(m) < len(self.sam.last_mask_reasons)
                    }
                ms = (time.perf_counter() - t0) * 1000.0
                if isinstance(masks, dict):
                    masks_dict = {int(k): v.copy() for k, v in masks.items() if v is not None}
                else:
                    masks_dict = {
                        int(m): masks[m].copy()
                        for m in job["obj_ids"]
                        if 0 <= int(m) < len(masks) and masks[int(m)] is not None
                    }
                # Freeze published packet arrays read-only so callers cannot mutate published snapshots!
                rgb_ro = job["rgb"]
                rgb_ro.setflags(write=False)
                dep_ro = job["depth"]
                if dep_ro is not None:
                    dep_ro.setflags(write=False)
                for arr_m in masks_dict.values():
                    arr_m.setflags(write=False)
                out_pkg = {
                    "frame_id": job["frame_id"],
                    "rgb": rgb_ro,
                    "depth": dep_ro,
                    "masks": masks_dict,
                    "mask_reasons": reasons_dict,
                    "sam_ms": ms,
                }
                with self._lock:
                    if job["gen"] == self._generation:
                        self._latest_result = out_pkg
                        self.completed += 1
                        self.worker_ms_hist.append(ms)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                with self._lock:
                    self._worker_error = exc
            finally:
                with self._lock:
                    self._busy = False
                    if self._pending_job is None:
                        self._job_ev.clear()
                        self._idle_ev.set()

    def close(self, timeout: float = 30.0) -> None:
        with self._lock:
            self._stop = True
            self._pending_job = None
            self._latest_result = None
            self._job_ev.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"AsyncSAM2Worker did not exit within {timeout}s teardown timeout")


class OnlineSAM2TinyTracker(OnlineMultiObjSAM2Tracker):
    """Backward-compatible single-object wrapper."""

    def __init__(self, device: str = "cuda"):
        super().__init__(K_obj=1, device=device)

    def init_from_mask(self, rgb_u8: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        return self.init_object_from_mask(0, rgb_u8, mask_u8, frame_id=0)

    def init_from_bbox(self, rgb_u8: np.ndarray, bbox_xyxy: Tuple[float, float, float, float]) -> np.ndarray:
        return self.init_object_from_bbox(0, rgb_u8, bbox_xyxy, frame_id=0)

    def track_frame(self, rgb_u8: np.ndarray) -> np.ndarray:
        return self.track_objects(rgb_u8, obj_ids=[0], frame_id=-1)[0]
