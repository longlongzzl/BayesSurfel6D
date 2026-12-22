"""BayesSurfel-v15.4: 360-deg View-Sphere Keyframe Bank + Zero-Cost 1024-D DINOv2 Visual Retrieval
+ GPU OnlineSE3PoseGraph (Cauchy-IRLS 0.15 ms) + Fast GPU XFeat & Sparse RoMa-336 Anchoring/Reloc.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bayessurfel.roma_pgo import FastRoMaMatcher, OnlineSE3PoseGraph
from bayessurfel_v15.depth_bounds import DEFAULT_DEPTH_BOUNDS, DepthBounds
from bayessurfel.xfeat_anchor import GPUXFeatAnchor, inplane_twist_rad


def rot_geodesic_deg(R1: torch.Tensor, R2: torch.Tensor) -> float:
    tr = float(torch.trace(R1.T @ R2).item())
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))))


def extract_dino_vec(pyr: Dict[int, torch.Tensor], meta: dict) -> torch.Tensor:
    """Zero-cost 1024-D DINOv2-ViT-L foreground descriptor directly from cached RoMa coarse pyramid (~0.02 ms!)."""
    feat = pyr[max(pyr.keys())][0].float()
    mc = meta.get("m_crop")
    if mc is not None:
        m_c = F.interpolate(mc.float()[None, None], size=feat.shape[1:], mode="nearest")[0, 0] > 0.5
        v = feat[:, m_c].mean(dim=1) if int(m_c.sum().item()) >= 4 else feat.mean(dim=(1, 2))
    else:
        v = feat.mean(dim=(1, 2))
    return v / (torch.linalg.norm(v) + 1e-6)


@dataclass
class KeyframeV15:
    kf_id: int
    frame_idx: int
    R_kf: torch.Tensor          # (3, 3) float32 on device (canonical -> camera at KF)
    t_kf: torch.Tensor          # (3,)   float32 on device
    p3_cam: torch.Tensor        # (M, 3) 3D XFeat landmarks in KF camera frame (for instant re-lifting on PGO update!)
    p3_obj: torch.Tensor        # (M, 3) canonical 3D XFeat landmarks on device
    des: torch.Tensor           # (M, 64) XFeat descriptors on device
    # Cached RoMa-336 pyramid + 1024-D DINOv2 vector + depth/mask on device for 0.15 ms PGO!
    roma_pyr: Optional[Dict[int, torch.Tensor]] = None
    roma_meta: Optional[dict] = None
    dino_vec: Optional[torch.Tensor] = None
    d_full: Optional[torch.Tensor] = None
    m_full: Optional[torch.Tensor] = None
    bbox: Tuple[int, int, int, int] = (0, 0, 1, 1)
    roll_rad: float = 0.0
    depth_bounds: DepthBounds = DEFAULT_DEPTH_BOUNDS


class ObjectKeyframeBankV15:
    """Per-object 360-deg view-sphere keyframe bank backed by GPU OnlineSE3PoseGraph + DINOv2 visual retrieval."""

    def __init__(
        self,
        obj_id: int,
        K_params: Tuple[float, float, float, float],
        K_f64: np.ndarray,
        max_kfs: int = 16,
        min_angle_deg: float = 22.0,
        device: str = "cuda",
    ) -> None:
        self.obj_id = obj_id
        self.K_params = K_params
        self.K_f64 = K_f64
        self.max_kfs = max_kfs
        self.min_angle_deg = min_angle_deg
        self.device = device
        self.kfs: List[KeyframeV15] = []
        self.pgo = OnlineSE3PoseGraph(device=device)
        self.lock = threading.Lock()
        self.pgo_updates: int = 0
        self._pgo_seq: int = 0

    def min_geodesic_to_bank(self, R: torch.Tensor) -> float:
        with self.lock:
            if not self.kfs:
                return 180.0
            if len(self.kfs) == 1:
                return rot_geodesic_deg(R, self.kfs[0].R_kf)
            Rs = torch.stack([kf.R_kf for kf in self.kfs], dim=0)
        # Single batched GPU einsum: tr(R^T @ R_k) = sum_{i,j} R_{ij} * R_{k,ij}
        trs = torch.einsum("ij,kij->k", R, Rs)
        max_tr = float(trs.max().item())
        return float(math.degrees(math.acos(max(-1.0, min(1.0, (max_tr - 1.0) * 0.5)))))

    def should_mint(self, R: torch.Tensor) -> bool:
        if len(self.kfs) >= self.max_kfs:
            return False
        if not self.kfs:
            return True
        return self.min_geodesic_to_bank(R) >= self.min_angle_deg

    @torch.no_grad()
    def init_kf0(
        self,
        frame_idx: int,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        bbox: Tuple[int, int, int, int],
        R: torch.Tensor,
        t: torch.Tensor,
        c_obj: torch.Tensor,
        max_rad2: float,
        xfeat: GPUXFeatAnchor,
        roma: Optional[FastRoMaMatcher] = None,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> Optional[KeyframeV15]:
        x0, y0, x1, y1 = bbox
        if (x1 - x0) < 12 or (y1 - y0) < 12:
            return None
        kps, des = xfeat.extract_roi(rgb_t, bbox, mask_t=mask_t, top_k=280, sz=256)
        if kps.shape[0] >= 4:
            db = depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS
            p3, des_l = xfeat.lift_to_canonical(kps, des, d_t, R, t, self.K_params, c_obj, max_rad2 * 1.35, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
            p3_cam = (p3 @ R.T + t[None, :]) if p3.shape[0] > 0 else p3
        else:
            p3 = torch.empty((0, 3), device=self.device, dtype=torch.float32)
            p3_cam = p3
            des_l = torch.empty((0, 64), device=self.device, dtype=torch.float16)

        rp, rm_meta, dvec = None, None, None
        if roma is not None:
            rp, rm_meta = roma.encode_roi(rgb_t, mask_t, bbox, roll_rad=0.0, mask_bg=(mask_t is not None))
            dvec = extract_dino_vec(rp, rm_meta)

        with self.lock:
            self.kfs.clear()
            self.pgo = OnlineSE3PoseGraph(device=self.device)
            self.pgo.add_node(R.clone(), t.clone())
            kf0 = KeyframeV15(
                kf_id=0, frame_idx=frame_idx, R_kf=R.clone(), t_kf=t.clone(),
                p3_cam=p3_cam.clone(), p3_obj=p3.clone(), des=des_l.clone(),
                roma_pyr=rp, roma_meta=rm_meta, dino_vec=dvec,
                d_full=d_t.clone(), m_full=(mask_t.clone() if mask_t is not None else None),
                bbox=bbox, roll_rad=0.0,
                depth_bounds=(depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS),
            )
            self.kfs.append(kf0)
            return kf0

    @torch.no_grad()
    def query_xfeat_anchor(
        self,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        bbox: Tuple[int, int, int, int],
        R_cur: torch.Tensor,
        xfeat: GPUXFeatAnchor,
        top_k_kfs: int = 3,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """Fast (~1.4 ms) multi-KF GPU XFeat canonical anchor query (prefers KF 0 when within 75 deg!)."""
        with self.lock:
            if not self.kfs:
                return None, None, 0
            ranked = sorted(self.kfs, key=lambda kf: rot_geodesic_deg(R_cur, kf.R_kf))
            sel = ranked[:top_k_kfs]
            if rot_geodesic_deg(R_cur, self.kfs[0].R_kf) < 75.0:
                sel = [self.kfs[0]] + [kf for kf in sel if kf.kf_id != 0][: max(1, top_k_kfs - 1)]

        best_R, best_t, best_inl = None, None, 0
        for kf in sel:
            if kf.p3_obj.shape[0] < 14:
                continue
            roll_k = float(inplane_twist_rad(R_cur, kf.R_kf))
            kps, des = xfeat.extract_roi(rgb_t, bbox, mask_t=mask_t, top_k=280, sz=256, roll_rad=roll_k)
            if kps.shape[0] < 14:
                continue
            R_m, t_m, n_inl, _ = xfeat.match_and_solve_gpu(
                kps, des, d_t, kf.p3_obj, kf.des,
                self.K_params, self.K_f64,
                sim_thresh=0.72, inl_thresh_m=0.014, allow_pnp_fallback=True,
                rng_seed=(self.obj_id * 1000003 + int(kf.kf_id) * 97 + int(kps.shape[0]) * 13) & 0x7FFFFFFF,
                min_depth_m=(depth_bounds.min_depth_m if depth_bounds is not None else None),
                max_depth_m=(depth_bounds.max_depth_m if depth_bounds is not None else None),
            )
            if R_m is not None and n_inl >= 14:
                eff_inl = int(n_inl) + (6 if kf.kf_id == 0 else 0)
                if eff_inl > best_inl:
                    best_R, best_t, best_inl = R_m, t_m, int(n_inl)
                if kf.kf_id == 0 and n_inl >= 24:
                    break
        if best_R is None:
            return None, None, 0
        return best_R, best_t, int(best_inl)

    @torch.no_grad()
    def query_roma_pgo(
        self,
        frame_idx: int,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        bbox: Tuple[int, int, int, int],
        R_cur: torch.Tensor,
        t_cur: torch.Tensor,
        roma: FastRoMaMatcher,
        allow_mint: bool = True,
        low_inl: bool = False,
        try_flip_rolls: bool = False,
        force_flip_roll: bool = False,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int, float, Optional[dict], Optional[dict]]:
        """Fast Tier-2 RoMa-336 + Free 1024-D DINOv2 Visual Retrieval (1 KF match on routine frames = 2.2x faster!).

        NEVER mints a KF inside this call! Returns an optional `mint_pack` (loop-closed KF) and `enc_pack`
        (reusable already-encoded pyramid for 0-ms `mint_direct_kf` on novel cleanly-locked views!).
        """
        with self.lock:
            kfs_snap = list(self.kfs)
            pgo_seq = self._pgo_seq
            self._pgo_seq += 1
        if not kfs_snap:
            return None, None, 0, 0.0, None, None

        roll_q = float(inplane_twist_rad(R_cur, kfs_snap[0].R_kf))
        qp, qm = roma.encode_roi(rgb_t, mask_t, bbox, roll_rad=roll_q, mask_bg=(mask_t is not None))
        qv = extract_dino_vec(qp, qm)

        valid_ids = [i for i, kf in enumerate(kfs_snap) if kf.roma_pyr is not None and kf.d_full is not None]
        if not valid_ids:
            return None, None, 0, 0.0, None, None

        ang_map = {i: rot_geodesic_deg(R_cur, kfs_snap[i].R_kf) for i in valid_ids}
        dists = sorted([(ang_map[i], i) for i in valid_ids])
        need_new_kf = allow_mint and (len(kfs_snap) < self.max_kfs) and (dists[0][0] >= self.min_angle_deg)
        enc_pack = {
            "frame_idx": frame_idx, "qp": qp, "qm": qm, "qv": qv,
            "bbox": bbox, "roll_q": roll_q, "nearest_ki": dists[0][1], "min_ang": dists[0][0],
        }

        # Zero-cost 1024-D DINOv2 visual retrieval catches 40-180 deg rotational drift instantly!
        best_vis_ki = -1
        if len(valid_ids) > 1:
            dvecs = torch.stack([kfs_snap[i].dino_vec for i in valid_ids], dim=0)
            best_vis_ki = valid_ids[int((dvecs @ qv).argmax().item())]

        # 1 KF match on routine locked frames (~18 ms -> 2x faster!), 2 KF matches ONLY on mint or low-inlier!
        max_cands = 2 if (need_new_kf or low_inl) else 1
        cand_ids: List[int] = []
        if best_vis_ki >= 0 and (pgo_seq % 2 == 1) and (not need_new_kf):
            cand_ids.append(best_vis_ki)
        elif dists:
            cand_ids.append(dists[0][1])
        if best_vis_ki >= 0 and best_vis_ki not in cand_ids:
            cand_ids.append(best_vis_ki)
        if need_new_kf and len(cand_ids) < max_cands:
            base_ki = cand_ids[0]
            for ang_d, idx_d in dists[:6]:
                if len(cand_ids) >= max_cands:
                    break
                if idx_d not in cand_ids and ang_d < 65.0 and rot_geodesic_deg(kfs_snap[base_ki].R_kf, kfs_snap[idx_d].R_kf) >= 12.0:
                    cand_ids.append(idx_d)
        if len(cand_ids) < max_cands and 0 in valid_ids and 0 not in cand_ids and ang_map[0] < 65.0:
            cand_ids.append(0)

        matches = []
        for ki in cand_ids[:max_cands]:
            kf = kfs_snap[ki]
            seed_k = (self.obj_id * 1000003 + int(frame_idx) * 9176 + ki * 31) & 0x7FFFFFFF
            R_rel, t_rel, nr, cr = roma.match_pyramids_to_3d(
                kf.roma_pyr, kf.roma_meta, kf.d_full, kf.m_full,
                qp, qm, d_t, mask_t,
                self.K_params, T_a_to_canon=None,
                cert_thresh=0.05, max_pts=512, inl_thresh_m=0.015, rng_seed=seed_k,
                z_range_a=kf.depth_bounds.roma_pair(),
                z_range_b=(depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS).roma_pair(),
            )
            if R_rel is not None and ((nr >= 42 and cr >= 0.08) or (nr >= 32 and cr >= 0.14)):
                R_c = R_rel @ kf.R_kf
                t_c = R_rel @ kf.t_kf + t_rel
                d_ang = rot_geodesic_deg(R_c, R_cur)
                strong_loop = (nr >= 95 and cr >= 0.15) or (nr >= 65 and cr >= 0.19)
                if d_ang < 55.0 or strong_loop:
                    matches.append((nr * (0.2 + cr), int(nr), float(cr), ki, R_rel, t_rel, R_c, t_c))

        if (not matches and try_flip_rolls) or force_flip_roll:
            # Zero-cost on normal frames! Tests 180-deg flip first (1 encode + 1 match = 18 ms!) via free 1024-D DINOv2!
            dvecs_all = torch.stack([kfs_snap[i].dino_vec for i in valid_ids], dim=0)
            rolls_try = (math.pi,) if (force_flip_roll or not low_inl) else (math.pi, 0.5 * math.pi, -0.5 * math.pi)
            for ri, d_roll in enumerate(rolls_try):
                qp_f, qm_f = roma.encode_roi(rgb_t, mask_t, bbox, roll_rad=roll_q + d_roll, mask_bg=(mask_t is not None))
                qv_f = extract_dino_vec(qp_f, qm_f)
                best_i = valid_ids[int((dvecs_all @ qv_f).argmax().item())]
                kf = kfs_snap[best_i]
                seed_f = (self.obj_id * 1000003 + int(frame_idx) * 9176 + 500 + ri * 31 + best_i) & 0x7FFFFFFF
                R_rel, t_rel, nr, cr = roma.match_pyramids_to_3d(
                    kf.roma_pyr, kf.roma_meta, kf.d_full, kf.m_full,
                    qp_f, qm_f, d_t, mask_t,
                    self.K_params, T_a_to_canon=None,
                    cert_thresh=0.05, max_pts=512, inl_thresh_m=0.016, rng_seed=seed_f,
                    z_range_a=kf.depth_bounds.roma_pair(),
                    z_range_b=(depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS).roma_pair(),
                )
                min_nr_ok = ((nr >= 55 and cr >= 0.14) or (nr >= 45 and cr >= 0.18)) if force_flip_roll else ((nr >= 75 and cr >= 0.15) or (nr >= 55 and cr >= 0.19))
                if R_rel is not None and min_nr_ok:
                    R_c = R_rel @ kf.R_kf
                    t_c = R_rel @ kf.t_kf + t_rel
                    # Weight flip match fairly against normal match (so Schur arbiter can cleanly pick the stronger hypothesis)
                    matches.append((nr * (0.2 + cr), int(nr), float(cr), best_i, R_rel, t_rel, R_c, t_c))
                    allow_mint = False
                    break

        if not matches:
            return None, None, 0, 0.0, None, enc_pack

        matches.sort(key=lambda x: -x[0])
        _, nr_b, cr_b, ki_b, _, _, R_best, t_best = matches[0]
        d_ang_best = rot_geodesic_deg(R_best, R_cur)
        min_ang_new = min(rot_geodesic_deg(R_best, kf.R_kf) for kf in kfs_snap)

        ok_kf_match = (nr_b >= 54 and cr_b >= 0.095) or (nr_b >= 38 and cr_b >= 0.15)
        mint_pack = None
        if allow_mint and (len(kfs_snap) < self.max_kfs) and (min_ang_new >= self.min_angle_deg) and ok_kf_match and (d_ang_best <= 20.0):
            mint_pack = {
                "frame_idx": frame_idx, "R_best": R_best, "t_best": t_best,
                "matches": matches, "qp": qp, "qm": qm, "qv": qv,
                "bbox": bbox, "roll_q": roll_q,
            }
        return R_best, t_best, int(nr_b), float(cr_b), mint_pack, enc_pack

    @torch.no_grad()
    def mint_direct_kf(
        self,
        enc_pack: dict,
        R_cur: torch.Tensor,
        t_cur: torch.Tensor,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        c_obj: torch.Tensor,
        max_rad2: float,
        xfeat: GPUXFeatAnchor,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> bool:
        """0-ms RoMa-cost direct KF minting for cleanly-locked novel views (prevents 360-deg KF-bank starvation!)."""
        with self.lock:
            if len(self.kfs) >= self.max_kfs or not self.kfs:
                return False
            min_ang = min(rot_geodesic_deg(R_cur, kf.R_kf) for kf in self.kfs)
            if min_ang < self.min_angle_deg:
                return False
            near_ki = int(enc_pack["nearest_ki"])
            near_kf = self.kfs[near_ki]
            R_rel = R_cur @ near_kf.R_kf.T
            t_rel = t_cur - R_rel @ near_kf.t_kf
            new_id = self.pgo.add_node(R_cur.clone(), t_cur.clone())
            self.pgo.add_edge(near_ki, new_id, R_rel, t_rel, weight=0.35)

            bbox = enc_pack["bbox"]
            roll_q = enc_pack["roll_q"]
            kps_xf, des_xf = xfeat.extract_roi(rgb_t, bbox, mask_t=mask_t, top_k=260, sz=256, roll_rad=roll_q)
            if kps_xf.shape[0] >= 4:
                db = depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS
                p3_xf, d3_xf = xfeat.lift_to_canonical(kps_xf, des_xf, d_t, R_cur, t_cur, self.K_params, c_obj, max_rad2 * 1.35, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
                p3_cam = (p3_xf @ R_cur.T + t_cur[None, :]) if p3_xf.shape[0] > 0 else p3_xf
            else:
                p3_xf = torch.empty((0, 3), device=self.device, dtype=torch.float32)
                p3_cam = p3_xf
                d3_xf = torch.empty((0, 64), device=self.device, dtype=torch.float16)

            new_kf = KeyframeV15(
                kf_id=new_id, frame_idx=enc_pack["frame_idx"], R_kf=R_cur.clone(), t_kf=t_cur.clone(),
                p3_cam=p3_cam.clone(), p3_obj=p3_xf.clone(), des=d3_xf.clone(),
                roma_pyr=enc_pack["qp"], roma_meta=enc_pack["qm"], dino_vec=enc_pack["qv"].clone(),
                d_full=d_t.clone(), m_full=(mask_t.clone() if mask_t is not None else None),
                bbox=bbox, roll_rad=roll_q,
                depth_bounds=(depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS),
            )
            self.kfs.append(new_kf)
            return True

    @torch.no_grad()
    def commit_kf(
        self,
        mint_pack: dict,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        c_obj: torch.Tensor,
        max_rad2: float,
        xfeat: GPUXFeatAnchor,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]:
        """Atomically add a depth-verified KF into OnlineSE3PoseGraph, optimize, and re-lift all KFs."""
        R_best = mint_pack["R_best"]
        t_best = mint_pack["t_best"]
        matches = mint_pack["matches"]
        with self.lock:
            if len(self.kfs) >= self.max_kfs:
                return None, None, False
            pgo_staged = self.pgo.clone()
            new_id = pgo_staged.add_node(R_best, t_best)
            for _, nr_e, cr_e, ki_e, R_re, t_re, R_ce, t_ce in matches:
                if rot_geodesic_deg(R_ce, R_best) <= 18.0 and float(torch.linalg.norm(t_ce - t_best).item()) <= 0.045:
                    w_edge = min(2.5, (nr_e / 120.0) * (max(0.25, cr_e * 2.5) ** 1.3))
                    pgo_staged.add_edge(ki_e, new_id, R_re, t_re, weight=w_edge)
            pgo_staged.optimize(n_iters=14, damping=1e-3)
            R_opt = pgo_staged.nodes_R[new_id].clone()
            t_opt = pgo_staged.nodes_t[new_id].clone()
            if not (torch.isfinite(R_opt).all() and torch.isfinite(t_opt).all()):
                return None, None, False

            bbox = mint_pack["bbox"]
            roll_q = mint_pack["roll_q"]
            kps_xf, des_xf = xfeat.extract_roi(rgb_t, bbox, mask_t=mask_t, top_k=260, sz=256, roll_rad=roll_q)
            if kps_xf.shape[0] >= 4:
                db = depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS
                p3_xf, d3_xf = xfeat.lift_to_canonical(kps_xf, des_xf, d_t, R_opt, t_opt, self.K_params, c_obj, max_rad2 * 1.35, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
                p3_cam = (p3_xf @ R_opt.T + t_opt[None, :]) if p3_xf.shape[0] > 0 else p3_xf
            else:
                p3_xf = torch.empty((0, 3), device=self.device, dtype=torch.float32)
                p3_cam = p3_xf
                d3_xf = torch.empty((0, 64), device=self.device, dtype=torch.float16)

            new_kf = KeyframeV15(
                kf_id=new_id, frame_idx=mint_pack["frame_idx"], R_kf=R_opt.clone(), t_kf=t_opt.clone(),
                p3_cam=p3_cam.clone(), p3_obj=p3_xf.clone(), des=d3_xf.clone(),
                roma_pyr=mint_pack["qp"], roma_meta=mint_pack["qm"], dino_vec=mint_pack["qv"].clone(),
                d_full=d_t.clone(), m_full=(mask_t.clone() if mask_t is not None else None),
                bbox=bbox, roll_rad=roll_q,
                depth_bounds=(depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS),
            )
            self.kfs.append(new_kf)
            self.pgo = pgo_staged
            for jj, kfj in enumerate(self.kfs):
                Rj = pgo_staged.nodes_R[jj].clone()
                tj = pgo_staged.nodes_t[jj].clone()
                kfj.R_kf = Rj
                kfj.t_kf = tj
                if kfj.p3_cam.shape[0] > 0:
                    kfj.p3_obj = (kfj.p3_cam - tj[None, :]) @ Rj
            self.pgo_updates += 1
            return R_opt, t_opt, True

    @torch.no_grad()
    def relocalize_4roll(
        self,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        bbox: Tuple[int, int, int, int],
        xfeat: GPUXFeatAnchor,
        max_hypos: int = 8,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
        """Fast (~3.0 ms) 6-Roll GPU XFeat multi-KF global relocalizer."""
        with self.lock:
            kfs_snap = [kf for kf in self.kfs if kf.p3_obj.shape[0] >= 12]
        if not kfs_snap:
            return []
        rolls = xfeat.extract_roi_4rolls(rgb_t, bbox, mask_t=mask_t, top_k=220, sz=224)
        if not rolls:
            return []
        roll_des = [r[1] for r in rolls]
        kf_des = [kf.des for kf in kfs_snap]
        pairs = xfeat.rank_mnn_pairs_gpu(roll_des, kf_des, sim_thresh=0.70, min_count=10)
        hypos: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        for _cnt, r_idx, kf_idx in pairs[:max_hypos]:
            if r_idx >= len(rolls) or kf_idx >= len(kfs_snap):
                continue
            kps_r, des_r = rolls[r_idx]
            kf = kfs_snap[kf_idx]
            R_m, t_m, n_inl, _ = xfeat.match_and_solve_gpu(
                kps_r, des_r, d_t, kf.p3_obj, kf.des,
                self.K_params, self.K_f64,
                sim_thresh=0.70, inl_thresh_m=0.016, allow_pnp_fallback=True,
                rng_seed=(self.obj_id * 1000003 + r_idx * 131 + kf_idx * 37) & 0x7FFFFFFF,
                min_depth_m=(depth_bounds.min_depth_m if depth_bounds is not None else None),
                max_depth_m=(depth_bounds.max_depth_m if depth_bounds is not None else None),
            )
            if R_m is not None and n_inl >= 10:
                hypos.append((R_m, t_m, int(n_inl)))
        hypos.sort(key=lambda x: -x[2])
        return hypos[:max_hypos]

    @torch.no_grad()
    def relocalize_roma(
        self,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        bbox: Tuple[int, int, int, int],
        roma: FastRoMaMatcher,
        max_kfs_try: int = 2,
        R_hint: Optional[torch.Tensor] = None,
        frame_idx: int = 0,
        roll_phase: int = 0,
        max_rolls: int = 2,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
        """Progressive DINOv2-ranked multi-roll RoMa-336 relocalizer.

        Splits 4 canonical rolls into bounded 2-roll bursts (`roll_phase=0` -> `(0, pi)`;
        `roll_phase=1` -> `(+pi/2, -pi/2)`) to cap worst-case rescue frame latency at <= ~24 ms
        even under simultaneous multi-object occlusions (K=7)!
        """
        with self.lock:
            kfs_snap = [kf for kf in self.kfs if kf.roma_pyr is not None and kf.d_full is not None]
        if not kfs_snap:
            return []
        base_roll = float(inplane_twist_rad(R_hint, kfs_snap[0].R_kf)) if R_hint is not None else 0.0
        all_rolls = (0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi)
        if max_rolls >= 4:
            rolls_seq = list(enumerate(all_rolls))
        elif (int(roll_phase) % 2) == 0:
            rolls_seq = [(0, all_rolls[0]), (1, all_rolls[1])][:max(1, int(max_rolls))]
        else:
            rolls_seq = [(2, all_rolls[2]), (3, all_rolls[3])][:max(1, int(max_rolls))]

        hypos: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        dvecs = torch.stack([kf.dino_vec for kf in kfs_snap], dim=0)
        for ri, d_r in rolls_seq:
            roll_r = base_roll + d_r
            qp, qm = roma.encode_roi(rgb_t, mask_t, bbox, roll_rad=roll_r, mask_bg=(mask_t is not None))
            qv = extract_dino_vec(qp, qm)
            order = torch.argsort(dvecs @ qv, descending=True, stable=True).tolist()
            sel = [kfs_snap[i] for i in order[:max_kfs_try]]
            if kfs_snap[0] not in sel:
                sel.append(kfs_snap[0])
            for kf in sel:
                seed_r = (self.obj_id * 1000003 + int(frame_idx) * 9176 + 900 + ri * 64 + kf.kf_id) & 0x7FFFFFFF
                R_rel, t_rel, nr, cr = roma.match_pyramids_to_3d(
                    kf.roma_pyr, kf.roma_meta, kf.d_full, kf.m_full,
                    qp, qm, d_t, mask_t,
                    self.K_params, T_a_to_canon=None,
                    cert_thresh=0.05, max_pts=512, inl_thresh_m=0.016, rng_seed=seed_r,
                    z_range_a=kf.depth_bounds.roma_pair(),
                    z_range_b=(depth_bounds if depth_bounds is not None else DEFAULT_DEPTH_BOUNDS).roma_pair(),
                )
                if R_rel is not None and ((nr >= 34 and cr >= 0.08) or (nr >= 26 and cr >= 0.14)):
                    R_c = R_rel @ kf.R_kf
                    t_c = R_rel @ kf.t_kf + t_rel
                    hypos.append((R_c, t_c, int(nr)))
            if hypos and max(h[2] for h in hypos) >= 55:
                break
        hypos.sort(key=lambda x: -x[2])
        return hypos[:6]


# =========================================================================
# BayesSurfel-vNext V2: Compact Per-Object FP16 XFeat Keyframe Bank
# =========================================================================
@dataclass
class CompactKFEntryV2:
    kf_id: int
    frame_idx: int
    R_kf: torch.Tensor      # (3, 3) float32
    t_kf: torch.Tensor      # (3,)   float32
    p3_obj: torch.Tensor    # (M, 3) float32 canonical points
    n_obj: torch.Tensor     # (M, 3) float32 canonical normals
    uv: torch.Tensor        # (M, 2) float32 KF image coords
    des_fp16: torch.Tensor  # (M, 64) float16 L2-normalized XFeat descriptors
    sigma_z: torch.Tensor   # (M,)   float32 clean-lift depth sigma
    cell_ids: torch.Tensor  # (M,)   int64 4x4 cell IDs
    is_kf0: bool = False


class CompactXFeatKFBankV2:
    """Compact FP16 XFeat KF bank: immutable KF0 + <=12 session KFs (<=256 pts/KF, deterministic eviction)."""

    def __init__(
        self,
        obj_id: int,
        max_session_kfs: int = 12,
        max_pts_per_kf: int = 256,
        min_angle_deg: float = 15.0,
        cooldown_frames: int = 4,
    ) -> None:
        self.obj_id = int(obj_id)
        self.max_session_kfs = int(max_session_kfs)
        self.max_pts_per_kf = int(max_pts_per_kf)
        self.min_angle_deg = float(min_angle_deg)
        self.cooldown_frames = int(cooldown_frames)
        self.kfs: List[CompactKFEntryV2] = []
        self._next_kf_id: int = 0
        self._healthy_streak: int = 0
        self._last_mint_fid: int = -999

    def memory_bytes(self) -> int:
        tot = 0
        for kf in self.kfs:
            tot += kf.des_fp16.numel() * kf.des_fp16.element_size()
            tot += kf.p3_obj.numel() * kf.p3_obj.element_size()
            tot += kf.n_obj.numel() * kf.n_obj.element_size()
        return int(tot)

    @torch.no_grad()
    def init_kf0(
        self,
        frame_idx: int,
        R_kf: torch.Tensor,
        t_kf: torch.Tensor,
        p3_obj: torch.Tensor,
        n_obj: torch.Tensor,
        uv: torch.Tensor,
        des_fp32: torch.Tensor,
        sigma_z: torch.Tensor,
        cell_ids: torch.Tensor,
    ) -> None:
        M = min(self.max_pts_per_kf, int(p3_obj.shape[0]))
        if M < 4:
            return
        des_n = F.normalize(des_fp32[:M].float(), dim=-1).half().contiguous()
        entry = CompactKFEntryV2(
            kf_id=0, frame_idx=int(frame_idx),
            R_kf=R_kf.detach().float().clone(), t_kf=t_kf.detach().float().clone(),
            p3_obj=p3_obj[:M].detach().float().contiguous(),
            n_obj=n_obj[:M].detach().float().contiguous(),
            uv=uv[:M].detach().float().contiguous(),
            des_fp16=des_n,
            sigma_z=sigma_z[:M].detach().float().contiguous(),
            cell_ids=cell_ids[:M].detach().long().contiguous(),
            is_kf0=True,
        )
        self.kfs = [entry]
        self._next_kf_id = 1
        self._healthy_streak = 0
        self._last_mint_fid = int(frame_idx)

    @torch.no_grad()
    def maybe_admit(
        self,
        frame_idx: int,
        state: str,
        n_tight: int,
        inlier_ratio: float,
        occ_ratio: float,
        mean_dz_mm: float,
        R_kf: torch.Tensor,
        t_kf: torch.Tensor,
        p3_obj: torch.Tensor,
        n_obj: torch.Tensor,
        uv: torch.Tensor,
        des_fp32: torch.Tensor,
        sigma_z: torch.Tensor,
        cell_ids: torch.Tensor,
    ) -> bool:
        """Strictly deterministic KF admission per blueprint §3.2 (healthy locked frames only)."""
        healthy = (
            state == "LOCKED"
            and n_tight >= 48
            and inlier_ratio >= 0.62
            and occ_ratio <= 0.20
            and mean_dz_mm <= 7.5
            and int(p3_obj.shape[0]) >= 24
        )
        if not healthy:
            self._healthy_streak = 0
            return False
        self._healthy_streak += 1
        if self._healthy_streak < 2:
            return False
        if (int(frame_idx) - self._last_mint_fid) < self.cooldown_frames:
            return False
        if not self.kfs:
            self.init_kf0(frame_idx, R_kf, t_kf, p3_obj, n_obj, uv, des_fp32, sigma_z, cell_ids)
            return True
        # View novelty >= 15 deg from all existing KFs
        min_ang = min(rot_geodesic_deg(R_kf, kf.R_kf) for kf in self.kfs)
        if min_ang < self.min_angle_deg:
            return False

        # Deterministic eviction if session KF limit reached (never evict KF0!)
        sess = [i for i, kf in enumerate(self.kfs) if not kf.is_kf0]
        if len(sess) >= self.max_session_kfs:
            best_ev = sess[0]
            best_sep = 1e9
            for idx_i in sess:
                sep = min(
                    rot_geodesic_deg(self.kfs[idx_i].R_kf, self.kfs[j].R_kf)
                    for j in range(len(self.kfs)) if j != idx_i
                )
                if sep < best_sep - 1e-6:
                    best_sep = sep
                    best_ev = idx_i
            del self.kfs[best_ev]

        M = min(self.max_pts_per_kf, int(p3_obj.shape[0]))
        des_n = F.normalize(des_fp32[:M].float(), dim=-1).half().contiguous()
        self.kfs.append(CompactKFEntryV2(
            kf_id=self._next_kf_id, frame_idx=int(frame_idx),
            R_kf=R_kf.detach().float().clone(), t_kf=t_kf.detach().float().clone(),
            p3_obj=p3_obj[:M].detach().float().contiguous(),
            n_obj=n_obj[:M].detach().float().contiguous(),
            uv=uv[:M].detach().float().contiguous(),
            des_fp16=des_n,
            sigma_z=sigma_z[:M].detach().float().contiguous(),
            cell_ids=cell_ids[:M].detach().long().contiguous(),
            is_kf0=False,
        ))
        self._next_kf_id += 1
        self._last_mint_fid = int(frame_idx)
        return True

    @torch.no_grad()
    def query_xfeat_matches_v2(
        self,
        R_cur: torch.Tensor,
        t_cur: torch.Tensor,
        q_xy: torch.Tensor,
        q_des: torch.Tensor,
        q_p3: torch.Tensor,
        q_zok: torch.Tensor,
        q_sigz: torch.Tensor,
        K_params: Tuple[float, float, float, float],
        *,
        max_kfs: int = 3,
        max_matches: int = 192,
        cos_min: float = 0.74,
        max_reproj_px: float = 14.0,
        max_z_err_m: float = 0.035,
        crop_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Query top-<=3 nearest-view FP16 KFs -> deduplicated FP32 correspondence rows for V2 solver.

        Returns (p3_obj, uv_q, qz, z_ok, sig_u, sig_d, n_kf_cells).
        """
        dev = q_xy.device
        def _empty():
            return (
                torch.empty((0, 3), device=dev, dtype=torch.float32),
                torch.empty((0, 2), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.uint8),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.float32),
                0,
            )
        if not self.kfs or q_xy.shape[0] < 4:
            return _empty()

        # Select top-<=max_kfs nearest views (deterministic tie-break by kf_id)
        ranked = sorted(self.kfs, key=lambda kf: (rot_geodesic_deg(R_cur, kf.R_kf), kf.kf_id))[:max_kfs]
        dq_n = F.normalize(q_des.float(), dim=-1)
        fx, fy, cx, cy = [float(v) for v in K_params]
        sig_u_base = float(1.7 * max(1.0, crop_scale))

        p3_parts, uv_parts, qz_parts, zok_parts, sd_parts, cid_parts, sc_parts = [], [], [], [], [], [], []
        for kf in ranked:
            ds_n = kf.des_fp16.float().to(dev)
            if ds_n.shape[0] < 4:
                continue
            sim = ds_n @ dq_n.T
            j_best = torch.argmax(sim, dim=1)
            i_back = torch.argmax(sim, dim=0)
            i_ar = torch.arange(ds_n.shape[0], device=dev)
            c1 = sim[i_ar, j_best]
            mut = (i_back[j_best] == i_ar) & (c1 >= float(cos_min))
            if not bool(mut.any()):
                continue
            si = i_ar[mut]
            qj = j_best[mut]
            cs = c1[mut]
            p3o = kf.p3_obj[si].to(dev)
            uvq = q_xy[qj].float()
            zok = q_zok[qj].bool()
            qz = q_p3[qj, 2].float()
            # Geometric consistency check relative to current seed pose (reject wild outliers early!)
            pc = p3o @ R_cur.T + t_cur[None, :]
            pz_ok = pc[:, 2] >= 0.08
            zc = pc[:, 2].clamp(min=1e-4)
            u_pr = fx * pc[:, 0] / zc + cx
            v_pr = fy * pc[:, 1] / zc + cy
            r2d = torch.hypot(u_pr - uvq[:, 0], v_pr - uvq[:, 1])
            dz_ok = (~zok) | ((pc[:, 2] - qz).abs() <= float(max_z_err_m))
            keep = pz_ok & (r2d <= float(max_reproj_px)) & dz_ok
            if not bool(keep.any()):
                continue
            p3o = p3o[keep]; uvq = uvq[keep]; zok = zok[keep]; qz = qz[keep]; cs = cs[keep]
            sig_src = kf.sigma_z[si[keep]].to(dev)
            sig_obs = q_sigz[qj[keep]].float()
            sd = torch.sqrt(sig_src * sig_src + sig_obs * sig_obs + 0.002 * 0.002)
            p3_parts.append(p3o); uv_parts.append(uvq); qz_parts.append(qz)
            zok_parts.append(zok.to(torch.uint8)); sd_parts.append(sd)
            cid_parts.append(kf.cell_ids[si[keep]].to(dev)); sc_parts.append(cs)

        if not p3_parts:
            return _empty()
        p3_all = torch.cat(p3_parts, dim=0)
        uv_all = torch.cat(uv_parts, dim=0)
        qz_all = torch.cat(qz_parts, dim=0)
        zok_all = torch.cat(zok_parts, dim=0)
        sd_all = torch.cat(sd_parts, dim=0)
        cid_all = torch.cat(cid_parts, dim=0)
        sc_all = torch.cat(sc_parts, dim=0)

        # Deterministic score-sorted dedup (3mm / 2px)
        order = torch.argsort(sc_all, descending=True, stable=True)
        p3_all = p3_all[order]; uv_all = uv_all[order]; qz_all = qz_all[order]
        zok_all = zok_all[order]; sd_all = sd_all[order]; cid_all = cid_all[order]
        if p3_all.shape[0] > 1:
            d2_m = ((p3_all[:, None, :] - p3_all[None, :, :]) ** 2).sum(dim=-1)
            d2_p = ((uv_all[:, None, :] - uv_all[None, :, :]) ** 2).sum(dim=-1)
            earlier = torch.triu(torch.ones((p3_all.shape[0], p3_all.shape[0]), device=dev, dtype=torch.bool), diagonal=1)
            sup = (((d2_m < 0.003 * 0.003) | (d2_p < 2.0 * 2.0)) & earlier).any(dim=0)
            kp = ~sup
            p3_all = p3_all[kp]; uv_all = uv_all[kp]; qz_all = qz_all[kp]
            zok_all = zok_all[kp]; sd_all = sd_all[kp]; cid_all = cid_all[kp]
        M = min(int(max_matches), int(p3_all.shape[0]))
        p3_all = p3_all[:M]; uv_all = uv_all[:M]; qz_all = qz_all[:M]
        zok_all = zok_all[:M]; sd_all = sd_all[:M]; cid_all = cid_all[:M]
        su_all = torch.full((M,), sig_u_base, device=dev, dtype=torch.float32)
        n_cells = int(torch.unique(cid_all).numel()) if M > 0 else 0
        return p3_all, uv_all, qz_all, zok_all, su_all, sd_all, n_cells
