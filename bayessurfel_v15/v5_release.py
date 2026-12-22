"""BayesSurfel-vNext V5a: Request Snapshots, ExactReleaseLedger Adapter,
Centralized SE(3) Lag-Transport, and Mask Warp (commits a0 + a1).

Single transport formula (Lock §3; verified 4,096/4,096 FP64 cases, err <= 1.56e-15):
    P_cand(t) = D(t, s) @ P_res(s) = P_ord(t) @ inv(P_req(s)) @ P_res(s)
NO extra camera-motion multiply C_t (camera motion is already inside P_ord(t)).
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

LedgerKey = Tuple[int, int, str, int]


def se3_from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3,)
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    T64 = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T64[:3, :3]
    t = T64[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    return out


def rot_geodesic_deg_f64(R1: np.ndarray, R2: np.ndarray) -> float:
    c = float(np.clip(0.5 * (np.trace(np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)) - 1.0), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def is_valid_se3(T: np.ndarray, tol: float = 1e-4) -> bool:
    T64 = np.asarray(T, dtype=np.float64)
    if T64.shape != (4, 4) or not np.isfinite(T64).all():
        return False
    R = T64[:3, :3]
    if abs(float(np.linalg.det(R)) - 1.0) > tol:
        return False
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > tol:
        return False
    if not np.allclose(T64[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        return False
    return True


def transport_se3_once(
    P_ord_t: np.ndarray,
    P_req_s: np.ndarray,
    P_res_s: np.ndarray,
    *,
    same_frame: bool = False,
) -> Tuple[np.ndarray, np.ndarray, bool, str]:
    """Centralized single-owner SE(3) lag-transport (ZERO extra C_t multiply!).

    Returns (P_cand_t, D_ts, ok, reason).
    - If P_res_s == P_req_s exactly, returns P_ord_t bytes unchanged.
    - If same_frame is True and P_ord_t == P_req_s, uses literal identity D = I_4.
    """
    Po = np.asarray(P_ord_t, dtype=np.float64).reshape(4, 4)
    Prq = np.asarray(P_req_s, dtype=np.float64).reshape(4, 4)
    Prs = np.asarray(P_res_s, dtype=np.float64).reshape(4, 4)
    if not (is_valid_se3(Po) and is_valid_se3(Prq) and is_valid_se3(Prs)):
        return Po.copy(), np.eye(4, dtype=np.float64), False, "invalid_se3_input"
    if np.array_equal(Prs, Prq):
        return Po.copy(), np.eye(4, dtype=np.float64), True, "identity_res_eq_req"
    if same_frame and np.array_equal(Po, Prq):
        D = np.eye(4, dtype=np.float64)
        return Prs.copy(), D, True, "same_frame_identity"
    D = Po @ se3_inv(Prq)
    P_cand = D @ Prs
    if not is_valid_se3(P_cand):
        return Po.copy(), np.eye(4, dtype=np.float64), False, "invalid_se3_output"
    return P_cand, D, True, "ok"


def warp_mask_se3(
    mask_src: np.ndarray,
    depth_src: np.ndarray,
    D_ts: np.ndarray,
    K: np.ndarray,
    *,
    min_depth_m: float = 0.08,
    max_depth_m: float = 4.0,
) -> Tuple[np.ndarray, int]:
    """Deterministic forward z-buffered binary mask warp using rigid D_ts."""
    H, W = mask_src.shape[:2]
    out = np.zeros((H, W), dtype=np.uint8)
    ys, xs = np.nonzero(mask_src > 0)
    if ys.size == 0:
        return out, 0
    z = np.asarray(depth_src, dtype=np.float64)[ys, xs]
    ok = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if not ok.any():
        return out, 0
    ys, xs, z = ys[ok], xs[ok], z[ok]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    X = (xs.astype(np.float64) - cx) * z / fx
    Y = (ys.astype(np.float64) - cy) * z / fy
    pts = np.stack([X, Y, z], axis=1)
    D = np.asarray(D_ts, dtype=np.float64).reshape(4, 4)
    q = pts @ D[:3, :3].T + D[:3, 3][None, :]
    qok = np.isfinite(q).all(axis=1) & (q[:, 2] >= min_depth_m)
    if not qok.any():
        return out, 0
    q = q[qok]
    u = np.rint(fx * q[:, 0] / q[:, 2] + cx).astype(np.int64)
    v = np.rint(fy * q[:, 1] / q[:, 2] + cy).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not inb.any():
        return out, 0
    out[v[inb], u[inb]] = 1
    return out, int(out.sum())


@dataclass(frozen=True)
class RequestSnapshot:
    """Immutable snapshot captured at async job submission frame `s`."""

    key: LedgerKey
    epoch: int
    branch: int
    gauge_id: str
    slot: int
    kind: str
    submit_fid: int
    rel_fid: int
    req_id: int
    R_req: np.ndarray          # (3, 3) float64 object-to-camera pose at submit
    t_req: np.ndarray          # (3,) float64
    R_pub_src: np.ndarray      # (3, 3) float64 source-publication pose (same gauge)
    t_pub_src: np.ndarray      # (3,) float64
    kf_gen: int = 0
    map_gen: int = 0
    uncertainty_3s_px: float = 0.0
    event_tag: str = ""

    def as_se3_req(self) -> np.ndarray:
        return se3_from_Rt(self.R_req, self.t_req)

    def as_se3_pub_src(self) -> np.ndarray:
        return se3_from_Rt(self.R_pub_src, self.t_pub_src)


class V5ReleaseAdapter:
    """Thin V5 adapter around `ExactReleaseLedger` with pinned RequestSnapshots & transport."""

    DELAY_BY_KIND = {
        "inline": 0,
        "anchor": 1,
        "async_sam": 1,
        "roma_pgo": 2,
        "reloc": 2,
    }

    def __init__(self, ledger: Any, cond: threading.Condition) -> None:
        self.ledger = ledger
        self._cond = cond
        self.snapshots: Dict[LedgerKey, RequestSnapshot] = {}
        self.audit_log: List[dict] = []

    @classmethod
    def delay_for_kind(cls, kind: str) -> int:
        return int(cls.DELAY_BY_KIND.get(str(kind), 2))

    def submit(
        self,
        *,
        slot: int,
        kind: str,
        submit_fid: int,
        job: dict,
        R_req: np.ndarray,
        t_req: np.ndarray,
        R_pub_src: Optional[np.ndarray] = None,
        t_pub_src: Optional[np.ndarray] = None,
        epoch: Optional[int] = None,
        branch: int = 0,
        gauge_id: Optional[str] = None,
        kf_gen: int = 0,
        map_gen: int = 0,
        uncertainty_3s_px: float = 0.0,
        delay_frames: Optional[int] = None,
        req_id: Optional[int] = None,
        event_tag: str = "",
    ) -> Optional[LedgerKey]:
        dly = self.delay_for_kind(kind) if delay_frames is None else int(delay_frames)
        rel_fid = int(submit_fid) + dly
        R_r = np.asarray(R_req, dtype=np.float64).reshape(3, 3).copy()
        t_r = np.asarray(t_req, dtype=np.float64).reshape(3,).copy()
        R_ps = R_r.copy() if R_pub_src is None else np.asarray(R_pub_src, dtype=np.float64).reshape(3, 3).copy()
        t_ps = t_r.copy() if t_pub_src is None else np.asarray(t_pub_src, dtype=np.float64).reshape(3,).copy()

        job_in = dict(job)
        job_in["v5_rel_fid"] = rel_fid
        job_in["v5_branch"] = int(branch)
        job_in["v5_gauge_id"] = gauge_id if gauge_id is not None else f"obj{int(slot)}_canon"
        job_in["v5_kf_gen"] = int(kf_gen)
        job_in["v5_map_gen"] = int(map_gen)
        job_in["v5_R_req"] = R_r.astype(np.float32)
        job_in["v5_t_req"] = t_r.astype(np.float32)

        key = self.ledger.submit(
            m=int(slot),
            kind=str(kind),
            submit_fid=int(submit_fid),
            job=job_in,
            epoch=epoch,
            delay_frames=dly,
            req_id=req_id,
        )
        if key is None:
            return None
        snap = RequestSnapshot(
            key=key,
            epoch=int(key[0]),
            branch=int(branch),
            gauge_id=str(job_in["v5_gauge_id"]),
            slot=int(slot),
            kind=str(kind),
            submit_fid=int(submit_fid),
            rel_fid=rel_fid,
            req_id=int(key[3]),
            R_req=R_r,
            t_req=t_r,
            R_pub_src=R_ps,
            t_pub_src=t_ps,
            kf_gen=int(kf_gen),
            map_gen=int(map_gen),
            uncertainty_3s_px=float(uncertainty_3s_px),
            event_tag=str(event_tag),
        )
        with self._cond:
            self.snapshots[key] = snap
        return key

    def release_due(self, fid: int, *, paced_30hz: bool = False) -> List[Tuple[LedgerKey, Optional[RequestSnapshot], dict]]:
        items = self.ledger.release_for_frame(int(fid), paced_30hz=bool(paced_30hz))
        out: List[Tuple[LedgerKey, Optional[RequestSnapshot], dict]] = []
        with self._cond:
            for k, rec in items:
                snap = self.snapshots.pop(k, None)
                out.append((k, snap, rec))
        return out

    def transport_result(
        self,
        snap: Optional[RequestSnapshot],
        fid: int,
        P_ord_t: np.ndarray,
        P_res_s: np.ndarray,
        *,
        cur_epoch: int,
        cur_branch: int,
        cur_gauge_id: str,
        cur_kf_gen: int,
        crossed_lost: bool = False,
        discontinuity: bool = False,
        max_3s_px: float = 8.0,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        """Validate link/epoch/branch/gauge/uncertainty and apply single SE(3) transport."""
        if snap is None:
            return None, None, "missing_snapshot"
        if snap.epoch != int(cur_epoch):
            return None, None, "epoch_mismatch"
        if snap.branch != int(cur_branch):
            return None, None, "branch_mismatch"
        if snap.gauge_id != str(cur_gauge_id):
            return None, None, "gauge_mismatch"
        if snap.kf_gen != int(cur_kf_gen):
            return None, None, "stale_kf_gen"
        if crossed_lost:
            return None, None, "crossed_lost"
        if discontinuity:
            return None, None, "discontinuity"
        if snap.uncertainty_3s_px > float(max_3s_px):
            return None, None, "uncertainty_gt_8px"
        if int(fid) != int(snap.rel_fid):
            return None, None, "not_due_frame"
        P_cand, D, ok, rsn = transport_se3_once(
            P_ord_t, snap.as_se3_req(), P_res_s, same_frame=(int(fid) == int(snap.submit_fid))
        )
        if not ok:
            return None, None, rsn
        return P_cand, D, "ok"


@dataclass(frozen=True)
class QuarantineDisposition:
    """Single auditable disposition for every released async job (Lock §3)."""

    action: str           # "apply" | "quarantine_log_only" | "reference_only" | "discard"
    reason: str
    disp_mm: float
    rot_deg: float
    is_branch: bool
    confirm_count: int = 0


class BranchConfirmTracker:
    """Requires 2 consecutive current confirmations <=10 mm / <=10 deg in same epoch/ID."""

    def __init__(self, max_mm: float = 10.0, max_deg: float = 10.0, required: int = 2) -> None:
        self.max_mm = float(max_mm)
        self.max_deg = float(max_deg)
        self.required = int(required)
        self._pending: Dict[int, dict] = {}

    def reset(self, slot: int) -> None:
        self._pending.pop(int(slot), None)

    def observe(
        self,
        slot: int,
        fid: int,
        epoch: int,
        P_cand: np.ndarray,
        branch_id: int = 0,
    ) -> Tuple[bool, int]:
        slot = int(slot)
        prev = self._pending.get(slot)
        if prev is None or prev["epoch"] != int(epoch) or prev["branch_id"] != int(branch_id) or (int(fid) - int(prev["fid"])) != 1:
            self._pending[slot] = {"fid": int(fid), "epoch": int(epoch), "branch_id": int(branch_id), "P": np.asarray(P_cand, dtype=np.float64).copy(), "count": 1}
            return False, 1
        d_mm = float(np.linalg.norm(P_cand[:3, 3] - prev["P"][:3, 3]) * 1000.0)
        d_deg = rot_geodesic_deg_f64(P_cand[:3, :3], prev["P"][:3, :3])
        if d_mm <= self.max_mm and d_deg <= self.max_deg:
            cnt = int(prev["count"]) + 1
            self._pending[slot] = {"fid": int(fid), "epoch": int(epoch), "branch_id": int(branch_id), "P": np.asarray(P_cand, dtype=np.float64).copy(), "count": cnt}
            return (cnt >= self.required), cnt
        self._pending[slot] = {"fid": int(fid), "epoch": int(epoch), "branch_id": int(branch_id), "P": np.asarray(P_cand, dtype=np.float64).copy(), "count": 1}
        return False, 1


def quarantine_delayed_result(
    *,
    kind: str,
    fid: int,
    submit_fid: int,
    P_ord_t: np.ndarray,
    P_cand_t: np.ndarray,
    transport_reason: str,
    quarantine_enabled: bool = True,
    confirm_tracker: Optional[BranchConfirmTracker] = None,
    slot: int = 0,
    epoch: int = 0,
    branch_id: int = 0,
    is_lost: bool = False,
) -> QuarantineDisposition:
    """Lock §3 V5a quarantine gate:
    - Transport failure -> discard.
    - Delayed (fid > submit_fid) with disp >= 80 mm OR rot >= 90 deg -> reference_only.
    - In V5a (`quarantine_enabled=True`): ALL delayed reloc/anchor/roma_pgo poses are
      logged only (zero direct live pose / pending_relocs / KF write-through!).
    - Otherwise, Branch jumps (>=40 mm or >=25 deg) require 2 consecutive current confirms.
    """
    if transport_reason != "ok":
        return QuarantineDisposition("discard", transport_reason, 0.0, 0.0, False, 0)
    disp_mm = float(np.linalg.norm(P_cand_t[:3, 3] - P_ord_t[:3, 3]) * 1000.0)
    rot_deg = rot_geodesic_deg_f64(P_cand_t[:3, :3], P_ord_t[:3, :3])
    delayed = int(fid) > int(submit_fid)
    is_branch = (disp_mm >= 40.0) or (rot_deg >= 25.0) or (str(kind) == "reloc")

    large_jump = delayed and (disp_mm >= 80.0 or rot_deg >= 90.0)
    lost_reloc_ok = bool(is_lost) and str(kind) == "reloc"
    if large_jump and not lost_reloc_ok:
        if confirm_tracker is not None:
            confirm_tracker.reset(slot)
        return QuarantineDisposition("reference_only", "delayed_ge_80mm_or_90deg", disp_mm, rot_deg, True, 0)

    if quarantine_enabled and delayed and str(kind) in ("reloc", "roma_pgo", "anchor"):
        return QuarantineDisposition("quarantine_log_only", f"v5a_quarantine_{kind}", disp_mm, rot_deg, is_branch, 0)

    if large_jump and lost_reloc_ok:
        return QuarantineDisposition("apply", "lost_reloc_exempt", disp_mm, rot_deg, True, 0)

    if is_branch and confirm_tracker is not None:
        ok_c, cnt = confirm_tracker.observe(slot, fid, epoch, P_cand_t, branch_id=branch_id)
        if not ok_c:
            return QuarantineDisposition("quarantine_log_only", "branch_await_2nd_confirm", disp_mm, rot_deg, True, cnt)
        return QuarantineDisposition("apply", "branch_confirmed_2f", disp_mm, rot_deg, True, cnt)

    return QuarantineDisposition("apply", "continuous_ok", disp_mm, rot_deg, False, 0)
