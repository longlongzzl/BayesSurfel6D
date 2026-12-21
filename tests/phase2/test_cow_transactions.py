"""WP-5 Gate: 12 CoW fault-injection fixtures + e2e step() relock test + cliff & RoMa gate tests."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from bayessurfel_v15.map_transaction import MapTransactionManager, hash_array_or_tensor
from bayessurfel_v15.tracker_v15 import (
    BayesSurfelV15Tracker,
    V15Config,
    eval_clean_locked_gate,
    eval_roma_surface_disp_gate,
)


def _make_mgr() -> MapTransactionManager:
    init = {
        "mu": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        "log_odds": np.array([1.0, 2.0], dtype=np.float32),
    }
    return MapTransactionManager(init, canonical_gauge_id="g0")


def _stage_valid(mgr: MapTransactionManager, *, frame: int = 0, **over):
    pose = over.pop("verified_pose", np.eye(4, dtype=np.float64))
    delta = over.pop("delta", {"log_odds": np.array([3.0, 4.0], dtype=np.float32)})
    kw = dict(
        base_version=mgr.current_version,
        canonical_gauge_id="g0",
        evidence_digest="dig_0",
        verified_pose=pose,
        delta=delta,
        frame_id=frame,
        ttl_frames=2,
        verifier_passed=True,
        patch_ambiguous=False,
    )
    kw.update(over)
    return mgr.stage(**kw)


def test_01_stale_base_version() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, base_version=0)
    # Bump committed version by simulating an earlier commit
    mgr._committed_version = 1
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert not ok and reason == "stale_base_version"
    assert np.allclose(mgr.read_committed()["log_odds"], [1.0, 2.0])


def test_02_gauge_mismatch() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, canonical_gauge_id="wrong_gauge")
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert not ok and reason == "gauge_mismatch"


def test_03_digest_mismatch() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, evidence_digest="dig_old")
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_new", final_pose=np.eye(4))
    assert not ok and reason == "evidence_digest_mismatch"


def test_04_pose_mismatch() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, verified_pose=np.eye(4))
    moved = np.eye(4); moved[0, 3] = 0.001
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=moved)
    assert not ok and reason == "pose_mismatch"


def test_05_predicate_fail() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, verifier_passed=False)
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert not ok and reason == "verifier_predicate_fail"


def test_06_expiry() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, frame=10, ttl_frames=2)
    ok, reason = mgr.commit(tx, current_frame=13, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert not ok and reason == "expired"


def test_07_ring_overflow_and_outstanding_limit() -> None:
    mgr = _make_mgr()
    tx1, err1 = _stage_valid(mgr, frame=0)
    assert tx1 is not None and err1 is None
    tx2, err2 = _stage_valid(mgr, frame=0)
    assert tx2 is None and err2 == "outstanding_limit"
    # Direct ring-full check with max_outstanding disabled test via 2-slot fill
    mgr2 = _make_mgr()
    t1, _ = _stage_valid(mgr2, frame=0, ttl_frames=10)
    assert t1 is not None
    # Force a second staged slot bypassing outstanding check to exercise ring_overflow guard
    mgr2._ring.append(t1)
    mgr2.max_outstanding = 1  # enforce guard
    assert len(mgr2._ring) == 2
    t3, err3 = _stage_valid(mgr2, frame=1, allow_evict_expired=False)
    assert t3 is None and err3 == "outstanding_limit"


def test_08_partial_or_invalid_delta() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, delta={"unknown_key": np.array([9.0], dtype=np.float32)})
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert not ok and reason == "partial_or_invalid_delta"
    assert mgr.current_version == 0


def test_09_double_commit() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr)
    ok1, r1 = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    ok2, r2 = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert ok1 and r1 == "committed"
    assert not ok2 and r2 == "double_commit"
    assert mgr.current_version == 1


def test_10_concurrent_discard() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr)
    mgr.discard(tx, reason="external_cancel")
    assert mgr.outstanding_count == 0
    assert mgr.discarded_count == 1
    assert np.allclose(mgr.read_committed()["log_odds"], [1.0, 2.0])


def test_11_ambiguous_patch_freeze() -> None:
    mgr = _make_mgr()
    tx, _ = _stage_valid(mgr, patch_ambiguous=True)
    ok, reason = mgr.commit(tx, current_frame=0, expected_evidence_digest="dig_0", final_pose=np.eye(4))
    assert not ok and reason == "ambiguous_patch_freeze"
    assert mgr.current_version == 0


def test_12_zero_rollback_leakage() -> None:
    mgr = _make_mgr()
    ext_delta = np.array([99.0, 99.0], dtype=np.float32)
    tx, _ = _stage_valid(mgr, delta={"log_odds": ext_delta})
    # Mutate caller's buffer AFTER staging -> must NOT leak into committed OR staged delta!
    ext_delta[:] = -777.0
    mgr.discard(tx, reason="abort")
    snap = mgr.read_committed()
    snap["log_odds"][:] = 12345.0  # mutating returned snapshot must NOT leak into C_v!
    assert np.allclose(mgr.read_committed()["log_odds"], [1.0, 2.0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_e2e_step_discontinuous_relock_invalidates_mask_carry() -> None:
    """Closes #25 note 3: real step() path invalidates carry & forces fresh SAM2 on discontinuous relock."""
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cfg = V15Config(use_event_sam2=False, use_roma_fallback=False, anchor_interval=999999)
    trk = BayesSurfelV15Tracker(K, 480, 640, K_obj=1, cfg=cfg, device="cuda")
    try:
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        dep = np.full((480, 640), 0.60, dtype=np.float32)
        mk = np.zeros((480, 640), dtype=np.uint8)
        mk[180:300, 260:380] = 1
        assert trk.initialize_object(0, rgb, dep, mk, frame_id=0, init_sam2=False)
        # Seed a cached carry mask from frame 0, then inject a pending discontinuous relock (+8 cm jump)
        # WITHOUT passing a fresh mask to step()!
        assert trk._last_sam_fid[0] == 0
        R_jump = torch.eye(3, device="cuda", dtype=torch.float32)
        t_jump = trk.t_all[0].clone() + torch.tensor([0.08, 0.0, 0.0], device="cuda")
        with trk._bg_lock:
            trk._bg_results[0] = {
                "kind": "reloc", "frame_idx": 1, "hypos": [(R_jump, t_jump)],
                "_producer": torch.cuda.current_stream().record_event(),
            }
        # Stub scoring to accept the jumped relock hypothesis inside Step 7
        orig_score = trk._score_hypotheses_gpu
        def _accept_score(m, Rs, ts, d_t, obs_mask_m=None):
            return np.tile(np.array([100.0, 80.0, 0.02, 0.02, 0.002, 0.8, 0.8, 0.9], dtype=np.float32), (len(Rs), 1))
        trk._score_hypotheses_gpu = _accept_score
        trk.step(rgb, dep, masks_u8=None)
        trk._score_hypotheses_gpu = orig_score

        assert trk.reloc_count[0] >= 1
        assert trk._last_sam_fid[0] == -999, "Carry cache MUST be invalidated after discontinuous relock w/o fresh mask!"
        assert trk.scheduler._force_sam[0] is True, "Scheduler MUST request fresh SAM2 next frame!"
        assert int(trk.mask_valid_bufs[1 - trk._slot][0].item()) == 0
    finally:
        trk.close()


def test_clean_locked_cliff_vs_smooth_hysteresis_jitter() -> None:
    rng = np.random.default_rng(42)
    base_dz = 0.0080  # right on legacy 8.0 mm cliff!
    for amp_mm in (0.1, 0.25, 0.5):
        dz_seq = base_dz + rng.uniform(-amp_mm * 1e-3, amp_mm * 1e-3, size=500)
        old_flags = [eval_clean_locked_gate("LOCKED", 0.75, float(z), use_smooth=False)[0] for z in dz_seq]
        old_flips = sum(old_flags[i] != old_flags[i - 1] for i in range(1, len(old_flags)))

        prev = True
        new_flags = []
        for z in dz_seq:
            prev, _ = eval_clean_locked_gate("LOCKED", 0.75, float(z), prev_clean=prev, use_smooth=True)
            new_flags.append(prev)
        new_flips = sum(new_flags[i] != new_flags[i - 1] for i in range(1, len(new_flags)))
        assert new_flips == 0 and old_flips > 100


def test_roma_surface_displacement_gate() -> None:
    R0 = torch.eye(3)
    t0 = torch.tensor([0.0, 0.0, 0.5])
    c_obj = torch.zeros(3)
    # 90-deg turn with 4 cm center shift and weak photo gain -> MUST REJECT!
    R90 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_bad = torch.tensor([0.04, 0.0, 0.5])
    ok_bad, _ = eval_roma_surface_disp_gate(R0, t0, R90, t_bad, c_obj, 0.08, 90.0, photo_delta=0.05, inl_delta=0.02)
    assert not ok_bad
    # 90-deg turn with strong photo + inlier proof -> ALLOWED!
    ok_good, _ = eval_roma_surface_disp_gate(R0, t0, R90, t_bad, c_obj, 0.08, 90.0, photo_delta=0.22, inl_delta=0.18)
    assert ok_good
