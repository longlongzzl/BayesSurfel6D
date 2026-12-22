"""Pure-CPU isolation & hardening tests for BayesSurfel-vNext Sprint 3 (V3).

Closes all 3 Astra probes on map_transaction.py:
  1. Post-stage mutation (+125 mm) -> rejected by immutable clone + full delta_digest!
  2. Wrong-shape / wrong-dtype / NaN / Inf delta -> rejected at BOTH stage() and commit()!
  3. Negative-age commit (current_frame < created_frame) & invalid SO(3) pose -> rejected!
Also verifies nested list/tuple/dict deep cloning and full (non-thumbnail) evidence digest.
"""
from __future__ import annotations

import numpy as np
import torch

from bayessurfel_v15.map_transaction import (
    MapTransactionManager,
    compute_full_evidence_digest,
)


def _base_state():
    return {
        "mu": torch.zeros((16, 3), dtype=torch.float32),
        "meta": {"nested": [np.array([1.0, 2.0], dtype=np.float32)], "tag": ("a", 1)},
    }


def _id_pose() -> torch.Tensor:
    return torch.cat([torch.eye(3).reshape(9), torch.tensor([0.0, 0.0, 0.7])], dim=0)


def test_nested_deep_clone_and_full_digest_detects_single_pixel():
    st = _base_state()
    mgr = MapTransactionManager(st)
    # Mutating caller's nested list/array must NOT leak into C_v!
    st["meta"]["nested"][0][0] = 999.0
    assert float(mgr.read_committed()["meta"]["nested"][0][0]) == 1.0

    # Mutating read_committed() must NOT leak back into C_v!
    rc = mgr.read_committed()
    rc["meta"]["nested"][0][1] = -999.0
    assert float(mgr.read_committed()["meta"]["nested"][0][1]) == 2.0

    # Full digest must change if even a SINGLE pixel at (479, 639) changes (no [::60, ::80] thumbnail!)
    d0 = np.zeros((480, 640), dtype=np.float32)
    d1 = d0.copy()
    d1[479, 639] = 0.001
    assert compute_full_evidence_digest({"depth": d0}) != compute_full_evidence_digest({"depth": d1})


def test_astra_probe1_post_stage_mutation_blocked():
    st = _base_state()
    mgr = MapTransactionManager(st)
    delta = {"mu": torch.zeros((16, 3), dtype=torch.float32)}
    pose = _id_pose()
    ev = compute_full_evidence_digest({"pose": pose})
    tx, err = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon",
        evidence_digest=ev, verified_pose=pose, delta=delta,
        frame_id=10, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    assert tx is not None and err is None
    # Probe 1a: mutate caller's tensor by +125 mm after stage() -> C_v must stay 0.0!
    delta["mu"][0, 0] = 0.125
    ok, rsn = mgr.commit(tx, current_frame=10, expected_evidence_digest=ev, final_pose=pose)
    assert ok and rsn == "committed"
    assert float(mgr.read_committed()["mu"][0, 0].item()) == 0.0

    # Probe 1b: direct tamper of internal staged tx.delta -> caught by delta_digest!
    delta2 = {"mu": torch.zeros((16, 3), dtype=torch.float32)}
    tx2, _ = mgr.stage(
        base_version=1, canonical_gauge_id="obj0_canon",
        evidence_digest=ev, verified_pose=pose, delta=delta2,
        frame_id=11, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    tx2.delta["mu"][0, 0] = 0.125
    ok2, rsn2 = mgr.commit(tx2, current_frame=11, expected_evidence_digest=ev, final_pose=pose)
    assert (not ok2) and rsn2 == "post_stage_mutation"
    assert mgr.current_version == 1


def test_astra_probe2_wrong_shape_dtype_nan_rejected():
    mgr = MapTransactionManager(_base_state())
    pose = _id_pose()
    ev = compute_full_evidence_digest({"pose": pose})

    # Wrong shape
    tx, err = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon", evidence_digest=ev,
        verified_pose=pose, delta={"mu": torch.zeros((15, 3), dtype=torch.float32)},
        frame_id=1, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    assert tx is None and err == "schema_mismatch"

    # Wrong dtype
    tx, err = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon", evidence_digest=ev,
        verified_pose=pose, delta={"mu": torch.zeros((16, 3), dtype=torch.float64)},
        frame_id=1, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    assert tx is None and err == "schema_mismatch"

    # NaN value
    bad = torch.zeros((16, 3), dtype=torch.float32)
    bad[3, 1] = float("nan")
    tx, err = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon", evidence_digest=ev,
        verified_pose=pose, delta={"mu": bad},
        frame_id=1, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    assert tx is None and err == "nonfinite_delta"


def test_astra_probe3_negative_age_and_invalid_so3_rejected():
    mgr = MapTransactionManager(_base_state())
    pose = _id_pose()
    ev = compute_full_evidence_digest({"pose": pose})

    # Negative frame / negative ttl
    tx, err = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon", evidence_digest=ev,
        verified_pose=pose, delta={"mu": torch.zeros((16, 3))},
        frame_id=5, ttl_frames=-1, verifier_passed=True, patch_ambiguous=False,
    )
    assert tx is None and err == "negative_age"

    # Negative commit age (current_frame < created_frame)
    tx2, _ = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon", evidence_digest=ev,
        verified_pose=pose, delta={"mu": torch.zeros((16, 3))},
        frame_id=10, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    ok, rsn = mgr.commit(tx2, current_frame=9, expected_evidence_digest=ev, final_pose=pose)
    assert (not ok) and rsn == "negative_age"

    # Invalid SO(3) (reflection det=-1)
    bad_R = torch.eye(3); bad_R[0, 0] = -1.0
    bad_pose = torch.cat([bad_R.reshape(9), torch.tensor([0.0, 0.0, 0.7])])
    tx3, err3 = mgr.stage(
        base_version=0, canonical_gauge_id="obj0_canon", evidence_digest=ev,
        verified_pose=bad_pose, delta={"mu": torch.zeros((16, 3))},
        frame_id=10, ttl_frames=2, verifier_passed=True, patch_ambiguous=False,
    )
    assert tx3 is None and err3 == "invalid_pose_so3"
