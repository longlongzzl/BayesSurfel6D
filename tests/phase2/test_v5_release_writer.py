"""Pure-CPU tests for BayesSurfel-vNext V5a (commits a0, a1, a2, a3).

Covers all Lock §5 V5a assertions:
  a0: test_off_bytes, test_ledger_exact_due
  a1: test_transport_se3_once (4,096 noncommuting FP64 + extra-C negative),
      test_mask_age_epoch, test_gap_gauge_cancel
  a2: test_bleach_158_to_160, test_no_stale_publication, test_release_permutations
  a3: test_ordered_retire, test_writer_isolation, test_writer_faults
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from bayessurfel_v15.tracker_v15 import ExactReleaseLedger, V15Config
from bayessurfel_v15.v5_release import (
    BranchConfirmTracker,
    V5ReleaseAdapter,
    quarantine_delayed_result,
    se3_from_Rt,
    se3_inv,
    transport_se3_once,
    warp_mask_se3,
)
from bayessurfel_v15.v5_writer import V5OrderedDurableWriter


def _rand_se3(rng: np.random.RandomState, r_scale: float = 0.6, t_scale: float = 0.25) -> np.ndarray:
    w = rng.randn(3) * r_scale
    th = float(np.linalg.norm(w))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if th < 1e-10:
        R = np.eye(3)
    else:
        R = np.eye(3) + (math.sin(th) / th) * K + ((1.0 - math.cos(th)) / (th * th)) * (K @ K)
    return se3_from_Rt(R, rng.randn(3) * t_scale)


def test_off_bytes():
    cfg = V15Config()
    assert cfg.use_vnext_v5 is False
    # Verify importing tracker_v15 / constructing V15Config does NOT import v5_release/v5_writer
    code = (
        "import sys; from bayessurfel_v15.tracker_v15 import V15Config; "
        "c = V15Config(); assert c.use_vnext_v5 is False; "
        "assert 'bayessurfel_v15.v5_release' not in sys.modules; "
        "assert 'bayessurfel_v15.v5_writer' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "perf_counter" not in inspect.getsource(ExactReleaseLedger.release_for_frame)


def test_ledger_exact_due():
    cond = threading.Condition(threading.Lock())
    led = ExactReleaseLedger(cond, max_inflight_per_slot_kind=3)
    adp = V5ReleaseAdapter(led, cond)
    I3 = np.eye(3)
    z3 = np.zeros(3)

    assert adp.delay_for_kind("inline") == 0
    assert adp.delay_for_kind("anchor") == 1
    assert adp.delay_for_kind("async_sam") == 1
    assert adp.delay_for_kind("roma_pgo") == 2
    assert adp.delay_for_kind("reloc") == 2

    k0 = adp.submit(slot=0, kind="inline", submit_fid=10, job={"v": 0}, R_req=I3, t_req=z3)
    k1 = adp.submit(slot=0, kind="anchor", submit_fid=10, job={"v": 1}, R_req=I3, t_req=z3)
    k2 = adp.submit(slot=0, kind="roma_pgo", submit_fid=10, job={"v": 2}, R_req=I3, t_req=z3)
    k3 = adp.submit(slot=0, kind="reloc", submit_fid=10, job={"v": 3}, R_req=I3, t_req=z3)
    popped = []
    with cond:
        while led.queue:
            popped.append(led.pop_next_locked())
    for kk, jj in popped:
        led.finish(kk, {"kind": jj["kind"], "frame_idx": jj["frame_idx"], "rel_fid": jj["rel_fid"]})
    r10 = adp.release_due(10)
    r11 = adp.release_due(11)
    r12 = adp.release_due(12)
    assert [x[0] for x in r10] == [k0]
    assert [x[0] for x in r11] == [k1]
    assert {x[0] for x in r12} == {k2, k3}


def test_transport_se3_once():
    rng = np.random.RandomState(100)
    max_err = 0.0
    extra_c_fails = 0
    for _ in range(4096):
        P_req_s = _rand_se3(rng)
        P_res_s = _rand_se3(rng, r_scale=0.15, t_scale=0.05) @ P_req_s
        C_cam = _rand_se3(rng, r_scale=0.25, t_scale=0.08)
        M_obj = _rand_se3(rng, r_scale=0.20, t_scale=0.05)
        L_pub = _rand_se3(rng, r_scale=0.05, t_scale=0.02)
        # Object-to-camera pose already carries camera motion C_cam!
        # Ground-truth relation at frame t for corrected source pose:
        P_ord_t = C_cam @ M_obj @ L_pub @ P_req_s
        P_expected = C_cam @ M_obj @ L_pub @ P_res_s
        P_got, _, ok, _ = transport_se3_once(P_ord_t, P_req_s, P_res_s)
        assert ok
        err = float(np.max(np.abs(P_got - P_expected)))
        if err > max_err:
            max_err = err
        assert err <= 1e-12
        # Negative test: adding C_cam again fails!
        P_wrong = C_cam @ P_got
        if float(np.max(np.abs(P_wrong - P_expected))) > 1e-9:
            extra_c_fails += 1
    assert max_err <= 1e-12
    assert extra_c_fails == 4096

    # Byte identity when P_res == P_req
    P0 = _rand_se3(rng)
    P1 = _rand_se3(rng)
    P_out, D_out, ok, rsn = transport_se3_once(P1, P0, P0.copy())
    assert ok and rsn == "identity_res_eq_req" and np.array_equal(P_out, P1) and np.array_equal(D_out, np.eye(4))

    # Same-frame identity
    P_sf, D_sf, ok_sf, rsn_sf = transport_se3_once(P0, P0, P1, same_frame=True)
    assert ok_sf and rsn_sf == "same_frame_identity" and np.array_equal(P_sf, P1) and np.array_equal(D_sf, np.eye(4))

    # Concrete numeric Lock §3 sanity: s=+100->+103, t cam+20 obj-5 => P_ord=+115 => result=+118 (NOT +138!)
    Prq = se3_from_Rt(np.eye(3), [0.100, 0.0, 0.0])
    Prs = se3_from_Rt(np.eye(3), [0.103, 0.0, 0.0])
    Po = se3_from_Rt(np.eye(3), [0.115, 0.0, 0.0])
    Pc, D, ok_c, _ = transport_se3_once(Po, Prq, Prs)
    assert ok_c and abs(Pc[0, 3] - 0.118) < 1e-12 and abs(D[0, 3] - 0.015) < 1e-12


def test_mask_age_epoch_and_gap_gauge_cancel():
    # Source mask warp
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    m_src = np.zeros((480, 640), dtype=np.uint8)
    m_src[220:260, 300:340] = 1
    d_src = np.full((480, 640), 1.0, dtype=np.float32)
    D = se3_from_Rt(np.eye(3), [0.04, 0.0, 0.0])  # +20 px along x at z=1m, fx=500
    m_w, cnt = warp_mask_se3(m_src, d_src, D, K)
    assert cnt > 1000
    ys, xs = np.nonzero(m_w)
    assert abs(float(xs.mean()) - 339.5) < 2.0

    # Epoch / branch / gauge / kf_gen / LOST / 3sigma>8px must discard cleanly
    cond = threading.Condition(threading.Lock())
    led = ExactReleaseLedger(cond)
    adp = V5ReleaseAdapter(led, cond)
    led.bump_epoch(0, 1)
    P = se3_from_Rt(np.eye(3), [0.0, 0.0, 1.0])
    k = adp.submit(slot=0, kind="roma_pgo", submit_fid=10, job={}, R_req=P[:3, :3], t_req=P[:3, 3], epoch=1, branch=2, gauge_id="gA", kf_gen=3, uncertainty_3s_px=2.0)
    snap = adp.snapshots[k]
    for kw, expected in [
        ({"cur_epoch": 2, "cur_branch": 2, "cur_gauge_id": "gA", "cur_kf_gen": 3}, "epoch_mismatch"),
        ({"cur_epoch": 1, "cur_branch": 3, "cur_gauge_id": "gA", "cur_kf_gen": 3}, "branch_mismatch"),
        ({"cur_epoch": 1, "cur_branch": 2, "cur_gauge_id": "gB", "cur_kf_gen": 3}, "gauge_mismatch"),
        ({"cur_epoch": 1, "cur_branch": 2, "cur_gauge_id": "gA", "cur_kf_gen": 4}, "stale_kf_gen"),
        ({"cur_epoch": 1, "cur_branch": 2, "cur_gauge_id": "gA", "cur_kf_gen": 3, "crossed_lost": True}, "crossed_lost"),
        ({"cur_epoch": 1, "cur_branch": 2, "cur_gauge_id": "gA", "cur_kf_gen": 3, "discontinuity": True}, "discontinuity"),
    ]:
        p_out, _, rsn = adp.transport_result(snap, 12, P, P, **kw)
        assert p_out is None and rsn == expected

    k_u = adp.submit(slot=1, kind="roma_pgo", submit_fid=10, job={}, R_req=P[:3, :3], t_req=P[:3, 3], uncertainty_3s_px=9.5)
    p_u, _, rsn_u = adp.transport_result(adp.snapshots[k_u], 12, P, P, cur_epoch=0, cur_branch=0, cur_gauge_id="obj1_canon", cur_kf_gen=0)
    assert p_u is None and rsn_u == "uncertainty_gt_8px"


def test_bleach_158_to_160_and_no_stale_publication():
    # Delayed s=158 -> f=160 reloc with 138.57 mm / 141.86 deg flip MUST be reference_only!
    P_ord = se3_from_Rt(np.eye(3), [0.0, 0.0, 0.8])
    R_flip = np.diag([1.0, -1.0, -1.0])
    P_flip = se3_from_Rt(R_flip, [0.14, 0.0, 0.8])
    d1 = quarantine_delayed_result(
        kind="reloc", fid=160, submit_fid=158, P_ord_t=P_ord, P_cand_t=P_flip,
        transport_reason="ok", quarantine_enabled=True, slot=0, epoch=0,
    )
    assert d1.action == "reference_only" and d1.is_branch is True

    # Even smaller delayed reloc MUST be quarantined in V5a (log-only, zero write-through!)
    P_small = se3_from_Rt(np.eye(3), [0.012, 0.0, 0.8])
    d2 = quarantine_delayed_result(
        kind="reloc", fid=160, submit_fid=158, P_ord_t=P_ord, P_cand_t=P_small,
        transport_reason="ok", quarantine_enabled=True, slot=0, epoch=0,
    )
    assert d2.action == "quarantine_log_only"

    # Branch confirmation requires 2 consecutive current frames <=10 mm / <=10 deg
    ct = BranchConfirmTracker()
    P_br = se3_from_Rt(np.eye(3), [0.055, 0.0, 0.8])
    d_c1 = quarantine_delayed_result(kind="inline", fid=10, submit_fid=10, P_ord_t=P_ord, P_cand_t=P_br, transport_reason="ok", quarantine_enabled=False, confirm_tracker=ct, slot=0, epoch=0)
    assert d_c1.action == "quarantine_log_only" and d_c1.confirm_count == 1
    P_br2 = se3_from_Rt(np.eye(3), [0.058, 0.0, 0.8])
    d_c2 = quarantine_delayed_result(kind="inline", fid=11, submit_fid=11, P_ord_t=P_ord, P_cand_t=P_br2, transport_reason="ok", quarantine_enabled=False, confirm_tracker=ct, slot=0, epoch=0)
    assert d_c2.action == "apply" and d_c2.confirm_count == 2


def test_release_permutations():
    def _run_perm(sleeps_ms: dict, reverse: bool = False):
        cond = threading.Condition(threading.Lock())
        led = ExactReleaseLedger(cond)
        adp = V5ReleaseAdapter(led, cond)
        I3 = np.eye(3); z3 = np.zeros(3)
        trace = []
        threads = []
        for fid in range(6):
            if fid in (0, 1, 2):
                adp.submit(slot=0, kind="reloc", submit_fid=fid, job={"tag": fid}, R_req=I3, t_req=z3, req_id=fid + 1)
            batch = []
            with cond:
                while led.queue:
                    batch.append(led.pop_next_locked())
            if reverse:
                batch.reverse()
            for k, j in batch:
                def _w(k=k, j=j):
                    ms = sleeps_ms.get(k[3], 0)
                    if ms > 0: time.sleep(ms / 1000.0)
                    led.finish(k, {"kind": j["kind"], "frame_idx": j["frame_idx"], "rel_fid": j["rel_fid"], "tag": j["tag"]})
                t = threading.Thread(target=_w, daemon=True); t.start(); threads.append(t)
            rel = adp.release_due(fid)
            trace.append((fid, [(k[3], rr["tag"]) for k, _, rr in rel]))
        for t in threads:
            t.join(timeout=5.0)
        return hashlib.sha256(json.dumps(trace).encode()).hexdigest()

    h0 = _run_perm({1: 0, 2: 0, 3: 0})
    for sm, rev in [({1: 5, 2: 5, 3: 5}, False), ({1: 20, 2: 20, 3: 20}, False), ({1: 40, 2: 10, 3: 2}, True)]:
        assert _run_perm(sm, reverse=rev) == h0


def test_ordered_retire_and_writer_isolation():
    def _run_writer(async_mode: bool, veto_pct: int):
        w = V5OrderedDurableWriter(K_obj=2, ring_slots=8, async_mode=async_mode)
        init0 = {"mu": np.zeros((4, 3), dtype=np.float32)}
        init1 = {"mu": np.ones((4, 3), dtype=np.float32)}
        w.init_store(0, init0, "obj0_canon")
        w.init_store(1, init1, "obj1_canon")
        live_pose = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0.8], dtype=np.float32)
        for fid in range(1, 10):
            for s in (0, 1):
                v_pass = True
                if veto_pct >= 100:
                    v_pass = False
                elif veto_pct > 0 and ((fid * 37 + s * 17) % 100) < veto_pct:
                    v_pass = False
                delta = {"mu": np.full((4, 3), float(fid * 10 + s), dtype=np.float32)}
                ok, _, _ = w.enqueue(
                    frame_id=fid, slot=s, kind="write",
                    evidence_digest=f"ev_{fid}_{s}", pose_snap=live_pose,
                    delta=delta, verifier_passed=v_pass, patch_ambiguous=False,
                    policy="verified" if veto_pct > 0 else "ordinary",
                )
                assert ok
            if fid % 2 == 0:
                w.drain()
        ocs = w.drain()
        aud = w.audit()
        w.close()
        return [(o.frame_id, o.slot, o.status, o.new_version) for o in ocs], aud

    for vp in (0, 35, 100):
        ser, aud_s = _run_writer(False, vp)
        off, aud_a = _run_writer(True, vp)
        assert ser == off, f"off_fg != serial at veto={vp}%"
        if vp == 0:
            assert sum(aud_a["commits"]) == 18 and sum(aud_a["vetoes"]) == 0
        elif vp == 35:
            assert sum(aud_a["commits"]) > 0 and sum(aud_a["vetoes"]) > 0
        else:
            assert sum(aud_a["commits"]) == 0 and sum(aud_a["vetoes"]) == 18


def test_writer_faults():
    pose = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0.8], dtype=np.float32)
    arr = np.zeros((4, 3), dtype=np.float32)

    # 1. Writable alias detection
    w1 = V5OrderedDurableWriter(1, async_mode=False)
    w1.init_store(0, {"mu": arr}, "obj0_canon")
    ok, rsn, _ = w1.enqueue(
        frame_id=1, slot=0, kind="write", evidence_digest="e1", pose_snap=pose,
        delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="ordinary",
        live_buffers={"mu": arr}, force_alias_check_raw={"mu": arr},
    )
    assert not ok and rsn == "writable_alias_detected" and w1.faulted
    w1.close()

    # 2. Delta digest mismatch
    w2 = V5OrderedDurableWriter(1, async_mode=False)
    w2.init_store(0, {"mu": arr}, "obj0_canon")
    w2.enqueue(
        frame_id=1, slot=0, kind="write", evidence_digest="e1", pose_snap=pose,
        delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="ordinary",
        override_delta_digest="deadbeef",
    )
    assert w2.faulted and "delta_digest_mismatch" in w2.fault_reason
    w2.close()

    # 3. Stale base version
    w3 = V5OrderedDurableWriter(1, async_mode=False)
    w3.init_store(0, {"mu": arr}, "obj0_canon")
    w3.enqueue(
        frame_id=1, slot=0, kind="write", evidence_digest="e1", pose_snap=pose,
        delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="ordinary",
        override_base_version=99,
    )
    assert w3.faulted and "stale_base_version" in w3.fault_reason
    w3.close()

    # 4. Ring overflow
    w4 = V5OrderedDurableWriter(1, ring_slots=2, async_mode=True)
    w4.init_store(0, {"mu": arr}, "obj0_canon")
    block_ev = threading.Event()
    def _blocker():
        block_ev.wait(timeout=2.0)
        return True, True, False
    w4.enqueue(frame_id=1, slot=0, kind="write", evidence_digest="e1", pose_snap=pose, delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="verified", verify_fn=_blocker)
    w4.enqueue(frame_id=2, slot=0, kind="write", evidence_digest="e2", pose_snap=pose, delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="ordinary")
    r3 = w4.enqueue(frame_id=3, slot=0, kind="write", evidence_digest="e3", pose_snap=pose, delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="ordinary")
    r4 = w4.enqueue(frame_id=4, slot=0, kind="write", evidence_digest="e4", pose_snap=pose, delta={"mu": arr}, verifier_passed=True, patch_ambiguous=False, policy="ordinary")
    block_ev.set()
    w4.close()
    assert ("ring_overflow" in (r3[1], r4[1])) and w4.faulted


def test_delayed_large_jump_guard_vs_lost_reloc():
    P_ord = np.eye(4, dtype=np.float64)
    P_jump = np.eye(4, dtype=np.float64)
    P_jump[0, 3] = 0.12  # 120 mm >= 80 mm

    # UNCERTAIN/TRACKING (is_lost=False): large delayed jump MUST stay reference_only
    d_unc = quarantine_delayed_result(
        kind="reloc", fid=10, submit_fid=8, P_ord_t=P_ord, P_cand_t=P_jump,
        transport_reason="ok", quarantine_enabled=False, is_lost=False,
    )
    assert d_unc.action == "reference_only" and d_unc.reason == "delayed_ge_80mm_or_90deg"

    # LOST + non-reloc (roma_pgo): MUST still stay reference_only
    d_rp = quarantine_delayed_result(
        kind="roma_pgo", fid=10, submit_fid=8, P_ord_t=P_ord, P_cand_t=P_jump,
        transport_reason="ok", quarantine_enabled=False, is_lost=True,
    )
    assert d_rp.action == "reference_only" and d_rp.reason == "delayed_ge_80mm_or_90deg"

    # LOST + reloc + quarantine_enabled=False: exempted & allowed (with valid SE(3) transport)
    P_t, _, ok_t, rsn = transport_se3_once(P_ord, P_ord, P_jump)
    assert ok_t and rsn == "ok" and np.isclose(np.linalg.det(P_t[:3, :3]), 1.0, atol=1e-6)
    d_lost = quarantine_delayed_result(
        kind="reloc", fid=10, submit_fid=8, P_ord_t=P_ord, P_cand_t=P_t,
        transport_reason=rsn, quarantine_enabled=False, is_lost=True,
    )
    assert d_lost.action == "apply" and d_lost.reason == "lost_reloc_exempt"

    # Explicit V5a quarantine_enabled=True still wins even when LOST + reloc
    d_v5a = quarantine_delayed_result(
        kind="reloc", fid=10, submit_fid=8, P_ord_t=P_ord, P_cand_t=P_t,
        transport_reason=rsn, quarantine_enabled=True, is_lost=True,
    )
    assert d_v5a.action == "quarantine_log_only" and d_v5a.reason == "v5a_quarantine_reloc"


def test_off_fg_empty_evidence_digest_with_depth_snap_commits():
    arr = np.zeros((4, 3), dtype=np.float32)
    dep = np.full((8, 8), 0.5, dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    pose_snap = pose
    w = V5OrderedDurableWriter(1, async_mode=False)
    w.init_store(0, {"mu": arr}, "obj0_canon")
    res_q = w.enqueue(
        frame_id=1, slot=0, kind="write",
        evidence_digest="",  # matches d3-cut3 off-FG digest computation
        pose_snap=pose_snap,
        delta={"mu": arr + 0.01},
        verifier_passed=True, patch_ambiguous=False,
        policy="ordinary",
        depth_snap=dep, pre_cloned_depth=True,
    )
    assert res_q[0] is True
    outcomes = w.drain()
    w.close()
    assert len(outcomes) == 1
    assert outcomes[0].status == "commit", f"unexpected outcome: {outcomes[0]}"
    assert w.commits[0] == 1 and w.vetoes[0] == 0
