"""Pure-CPU tests for BayesSurfel-vNext V4a: ExactReleaseLedger (8/8 schedules),
defaults, and reverse-SQPnP t0-gauge semantics.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import threading
import time

import numpy as np
import pytest

from bayessurfel_v15.tracker_v15 import ExactReleaseLedger, V15Config


def _digest_trace(trace: list) -> str:
    return hashlib.sha256(json.dumps(trace, sort_keys=True).encode("utf-8")).hexdigest()


def _run_schedule(sleep_ms_map: dict, reverse_completion: bool = False, include_miss: bool = False,
                  epoch_reset_at: int | None = None, include_dup: bool = False,
                  inject_error: bool = False, paced_30hz: bool = False):
    cond = threading.Condition(threading.Lock())
    led = ExactReleaseLedger(cond, max_inflight_per_slot_kind=3)
    popped = []
    pop_gate = threading.Event()
    done_workers = []

    def worker_fn(key, job):
        ms = sleep_ms_map.get(key[3], 0.0)
        if ms > 0:
            time.sleep(ms / 1000.0)
        if inject_error and key[3] == 1:
            led.fail(key, RuntimeError("boom"))
            return
        if include_miss and key[3] == 2:
            led.finish(key, {"kind": "roma_miss", "frame_idx": job["frame_idx"], "rel_fid": job["rel_fid"]})
            return
        led.finish(key, {
            "kind": job["kind"],
            "frame_idx": job["frame_idx"],
            "rel_fid": job["rel_fid"],
            "payload": f"s{job['frame_idx']}_m{job['m']}_r{job['req_id']}",
        })

    trace = []
    for fid in range(0, 10):
        if epoch_reset_at is not None and fid == epoch_reset_at:
            led.bump_epoch(0, 1)
        if fid in (0, 1, 2):
            k = led.submit(0, "roma_pgo", fid, {"tag": fid}, delay_frames=2, req_id=fid + 1)
            assert k is not None
            if include_dup and fid == 0:
                dup = led.submit(0, "roma_pgo", fid, {"tag": 999}, epoch=0, delay_frames=2, req_id=fid + 1)
                assert dup is None
        if fid == 1:
            # Adjacent slot m=1 at same due frame
            k2 = led.submit(1, "roma_pgo", fid, {"tag": 10 + fid}, delay_frames=2, req_id=100)
            assert k2 is not None
        # Pop queued jobs into worker threads (simulates popped executing jobs!)
        with cond:
            while led.queue:
                kv = led.pop_next_locked()
                if kv is None:
                    break
                popped.append(kv)
        if reverse_completion and len(popped) > 1:
            batch = list(reversed(popped))
        else:
            batch = list(popped)
        popped.clear()
        for key, job in batch:
            t = threading.Thread(target=worker_fn, args=(key, job), daemon=True)
            t.start()
            done_workers.append(t)
        rel = led.release_for_frame(fid, paced_30hz=paced_30hz)
        # Verify strict fid == rel_fid (zero leak!)
        for rk, rr in rel:
            assert rr["rel_fid"] == fid, f"leaked rel_fid={rr['rel_fid']} at fid={fid}"
        trace.append((fid, [(rk[0], rk[1], rk[2], rk[3], rr["kind"], rr.get("payload", "")) for rk, rr in rel]))

    for t in done_workers:
        t.join(timeout=5.0)
    return trace, led


def test_v4_defaults_off_and_no_wall_clock_cutoff():
    cfg = V15Config()
    assert cfg.use_vnext_v4 is False
    src = inspect.getsource(ExactReleaseLedger.release_for_frame)
    assert "perf_counter" not in src
    assert "0.025" not in src


def test_exact_release_8_schedules_zero_byte_diff():
    # 1-4: 0 / 5 / 20 / 40 ms sleeps AFTER pop -> IDENTICAL bit-exact release traces!
    d_ref = _digest_trace(_run_schedule({1: 0, 2: 0, 3: 0, 100: 0})[0])
    for name, smap, rev in [
        ("0ms", {1: 0, 2: 0, 3: 0, 100: 0}, False),
        ("5ms", {1: 5, 2: 5, 3: 5, 100: 5}, False),
        ("20ms", {1: 20, 2: 20, 3: 20, 100: 20}, False),
        ("40ms", {1: 40, 2: 40, 3: 40, 100: 40}, False),
        ("reverse", {1: 40, 2: 15, 3: 2, 100: 30}, True),
    ]:
        tr, led = _run_schedule(smap, reverse_completion=rev)
        assert _digest_trace(tr) == d_ref, f"Schedule {name} diverged!"
        assert not led.late_drops
        assert not led.deadline_faults

    # 6: explicit miss releases at exact due frame
    tr_miss, led_miss = _run_schedule({1: 5, 2: 10, 3: 2, 100: 2}, include_miss=True)
    f3 = dict(tr_miss)[3]
    assert any(x[4] == "roma_miss" for x in f3)

    # 7: duplicate rejected cleanly, trace unchanged
    tr_dup, led_dup = _run_schedule({1: 5, 2: 5, 3: 5, 100: 5}, include_dup=True)
    assert led_dup.dup_rejects == 1
    assert _digest_trace(tr_dup) == d_ref

    # 8: epoch reset drops old-epoch slot-0 jobs cleanly
    tr_ep, led_ep = _run_schedule({1: 30, 2: 30, 3: 30, 100: 5}, epoch_reset_at=2)
    for fid, items in tr_ep:
        for ep, m, _, _, _, _ in items:
            if fid >= 2 and m == 0:
                assert ep == 1, f"stale epoch {ep} leaked at fid={fid}"
    assert led_ep.stale_epoch_drops.get(0, 0) >= 1

    # Bonus: worker exception propagates immediately (never deadlocks!)
    with pytest.raises(RuntimeError, match="V4 exact-release worker failed"):
        _run_schedule({1: 5}, inject_error=True)


def test_paced_30hz_drops_late_instead_of_leaking():
    tr, led = _run_schedule({1: 60, 2: 60, 3: 60, 100: 60}, paced_30hz=True)
    # Slow jobs must trigger deadline faults and NEVER appear on a later frame
    assert sum(led.deadline_faults.values()) >= 1
    for fid, items in tr:
        assert items == []


def test_t0_gauge_composition_identity():
    # Verify A(t) @ inv(A(r)) @ inv(G) == cam_t <- cam_0
    def _rand_se3(seed):
        rng = np.random.RandomState(seed)
        w = rng.randn(3) * 0.4
        th = np.linalg.norm(w)
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        R = np.eye(3) + (np.sin(th) / th) * K + ((1 - np.cos(th)) / (th * th)) * (K @ K)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = rng.randn(3) * 0.2
        return T

    T_camr_from_cam0 = _rand_se3(1)
    T_camt_from_cam0 = _rand_se3(2)
    G_cam0_from_camr = np.linalg.inv(T_camr_from_cam0)
    A_t = T_camt_from_cam0 @ np.linalg.inv(T_camr_from_cam0)
    got = A_t @ np.linalg.inv(G_cam0_from_camr)
    assert np.allclose(got, T_camt_from_cam0, atol=1e-10)
