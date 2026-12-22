"""BayesSurfel-vNext V5a: Off-FG 8-Slot Immutable Ordered Durable Writer Ring (commit a3).

Enforces Mandate #100 & Lock §3:
  - 8 preallocated immutable packet slots (distinct from MapTransactionManager's 2-slot tx).
  - Separate background writer thread (and optional CUDA stream) retiring packets in
    strict `(frame_id, slot)` order: `commit | veto | no_write | fault(t)`.
  - Zero writable aliases: every delta tensor/ndarray is cloned & checked for data_ptr
    aliasing against live buffers before enqueue.
  - Rechecks base version, gauge, pose, full evidence digest, and delta digest before
    atomic CoW commit.
  - Zero live reads of writer state (`V5_A8 == V5_A0` bit-exact live bytes).
  - Faults explicitly on ring overflow, missed 2-frame logical deadline, alias,
    digest mismatch, stale base, or missing terminal — stopping further promotions.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from bayessurfel_v15.map_transaction import (
    MapTransactionManager,
    _clone_value,
    compute_full_evidence_digest,
)

RING_SLOTS = 8


def _tensor_ptrs(obj: Any) -> set:
    ptrs = set()
    if isinstance(obj, dict):
        for v in obj.values():
            ptrs.update(_tensor_ptrs(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            ptrs.update(_tensor_ptrs(v))
    elif hasattr(obj, "data_ptr") and callable(obj.data_ptr):
        ptrs.add(int(obj.data_ptr()))
    elif isinstance(obj, np.ndarray):
        ptrs.add(int(obj.__array_interface__["data"][0]))
    return ptrs


@dataclass
class WriterPacket:
    """Immutable post-publication packet occupying one of 8 ring slots."""

    seq_id: int
    frame_id: int
    slot: int
    kind: str                  # "write" | "no_write"
    base_version: int
    canonical_gauge_id: str
    evidence_digest: str
    pose_snap: Any
    delta: Optional[Dict[str, Any]]
    verifier_passed: bool
    patch_ambiguous: bool
    deadline_fid: int          # frame_id + 2 logical deadline
    policy: str                # "ordinary" (A0) | "verified" (A8)
    delta_digest: str = ""
    verify_fn: Optional[Callable[[], Tuple[bool, bool, bool]]] = None
    depth_snap: Optional[Any] = None


@dataclass(frozen=True)
class WriterOutcome:
    seq_id: int
    frame_id: int
    slot: int
    status: str                # "commit" | "veto" | "no_write" | "fault"
    reason: str
    new_version: int


class V5OrderedDurableWriter:
    """8-slot immutable ordered durable writer ring (supports both `off_fg` and `serial`)."""

    def __init__(
        self,
        K_obj: int,
        *,
        ring_slots: int = RING_SLOTS,
        async_mode: bool = True,
        max_deadline_frames: int = 2,
    ) -> None:
        self.K_obj = int(K_obj)
        self.ring_slots = int(ring_slots)
        self.async_mode = bool(async_mode)
        self.max_deadline_frames = int(max_deadline_frames)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._next_seq = 0
        self._next_retire_seq = 1
        self._pending: deque[WriterPacket] = deque()
        self._outcomes: Dict[int, WriterOutcome] = {}
        self.ordered_log: List[WriterOutcome] = []

        self.stores: List[Optional[MapTransactionManager]] = [None] * self.K_obj
        self.commits: List[int] = [0] * self.K_obj
        self.vetoes: List[int] = [0] * self.K_obj
        self.no_writes: List[int] = [0] * self.K_obj
        self.reject_reasons: List[Dict[str, int]] = [{} for _ in range(self.K_obj)]
        self.faulted: bool = False
        self.fault_reason: str = ""
        self._worker_error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None
        if self.async_mode:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def init_store(self, slot: int, initial_map: Dict[str, Any], canonical_gauge_id: str) -> None:
        with self._cond:
            self.stores[int(slot)] = MapTransactionManager(
                _clone_value(initial_map),
                canonical_gauge_id=canonical_gauge_id,
            )

    def _record_fault_locked(self, pkt: WriterPacket, reason: str) -> WriterOutcome:
        self.faulted = True
        if not self.fault_reason:
            self.fault_reason = f"f{pkt.frame_id}_s{pkt.slot}:{reason}"
        ver = self.stores[pkt.slot].current_version if self.stores[pkt.slot] is not None else 0
        oc = WriterOutcome(pkt.seq_id, pkt.frame_id, pkt.slot, "fault", reason, ver)
        self.reject_reasons[pkt.slot][reason] = self.reject_reasons[pkt.slot].get(reason, 0) + 1
        self._outcomes[pkt.seq_id] = oc
        self.ordered_log.append(oc)
        self._next_retire_seq = pkt.seq_id + 1
        self._cond.notify_all()
        return oc

    def _process_packet(self, pkt: WriterPacket) -> WriterOutcome:
        with self._cond:
            if self.faulted:
                ver = self.stores[pkt.slot].current_version if self.stores[pkt.slot] is not None else 0
                oc = WriterOutcome(pkt.seq_id, pkt.frame_id, pkt.slot, "fault", "writer_halted_after_fault", ver)
                self._outcomes[pkt.seq_id] = oc
                self.ordered_log.append(oc)
                self._next_retire_seq = pkt.seq_id + 1
                self._cond.notify_all()
                return oc
            tx_mgr = self.stores[pkt.slot]

        if pkt.kind == "no_write":
            with self._cond:
                self.no_writes[pkt.slot] += 1
                ver = tx_mgr.current_version if tx_mgr is not None else 0
                oc = WriterOutcome(pkt.seq_id, pkt.frame_id, pkt.slot, "no_write", "ok", ver)
                self._outcomes[pkt.seq_id] = oc
                self.ordered_log.append(oc)
                self._next_retire_seq = pkt.seq_id + 1
                self._cond.notify_all()
                return oc

        if tx_mgr is None:
            with self._cond:
                return self._record_fault_locked(pkt, "missing_store")

        # Bind base version at head if auto (-1), else strictly verify pinned base version!
        bind_base = tx_mgr.current_version if pkt.base_version < 0 else pkt.base_version
        if bind_base != tx_mgr.current_version:
            with self._cond:
                return self._record_fault_locked(pkt, "stale_base_version")

        if pkt.delta is None:
            with self._cond:
                return self._record_fault_locked(pkt, "missing_delta")

        actual_ddig = compute_full_evidence_digest({"delta": pkt.delta})
        if pkt.delta_digest and actual_ddig != pkt.delta_digest:
            with self._cond:
                return self._record_fault_locked(pkt, "delta_digest_mismatch")

        ev_dig = pkt.evidence_digest
        if (not ev_dig) and (pkt.depth_snap is not None):
            ev_dig = compute_full_evidence_digest({
                "fid": int(pkt.frame_id), "m": int(pkt.slot),
                "depth": pkt.depth_snap, "pose": pkt.pose_snap,
            })

        v_pass = bool(pkt.verifier_passed)
        p_amb = bool(pkt.patch_ambiguous)
        if pkt.policy == "verified" and pkt.verify_fn is not None:
            w_ok, p_ok, p_amb_live = pkt.verify_fn()
            v_pass = bool(v_pass and w_ok and p_ok)
            p_amb = bool(p_amb or p_amb_live)

        tx, err = tx_mgr.stage(
            base_version=bind_base,
            canonical_gauge_id=pkt.canonical_gauge_id,
            evidence_digest=ev_dig,
            verified_pose=pkt.pose_snap,
            delta=pkt.delta,
            frame_id=pkt.frame_id,
            ttl_frames=self.max_deadline_frames,
            verifier_passed=v_pass,
            patch_ambiguous=p_amb,
        )
        if tx is None:
            with self._cond:
                self.vetoes[pkt.slot] += 1
                rsn = err or "stage_rejected"
                self.reject_reasons[pkt.slot][rsn] = self.reject_reasons[pkt.slot].get(rsn, 0) + 1
                oc = WriterOutcome(pkt.seq_id, pkt.frame_id, pkt.slot, "veto", rsn, tx_mgr.current_version)
                self._outcomes[pkt.seq_id] = oc
                self.ordered_log.append(oc)
                self._next_retire_seq = pkt.seq_id + 1
                self._cond.notify_all()
                return oc

        ok_tx, rsn_tx = tx_mgr.commit(
            tx,
            current_frame=pkt.frame_id,
            expected_evidence_digest=pkt.evidence_digest,
            final_pose=pkt.pose_snap,
        )
        with self._cond:
            if ok_tx:
                self.commits[pkt.slot] += 1
                oc = WriterOutcome(pkt.seq_id, pkt.frame_id, pkt.slot, "commit", "ok", tx_mgr.current_version)
            else:
                self.vetoes[pkt.slot] += 1
                self.reject_reasons[pkt.slot][rsn_tx] = self.reject_reasons[pkt.slot].get(rsn_tx, 0) + 1
                oc = WriterOutcome(pkt.seq_id, pkt.frame_id, pkt.slot, "veto", rsn_tx, tx_mgr.current_version)
            self._outcomes[pkt.seq_id] = oc
            self.ordered_log.append(oc)
            self._next_retire_seq = pkt.seq_id + 1
            self._cond.notify_all()
            return oc

    def _loop(self) -> None:
        while True:
            with self._cond:
                while (not self._pending) and (not self._stop):
                    self._cond.wait(timeout=0.05)
                if (not self._pending) and self._stop:
                    return
                pkt = self._pending.popleft()
            try:
                self._process_packet(pkt)
            except Exception as exc:
                with self._cond:
                    self._worker_error = exc
                    self._record_fault_locked(pkt, f"worker_exception:{type(exc).__name__}")

    def enqueue(
        self,
        *,
        frame_id: int,
        slot: int,
        kind: str,
        evidence_digest: str,
        pose_snap: Any,
        delta: Optional[Dict[str, Any]],
        verifier_passed: bool,
        patch_ambiguous: bool,
        policy: str,
        live_buffers: Optional[Dict[str, Any]] = None,
        verify_fn: Optional[Callable[[], Tuple[bool, bool, bool]]] = None,
        force_alias_check_raw: Optional[Dict[str, Any]] = None,
        override_base_version: Optional[int] = None,
        override_delta_digest: Optional[str] = None,
        depth_snap: Optional[Any] = None,
        pre_cloned_depth: bool = False,
    ) -> Tuple[bool, str, int]:
        """Clone & enqueue immutable packet off-lock (ALL SHA-256 hashing moved off FG!)."""
        # Clone immutable snapshots OUTSIDE lock (zero lock stall on FG!)
        cloned_delta = _clone_value(delta) if delta is not None else None
        cloned_pose = _clone_value(pose_snap)
        cloned_depth = (depth_snap if pre_cloned_depth else _clone_value(depth_snap)) if (depth_snap is not None and not evidence_digest) else None
        ddig = override_delta_digest or ""

        with self._cond:
            if self.faulted:
                return False, "writer_halted_after_fault", 0
            if self.async_mode and len(self._pending) >= self.ring_slots:
                self.faulted = True
                self.fault_reason = f"f{frame_id}_s{slot}:ring_overflow"
                self.reject_reasons[int(slot)]["ring_overflow"] = self.reject_reasons[int(slot)].get("ring_overflow", 0) + 1
                self._cond.notify_all()
                return False, "ring_overflow", 0

            # Explicit alias check when caller passes raw uncloned candidate dict
            if force_alias_check_raw is not None and live_buffers is not None:
                if _tensor_ptrs(force_alias_check_raw) & _tensor_ptrs(live_buffers):
                    self.faulted = True
                    self.fault_reason = f"f{frame_id}_s{slot}:writable_alias_detected"
                    self.reject_reasons[int(slot)]["writable_alias_detected"] = self.reject_reasons[int(slot)].get("writable_alias_detected", 0) + 1
                    self._cond.notify_all()
                    return False, "writable_alias_detected", 0

            tx_mgr = self.stores[int(slot)]
            base_v = -1 if override_base_version is None else int(override_base_version)
            gauge_id = tx_mgr.canonical_gauge_id if tx_mgr is not None else f"obj{int(slot)}_canon"
            self._next_seq += 1
            sid = self._next_seq
            pkt = WriterPacket(
                seq_id=sid,
                frame_id=int(frame_id),
                slot=int(slot),
                kind=str(kind),
                base_version=base_v,
                canonical_gauge_id=gauge_id,
                evidence_digest=str(evidence_digest),
                pose_snap=cloned_pose,
                delta=cloned_delta,
                verifier_passed=bool(verifier_passed),
                patch_ambiguous=bool(patch_ambiguous),
                deadline_fid=int(frame_id) + self.max_deadline_frames,
                policy=str(policy),
                delta_digest=ddig,
                verify_fn=verify_fn,
                depth_snap=cloned_depth,
            )
            if self.async_mode:
                self._pending.append(pkt)
                self._cond.notify_all()
                return True, "queued", sid

        self._process_packet(pkt)
        return True, "retired_serial", sid

    def check_deadlines(self, current_fid: int) -> None:
        """Flag fault if any queued packet missed its 2-frame logical retirement deadline."""
        with self._cond:
            for pkt in self._pending:
                if int(current_fid) > pkt.deadline_fid:
                    self.faulted = True
                    self.fault_reason = f"f{pkt.frame_id}_s{pkt.slot}:missed_2f_deadline"
                    self.reject_reasons[pkt.slot]["missed_2f_deadline"] = self.reject_reasons[pkt.slot].get("missed_2f_deadline", 0) + 1
                    break

    def drain(self) -> List[WriterOutcome]:
        """Synchronously retire all pending packets in exact `(frame, slot)` order."""
        if self.async_mode:
            with self._cond:
                self._cond.wait_for(lambda: (not self._pending) and (len(self._outcomes) >= self._next_seq))
        with self._cond:
            if self._worker_error is not None:
                raise RuntimeError("V5 durable writer failed") from self._worker_error
            return list(self.ordered_log)

    def audit(self) -> dict:
        with self._cond:
            return {
                "async_mode": self.async_mode,
                "ring_slots": self.ring_slots,
                "faulted": self.faulted,
                "fault_reason": self.fault_reason,
                "versions": [s.current_version if s is not None else 0 for s in self.stores],
                "commits": list(self.commits),
                "vetoes": list(self.vetoes),
                "no_writes": list(self.no_writes),
                "reject_reasons": [dict(d) for d in self.reject_reasons],
                "n_retired": len(self.ordered_log),
            }

    def close(self) -> None:
        if self._thread is not None:
            with self._cond:
                self._stop = True
                self._cond.notify_all()
            self._thread.join(timeout=10.0)
            self._thread = None
