"""Copy-on-Write (CoW) transactional map staging manager (WP-5, §4.2).

Maintains immutable committed state C_v, provisional state P_t, and proposed mutation delta Delta_t
in a bounded 2-slot ring (<= 1 unverified transaction outstanding). Rejected, stale, or expired
deltas are discarded cleanly with zero rollback reconstruction and zero leakage into C_v.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch


MAX_RING_SLOTS = 2
MAX_OUTSTANDING_UNVERIFIED = 1


def hash_array_or_tensor(val: torch.Tensor | np.ndarray) -> str:
    """Deterministic SHA-256 digest of a tensor or NumPy array."""
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().contiguous().numpy()
    else:
        arr = np.ascontiguousarray(val)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _clone_value(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return v.detach().clone()
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, dict):
        return {k: _clone_value(x) for k, x in v.items()}
    return v


@dataclass
class StagedTransaction:
    tx_id: int
    base_version: int
    canonical_gauge_id: str
    evidence_digest: str
    verified_pose_hash: str
    created_frame: int
    ttl_frames: int
    verifier_passed: bool
    patch_ambiguous: bool
    delta: dict[str, Any] = field(default_factory=dict)
    status: str = "STAGED"  # STAGED | COMMITTED | DISCARDED
    reject_reason: str | None = None


class MapTransactionManager:
    """Bounded CoW transaction manager guaranteeing atomic commit or zero-leakage discard."""

    def __init__(
        self,
        initial_state: Mapping[str, Any],
        canonical_gauge_id: str = "obj0_canon",
        *,
        max_ring_slots: int = MAX_RING_SLOTS,
        max_outstanding: int = MAX_OUTSTANDING_UNVERIFIED,
    ) -> None:
        if max_ring_slots < 1 or max_ring_slots > MAX_RING_SLOTS:
            raise ValueError(f"max_ring_slots must be in [1, {MAX_RING_SLOTS}], got {max_ring_slots}")
        if max_outstanding < 1 or max_outstanding > MAX_OUTSTANDING_UNVERIFIED:
            raise ValueError(f"max_outstanding must be in [1, {MAX_OUTSTANDING_UNVERIFIED}], got {max_outstanding}")

        self.canonical_gauge_id = str(canonical_gauge_id)
        self.max_ring_slots = int(max_ring_slots)
        self.max_outstanding = int(max_outstanding)
        self._committed_version: int = 0
        self._committed_state: dict[str, Any] = {k: _clone_value(v) for k, v in initial_state.items()}
        self._provisional_state: dict[str, Any] = {}
        self._ring: list[StagedTransaction] = []
        self._next_tx_id: int = 1
        self._active_tx_ids: set[int] = set()

        # Auditable counters
        self.committed_count: int = 0
        self.discarded_count: int = 0
        self.reject_reasons: dict[str, int] = {}

    @property
    def current_version(self) -> int:
        return self._committed_version

    @property
    def outstanding_count(self) -> int:
        return sum(1 for tx in self._ring if tx.status == "STAGED")

    def read_committed(self) -> dict[str, Any]:
        """Return isolated read-only copy of immutable committed state C_v."""
        return {k: _clone_value(v) for k, v in self._committed_state.items()}

    def _record_discard(self, tx: StagedTransaction, reason: str) -> None:
        tx.status = "DISCARDED"
        tx.reject_reason = reason
        tx.delta.clear()
        self._active_tx_ids.discard(tx.tx_id)
        self._provisional_state.clear()
        self.discarded_count += 1
        self.reject_reasons[reason] = self.reject_reasons.get(reason, 0) + 1

    def stage(
        self,
        *,
        base_version: int,
        canonical_gauge_id: str,
        evidence_digest: str,
        verified_pose: torch.Tensor | np.ndarray,
        delta: Mapping[str, Any],
        frame_id: int,
        ttl_frames: int = 2,
        verifier_passed: bool = True,
        patch_ambiguous: bool = False,
        allow_evict_expired: bool = True,
    ) -> tuple[StagedTransaction | None, str | None]:
        """Stage a CoW mutation delta Delta_t into bounded 2-slot ring (never mutates C_v)."""
        if allow_evict_expired:
            for old in list(self._ring):
                if old.status == "STAGED" and (int(frame_id) - old.created_frame) > old.ttl_frames:
                    self._record_discard(old, "expired")

        # Enforce <= 1 outstanding unverified transaction
        if self.outstanding_count >= self.max_outstanding:
            self.reject_reasons["outstanding_limit"] = self.reject_reasons.get("outstanding_limit", 0) + 1
            self.discarded_count += 1
            return None, "outstanding_limit"

        # Enforce bounded 2-slot ring
        if len(self._ring) >= self.max_ring_slots:
            # Reclaim oldest non-staged slot only; refuse if ring has no free slot
            reclaimed = False
            for idx, old in enumerate(self._ring):
                if old.status != "STAGED":
                    self._ring.pop(idx)
                    reclaimed = True
                    break
            if not reclaimed:
                self.reject_reasons["ring_overflow"] = self.reject_reasons.get("ring_overflow", 0) + 1
                self.discarded_count += 1
                return None, "ring_overflow"

        tx = StagedTransaction(
            tx_id=self._next_tx_id,
            base_version=int(base_version),
            canonical_gauge_id=str(canonical_gauge_id),
            evidence_digest=str(evidence_digest),
            verified_pose_hash=hash_array_or_tensor(verified_pose),
            created_frame=int(frame_id),
            ttl_frames=int(ttl_frames),
            verifier_passed=bool(verifier_passed),
            patch_ambiguous=bool(patch_ambiguous),
            delta={k: _clone_value(v) for k, v in delta.items()},
        )
        self._next_tx_id += 1
        self._ring.append(tx)
        self._active_tx_ids.add(tx.tx_id)
        # Update provisional P_t (completely disjoint from C_v!)
        self._provisional_state = {k: _clone_value(v) for k, v in self._committed_state.items()}
        for k, v in tx.delta.items():
            self._provisional_state[k] = _clone_value(v)
        return tx, None

    def commit(
        self,
        tx: StagedTransaction,
        *,
        current_frame: int,
        expected_evidence_digest: str,
        final_pose: torch.Tensor | np.ndarray,
    ) -> tuple[bool, str]:
        """Atomically commit Delta_t if and only if ALL hard commit predicates pass."""
        if tx.status != "STAGED" or tx.tx_id not in self._active_tx_ids:
            self.reject_reasons["double_commit"] = self.reject_reasons.get("double_commit", 0) + 1
            return False, "double_commit"

        if (int(current_frame) - tx.created_frame) > tx.ttl_frames:
            self._record_discard(tx, "expired")
            return False, "expired"

        if tx.base_version != self._committed_version:
            self._record_discard(tx, "stale_base_version")
            return False, "stale_base_version"

        if tx.canonical_gauge_id != self.canonical_gauge_id:
            self._record_discard(tx, "gauge_mismatch")
            return False, "gauge_mismatch"

        if tx.evidence_digest != str(expected_evidence_digest):
            self._record_discard(tx, "evidence_digest_mismatch")
            return False, "evidence_digest_mismatch"

        if tx.verified_pose_hash != hash_array_or_tensor(final_pose):
            self._record_discard(tx, "pose_mismatch")
            return False, "pose_mismatch"

        if tx.patch_ambiguous:
            self._record_discard(tx, "ambiguous_patch_freeze")
            return False, "ambiguous_patch_freeze"

        if not tx.verifier_passed:
            self._record_discard(tx, "verifier_predicate_fail")
            return False, "verifier_predicate_fail"

        # Verify delta keys match committed schema (reject partial/corrupt malformed delta)
        if not tx.delta or any(k not in self._committed_state for k in tx.delta):
            self._record_discard(tx, "partial_or_invalid_delta")
            return False, "partial_or_invalid_delta"

        # Atomic swap: copy-on-write into new committed snapshot C_{v+1}
        next_state = {k: _clone_value(v) for k, v in self._committed_state.items()}
        for k, v in tx.delta.items():
            next_state[k] = _clone_value(v)
        self._committed_state = next_state
        self._committed_version += 1
        tx.status = "COMMITTED"
        tx.delta.clear()
        self._active_tx_ids.discard(tx.tx_id)
        self._provisional_state.clear()
        self.committed_count += 1
        return True, "committed"

    def discard(self, tx: StagedTransaction, reason: str = "explicit_discard") -> None:
        if tx.status == "STAGED":
            self._record_discard(tx, reason)

    def stats(self) -> dict[str, Any]:
        return {
            "version": self._committed_version,
            "committed_count": self.committed_count,
            "discarded_count": self.discarded_count,
            "outstanding": self.outstanding_count,
            "reject_reasons": dict(self.reject_reasons),
        }
