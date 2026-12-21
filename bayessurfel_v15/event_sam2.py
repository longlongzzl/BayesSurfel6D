"""BayesSurfel-v15: Event-Driven 100%-GPU Batched SAM2.1-Tiny @ 512x512 Manager.

Replaces legacy serial `OnlineMultiObjSAM2Tracker` (16-124 ms) with `FastBatchedSAM2V15` (5.5-7.4 ms!):
  - Runs ALL active K objects in ONE batched GPU forward pass (`B = K`) -> 16.7x faster at K=7!
  - Zero-copy GPU interface (`maybe_trigger_gpu`) takes on-device `rgb_f` + `depth_t` directly from
    `BayesSurfelV15Tracker` and returns on-device `(K, H, W)` uint8 masks + GPU bboxes (ZERO CPU mask copies!).
  - Supports BOTH:
      1. `sync_inline=True`: zero-lag inline execution for honest 100%-compute-included benchmarking.
      2. `sync_inline=False`: dedicated background CUDA stream for zero-blocking live camera streaming.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from .stream_handoff import acquire, publish_masks, read_masks, seal

from bayessurfel_v15.depth_bounds import DEFAULT_DEPTH_BOUNDS, DepthBounds
from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15


class EventDrivenSAM2Manager:
    def __init__(
        self,
        K_obj: int,
        H: int,
        W: int,
        device: str = "cuda",
        sam_model=None,
        image_size: int = 512,
        heartbeat_stride: int = 4,
        occ_stride: int = 3,
        max_mask_age: int = 2,
    ) -> None:
        self.K_obj = int(K_obj)
        self.H, self.W = int(H), int(W)
        self.device = device
        self.heartbeat_stride = int(heartbeat_stride)
        self.occ_stride = int(occ_stride)
        self.max_mask_age = int(max_mask_age)

        self.sam = FastBatchedSAM2V15(
            K_obj=K_obj, H=H, W=W, image_size=image_size, device=device, model=sam_model,
        )
        self.stream = torch.cuda.Stream(device=device)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._pending_job: Optional[dict] = None
        self._busy = False

        # Latest completed on-device masks & metadata
        self._latest_masks_gpu = torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.uint8)
        self._snapshot_ready = torch.cuda.current_stream(device).record_event()
        self._worker_error = None
        self._latest_meta: List[Tuple[int, int, int, int, int]] = [(0, 0, 0, 0, 0)] * self.K_obj
        self._latest_frame: List[int] = [-999] * self.K_obj
        self._last_trigger_frame: int = -999
        self._inited: List[bool] = [False] * self.K_obj
        self._depth_bounds: DepthBounds = DEFAULT_DEPTH_BOUNDS

        # Telemetry
        self.n_calls: int = 0
        self.n_obj_evals: int = 0
        self.total_worker_ms: float = 0.0
        self.worker_ms_hist: List[float] = []

        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def set_depth_bounds(self, bounds: Optional[DepthBounds]) -> None:
        with self._lock:
            self._depth_bounds = bounds if bounds is not None else DEFAULT_DEPTH_BOUNDS

    def init_object_from_mask(
        self,
        m: int,
        rgb: Union[np.ndarray, torch.Tensor],
        mask_u8: np.ndarray,
        frame_id: int = 0,
        depth_m: Optional[np.ndarray] = None,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> np.ndarray:
        self._wait_idle()
        db = depth_bounds if depth_bounds is not None else self._depth_bounds
        with torch.cuda.stream(self.stream):
            out = self.sam.init_object_from_mask(m, rgb, mask_u8, frame_id=frame_id, depth_m=depth_m, depth_bounds=db)
        self.stream.synchronize()
        with self._lock:
            self._inited[m] = bool(self.sam.inited[m])
            if self._inited[m]:
                self._latest_masks_gpu[m].copy_(torch.from_numpy(out).to(self.device))
                self._latest_frame[m] = frame_id
                self._snapshot_ready = torch.cuda.current_stream(self.device).record_event()
                self._last_trigger_frame = max(self._last_trigger_frame, frame_id)
        return out

    def init_objects_from_masks(
        self,
        entries: Dict[int, np.ndarray],
        rgb: Union[np.ndarray, torch.Tensor],
        frame_id: int = 0,
        depth_m: Optional[np.ndarray] = None,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> Dict[int, np.ndarray]:
        self._wait_idle()
        db = depth_bounds if depth_bounds is not None else self._depth_bounds
        with torch.cuda.stream(self.stream):
            outs = self.sam.init_objects_from_masks(entries, rgb, frame_id=frame_id, depth_m=depth_m, depth_bounds=db)
        self.stream.synchronize()
        with self._lock:
            for m, mk in outs.items():
                self._inited[m] = bool(self.sam.inited[m])
                if self._inited[m]:
                    self._latest_masks_gpu[m].copy_(torch.from_numpy(mk).to(self.device))
                    self._latest_frame[m] = frame_id
            self._snapshot_ready = torch.cuda.current_stream(self.device).record_event()
            self._last_trigger_frame = max(self._last_trigger_frame, frame_id)
        return outs

    def init_object_from_bbox(
        self,
        m: int,
        rgb: Union[np.ndarray, torch.Tensor],
        bbox_xyxy: Tuple[float, float, float, float],
        frame_id: int = 0,
        depth_m: Optional[np.ndarray] = None,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> np.ndarray:
        self._wait_idle()
        db = depth_bounds if depth_bounds is not None else self._depth_bounds
        with torch.cuda.stream(self.stream):
            out = self.sam.init_object_from_bbox(m, rgb, bbox_xyxy, frame_id=frame_id, depth_m=depth_m, depth_bounds=db)
        self.stream.synchronize()
        with self._lock:
            self._inited[m] = bool(self.sam.inited[m])
            if self._inited[m]:
                self._latest_masks_gpu[m].copy_(torch.from_numpy(out).to(self.device))
                self._latest_frame[m] = frame_id
                self._snapshot_ready = torch.cuda.current_stream(self.device).record_event()
                self._last_trigger_frame = max(self._last_trigger_frame, frame_id)
        return out

    def is_busy(self) -> bool:
        with self._lock:
            return bool(self._busy or self._pending_job is not None)

    def _wait_idle(self) -> None:
        with self._cond:
            while self._busy or self._pending_job is not None:
                self._cond.wait(timeout=0.05)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while (self._pending_job is None) and (not self._stop):
                    self._cond.wait(timeout=0.1)
                if self._stop:
                    return
                job = self._pending_job
                self._pending_job = None
                self._busy = True

            t0 = time.perf_counter()
            try:
                with torch.cuda.stream(self.stream):
                    acquire(job,self.stream)
                    masks_gpu, active, meta_map = self.sam.track_batch_gpu(
                        job["rgb"], depth_t=job["depth_t"], frame_id=job["frame_id"], obj_ids=job["obj_ids"],
                        depth_bounds=job.get("depth_bounds"),
                    )
                self.stream.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                with self._cond, torch.cuda.stream(self.stream):
                    publish_masks(self, masks_gpu, active, meta_map, job["frame_id"])
                    self.n_calls += 1
                    self.n_obj_evals += len(active)
                    self.total_worker_ms += ms
                    self.worker_ms_hist.append(ms)
            except Exception as e:
                with self._lock:
                    self._worker_error = e
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()

    def maybe_trigger_gpu(
        self,
        frame_id: int,
        rgb_t: torch.Tensor,
        depth_t: Optional[torch.Tensor],
        obj_health: List[dict],
        sync_inline: bool = False,
        explicit_obj_ids: Optional[List[int]] = None,
        depth_bounds: Optional[DepthBounds] = None,
    ) -> Tuple[List[int], Optional[torch.Tensor], Dict[int, Tuple[int, int, int, int, int]]]:
        """Adaptive cadence / scheduler-driven batched GPU SAM2 trigger.

        When `explicit_obj_ids` is supplied by `DynamicMultiObjectScheduler`, runs ONE shared image
        encoder pass and decodes strictly the selected subset of objects. Otherwise falls back to
        the legacy uniform adaptive stride across all active objects.
        """
        with self._lock:
            if (not sync_inline) and (self._busy or self._pending_job is not None):
                return [], None, {}
            active_all = [m for m in range(self.K_obj) if self._inited[m]]
            if not active_all:
                return [], None, {}

            if explicit_obj_ids is not None:
                target_ids = [m for m in explicit_obj_ids if self._inited[m]]
                if not target_ids:
                    return [], None, {}
            else:
                age = frame_id - self._last_trigger_frame
                any_urgent = False
                for m in active_all:
                    h = obj_health[m]
                    st = h.get("state", "LOCKED")
                    if (
                        st in ("LOST", "UNCERTAIN")
                        or h.get("occ_ratio", 0.0) > 0.18
                        or h.get("inlier_ratio", 1.0) < 0.50
                    ):
                        any_urgent = True
                        break

                req_stride = self.occ_stride if any_urgent else self.heartbeat_stride
                if req_stride <= 0 or age < req_stride:
                    return [], None, {}
                target_ids = active_all

            self._last_trigger_frame = frame_id
            if not sync_inline:
                db = depth_bounds if depth_bounds is not None else self._depth_bounds
                self._pending_job = seal({
                    "frame_id": int(frame_id),
                    "rgb": rgb_t.clone(),
                    "depth_t": (depth_t.clone() if depth_t is not None else None),
                    "obj_ids": target_ids,
                    "depth_bounds": db,
                }, self.device)
                self._cond.notify()
                return target_ids, None, {}

        # Inline synchronous execution on current stream (zero extra stream-sync overhead!)
        t0 = time.perf_counter()
        db = depth_bounds if depth_bounds is not None else self._depth_bounds
        masks_gpu, active, meta_map = self.sam.track_batch_gpu(
            rgb_t, depth_t=depth_t, frame_id=int(frame_id), obj_ids=target_ids, depth_bounds=db,
        )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            for m in active:
                self._latest_masks_gpu[m].copy_(masks_gpu[m])
                self._latest_meta[m] = meta_map[m]
                self._latest_frame[m] = int(frame_id)
            self.n_calls += 1
            self.n_obj_evals += len(active)
            self.total_worker_ms += ms
            self.worker_ms_hist.append(ms)
        return active, masks_gpu, meta_map

    def poll_masks_gpu(
        self, frame_id: int
    ) -> Tuple[Optional[torch.Tensor], Dict[int, Tuple[int, int, int, int, int]], Dict[int, int]]:
        """Non-blocking poll returning recent on-device masks (age <= max_mask_age), GPU metadata, and source frame IDs."""
        meta_out: Dict[int, Tuple[int, int, int, int, int]] = {}
        src_frame_out: Dict[int, int] = {}
        with self._lock:
            if self._worker_error is not None:
                raise RuntimeError("SAM worker failed") from self._worker_error
            for m in range(self.K_obj):
                if self._inited[m] and (frame_id - self._latest_frame[m]) <= self.max_mask_age:
                    meta_out[m] = self._latest_meta[m]
                    src_frame_out[m] = int(self._latest_frame[m])
            if not meta_out:
                return None, {}, {}
            return read_masks(self), meta_out, src_frame_out

    def stats(self) -> dict:
        with self._lock:
            h = self.worker_ms_hist
            return {
                "sam_calls": self.n_calls,
                "sam_obj_evals": self.n_obj_evals,
                "sam_worker_mean_ms": round(float(np.mean(h)), 2) if h else 0.0,
                "sam_worker_p95_ms": round(float(np.percentile(h, 95)), 2) if h else 0.0,
            }

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._worker.join(timeout=15.0)
        if self._worker.is_alive():
            raise RuntimeError("SAM worker failed to terminate")
        if self._worker_error is not None:
            raise RuntimeError("SAM worker failed") from self._worker_error
