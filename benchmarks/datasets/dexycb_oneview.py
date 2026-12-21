"""DexYCB S1 single-camera (836212060125) adapter with strict zero-GT-leakage API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CAM_SERIAL = "836212060125"


class DexYCBOneViewSequence:
    """Single-camera causal/eval adapter for DexYCB sequences."""

    def __init__(self, seq_cam_dir: str | Path, K: np.ndarray, *, load_images: bool = True) -> None:
        self.seq_cam_dir = Path(seq_cam_dir)
        self.K = np.asarray(K, dtype=np.float32).reshape(3, 3)
        self._load_images = load_images
        self.color_files = sorted(self.seq_cam_dir.glob("color_*.jpg"))
        self.num_frames = len(self.color_files)

    def get_frame_causal(self, idx: int) -> dict[str, Any]:
        """Causal observation ONLY (rgb, depth_m, K, frame_id) — zero GT pose or per-frame GT mask."""
        import cv2
        cp = self.color_files[idx]
        stem_idx = cp.stem.split("_")[-1]
        dp = self.seq_cam_dir / f"aligned_depth_to_color_{stem_idx}.png"
        rgb = cv2.cvtColor(cv2.imread(str(cp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if self._load_images and cp.is_file() else None
        raw_d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if self._load_images and dp.is_file() else None
        depth_m = (raw_d.astype(np.float32) / 1000.0) if raw_d is not None else None
        return {"frame_id": idx, "rgb": rgb, "depth_m": depth_m, "K": self.K.copy()}

    def get_gt_eval_only(self, idx: int) -> dict[str, Any]:
        """Evaluation-only labels.npz reader (never called during causal tracking!)."""
        cp = self.color_files[idx]
        stem_idx = cp.stem.split("_")[-1]
        lp = self.seq_cam_dir / f"labels_{stem_idx}.npz"
        if not lp.is_file():
            return {}
        z = np.load(str(lp), allow_pickle=False)
        return {k: z[k] for k in z.files}
