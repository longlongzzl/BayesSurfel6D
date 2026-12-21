"""WP-6 unit tests: official EOAT parity math, HOPE cm->m extrinsics, DexYCB & P2P zero-GT-leakage."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.baselines.point2pose_causal import validate_causal_mode
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, hope_pose_cm_to_m
from benchmarks.eval_eoat_official_parity import run_fixtures, vocap_official


def test_official_eoat_parity_fixtures() -> None:
    fx = run_fixtures()
    assert fx["all_fixtures_passed"], fx
    assert abs(vocap_official(np.array([0.01, 0.03])) - 95.0) < 1e-9
    assert vocap_official(np.array([0.2])) == 0.0


def test_hope_cm_to_m_extrinsics() -> None:
    T_cm = np.eye(4, dtype=np.float64)
    T_cm[:3, 3] = np.array([15.0, -25.0, 80.0])
    T_m = hope_pose_cm_to_m(T_cm)
    assert np.allclose(T_m[:3, 3], [0.15, -0.25, 0.80])
    assert np.allclose(T_m[:3, :3], np.eye(3))
    # Ensure input not mutated
    assert T_cm[2, 3] == 80.0


def test_zero_gt_leakage_in_causal_apis(tmp_path) -> None:
    # Hope causal dict contains ZERO gt keys
    seq_h = HopeVideoSequence(tmp_path, load_images=False)
    seq_h.frame_ids = ["0000"]
    seq_h.num_frames = 1
    obs_h = seq_h.get_frame_causal(0)
    assert set(obs_h.keys()) == {"frame_id", "rgb", "depth_m", "K"}

    # DexYCB causal dict contains ZERO gt keys
    fake_color = tmp_path / "color_000000.jpg"
    fake_color.write_bytes(b"")
    seq_d = DexYCBOneViewSequence(tmp_path, np.eye(3, dtype=np.float32), load_images=False)
    obs_d = seq_d.get_frame_causal(0)
    assert set(obs_d.keys()) == {"frame_id", "rgb", "depth_m", "K"}

    # P1/P2 strictly reject post-t0 GT mask/pose injection
    validate_causal_mode("P1", passed_gt_mask_after_t0=False, injected_gt_pose_after_t0=False)
    with pytest.raises(ValueError):
        validate_causal_mode("P1", passed_gt_mask_after_t0=True, injected_gt_pose_after_t0=False)
    with pytest.raises(ValueError):
        validate_causal_mode("P2", passed_gt_mask_after_t0=False, injected_gt_pose_after_t0=True)
    # P3 official driver allowed (labeled separately)
    validate_causal_mode("P3", passed_gt_mask_after_t0=True, injected_gt_pose_after_t0=True)
