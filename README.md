# BayesSurfel-6D

Standalone codebase for **BayesSurfel-6D**: probabilistic surfel-based 6-DoF object tracking, relocalization, and pure-CPU multi-view fragment verification.

## Layout

- `bayessurfel/` — Core Lie-group math (`lie.py`), epistemic surfel pool (`surfel_pool.py`), layered EM / CUDA tracking kernels, online relocalization helpers, and pure-CPU geometric verification modules (`fragment_*.py`).
- `bayessurfel_v15/` — Asynchronous 30 Hz CUDA tracker pipeline (`cuda_v15.py`, `tracker_v15.py`, `stream_handoff.py`, `fast_sam2.py`, `fast_roma.py`, `kf_pgo.py`, `depth_bounds.py`).
- `metric_init/` — Metric initialization helpers.
- `benchmarks/` — Evaluation scripts, replay/determinism harnesses, external dataset adapters, causal Point2Pose wrapper, cross-tracker verification, Isaac Sim 5.1 photorealistic simulation (clearly labeled SIMULATION), GPU verifier benchmarks, and pure-CPU fragment tests.
- `tests/` — Math, P0, adversarial, and Phase-2 (determinism, scheduler, dominance DP, survivor expansion, patch spread, CoW transaction) regression suites.

## External Resources

Datasets, model weights, and third-party dependencies are **not** stored in this repository and are gitignored:

- `datasets/` — Read-only symlink to RGB-D benchmark datasets (e.g., YCBInEOAT, YCBMultiTrack, HO3D_v3).
- `weights/` — Read-only symlink to pretrained checkpoints (e.g., DINOv2, XFeat, SAM2, RoMa).
- `third_party/` — Read-only symlink to external packages (e.g., SAM2, RoMa, FoundationPose).
- `bayessurfel/xfeat_fast/` — Read-only symlink to the fast XFeat implementation.

## Pure-CPU Verification Tests

The `bayessurfel/fragment_*.py` modules use only NumPy, SciPy, and the Python standard library (no `torch`, `cv2`, GPU, or disk I/O). Run the CPU test suite with:

```bash
CUDA_VISIBLE_DEVICES="" python3 -m pytest   benchmarks/test_fragment_verify.py   benchmarks/test_fragment_consistency.py   benchmarks/test_fragment_consistency_adv.py
```

Dual import-order check (verifying zero circular import failures):

```bash
CUDA_VISIBLE_DEVICES="" python3 -c "import bayessurfel.fragment_verify, bayessurfel.fragment_consistency"
CUDA_VISIBLE_DEVICES="" python3 -c "import bayessurfel.fragment_consistency, bayessurfel.fragment_verify"
```

## Notes

- All evaluation paths are offline/simulation-only datasets.
- Optional real-data tests in `benchmarks/` skip automatically unless configured via environment variables (e.g. `BAYESSURFEL_EVAL_FRAGMENTS_NPZ`).
