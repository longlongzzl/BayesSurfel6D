"""Record Phase-2 environment, git provenance, dataset layout, and weight SHA256 manifest."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=str(_REPO_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def main() -> None:
    import numpy as np
    import scipy
    import torch

    out_dir = _REPO_ROOT / "results" / "phase2_wp0_wp1"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE",
        "nvidia_smi": run_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"]),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }

    weights_dir = _REPO_ROOT / "weights"
    weights = {}
    if weights_dir.exists():
        for p in sorted(weights_dir.rglob("*")):
            if p.is_file() and p.suffix in {".pt", ".pth", ".ckpt", ".onnx"}:
                rel = str(p.relative_to(weights_dir))
                weights[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    eoat_dir = _REPO_ROOT / "datasets" / "YCBInEOAT"
    ymt_dir = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Real"
    ho3d_dir = _REPO_ROOT / "datasets" / "HO3D_v3"
    manifest = {
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(run_cmd(["git", "status", "--short"])),
        "weights": weights,
        "datasets": {
            "eoat_seqs": sorted(p.name for p in eoat_dir.iterdir() if p.is_dir()) if eoat_dir.is_dir() else [],
            "ymt_real_seqs": sorted(p.name for p in ymt_dir.iterdir() if p.is_dir()) if ymt_dir.is_dir() else [],
            "ho3d_present": ho3d_dir.is_dir(),
        },
        "disk_home": run_cmd(["df", "-h", "/home"]),
    }

    (out_dir / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'environment.json'} and {out_dir / 'manifest.json'}")
    print(f"  git={manifest['git_branch']}@{manifest['git_head'][:12]} dirty={manifest['git_dirty']}")
    print(f"  weights={len(weights)}, eoat={len(manifest['datasets']['eoat_seqs'])}, ymt={len(manifest['datasets']['ymt_real_seqs'])}")


if __name__ == "__main__":
    main()
