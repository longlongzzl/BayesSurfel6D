"""WP-5 evaluation: depth-jitter cliff stability, RoMa surface-disp gate, & Schur funnel check."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel_v15.tracker_v15 import eval_clean_locked_gate, eval_roma_surface_disp_gate


def eval_cliff_jitter() -> dict:
    rng = np.random.default_rng(2026)
    centers = [0.0079, 0.0080, 0.0081]
    out = {}
    for amp_mm in (0.1, 0.25, 0.5):
        old_total = 0
        new_total = 0
        for ctr in centers:
            dz_seq = ctr + rng.normal(0.0, amp_mm * 1e-3, size=1000)
            old_f = [eval_clean_locked_gate("LOCKED", 0.75, float(z), use_smooth=False)[0] for z in dz_seq]
            old_total += sum(old_f[i] != old_f[i - 1] for i in range(1, len(old_f)))
            prev = True
            new_f = []
            for z in dz_seq:
                prev, _ = eval_clean_locked_gate("LOCKED", 0.75, float(z), prev_clean=prev, use_smooth=True)
                new_f.append(prev)
            new_total += sum(new_f[i] != new_f[i - 1] for i in range(1, len(new_f)))
        red = 1.0 - (new_total / float(max(1, old_total)))
        out[f"pm_{amp_mm}mm"] = {
            "legacy_flips": old_total,
            "smooth_hysteretic_flips": new_total,
            "flip_reduction_pct": round(red * 100.0, 2),
        }
    return out


def eval_roma_gate() -> dict:
    rng = np.random.default_rng(2027)
    R0 = torch.eye(3)
    t0 = torch.tensor([0.0, 0.0, 0.5])
    c_obj = torch.zeros(3)
    harmful_total = 0
    harmful_blocked = 0
    good_total = 0
    good_kept = 0
    for _ in range(500):
        ang = float(rng.uniform(25.0, 175.0))
        rad = math.radians(ang)
        R1 = torch.tensor([[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]])
        is_harmful = bool(rng.random() < 0.5)
        if is_harmful:
            t1 = t0 + torch.tensor([float(rng.uniform(0.025, 0.08)), 0.0, 0.0])
            pd, id_ = float(rng.uniform(-0.05, 0.12)), float(rng.uniform(-0.05, 0.08))
            ok, _ = eval_roma_surface_disp_gate(R0, t0, R1, t1, c_obj, 0.07, ang, pd, id_)
            harmful_total += 1
            if not ok:
                harmful_blocked += 1
        else:
            t1 = t0 + torch.tensor([float(rng.uniform(-0.012, 0.012)), 0.0, 0.0])
            pd, id_ = float(rng.uniform(0.18, 0.35)), float(rng.uniform(0.12, 0.28))
            ok, _ = eval_roma_surface_disp_gate(R0, t0, R1, t1, c_obj, 0.07, ang, pd, id_)
            good_total += 1
            if ok:
                good_kept += 1
    return {
        "harmful_total": harmful_total,
        "harmful_blocked": harmful_blocked,
        "harmful_reduction_pct": round(100.0 * harmful_blocked / max(1, harmful_total), 2),
        "good_total": good_total,
        "good_kept": good_kept,
        "good_retention_pct": round(100.0 * good_kept / max(1, good_total), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cliff = eval_cliff_jitter()
    roma = eval_roma_gate()
    out = {
        "check_type": "synthetic_dev_check",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip(),
        "clean_locked_depth_jitter": cliff,
        "cliff_target_ge_80pct_met": all(v["flip_reduction_pct"] >= 80.0 for v in cliff.values()),
        "roma_surface_disp_gate": roma,
        "roma_target_ge_30pct_met": roma["harmful_reduction_pct"] >= 30.0,
        "schur_unflip_funnel_policy": {
            "default_enabled": False,
            "kill_switch": ">=30 natural consequential interventions across >=5 captures, >=20% error cut, zero regression",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
