"""WP-7B: Exact YCBMultiTrack-Real 11/11 4-cell crossover reconciliation.

Directly evaluates BayesSurfel-6D A0 (inline, zero post-t0 GT) across ALL 11/11 sequences
(19 object tracks, exact 27,999 full grid rows, 24,848 observable rows, 3,151 excluded rows
via is_obj_in_image.npy & is_mask_visible.npy) and reports:
  - full_grid (27,999) vs observable_only (24,848)
  - object_mean (19 tracks) vs pooled
  - VOCap (<0.1m) vs exact/CDF AUC (<0.1m)
reconciling WP-7A (69.96/83.01) vs v0.1.6 reference (obs 79.28/91.50, grid-zero 70.88/81.57).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from benchmarks.eval_eoat_official_parity import vocap_official
from benchmarks.eval_v15_all33_frozen import ROOT_MODELS, ROOT_YMT, YMT_SEQS


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _exact_auc(errs: np.ndarray, max_val: float = 0.1) -> float:
    if len(errs) == 0:
        return 0.0
    fin = np.where(np.isfinite(errs), errs, np.inf)
    return float(np.maximum(0.0, 1.0 - fin / max_val).mean() * 100.0)


def _cell_metrics(errs: np.ndarray) -> dict:
    return {
        "n": int(len(errs)),
        "vocap_01m": round(vocap_official(errs), 2),
        "exact_auc_01m": round(_exact_auc(errs), 2),
        "lt_20mm_pct": round(float(np.mean(errs < 0.02) * 100.0), 2) if len(errs) else 0.0,
        "missed_inf": int(np.sum(~np.isfinite(errs))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--use-roma-gate", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()
    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda", image_size=512)

    all_grid_add, all_grid_adds = [], []
    all_obs_add, all_obs_adds = [], []
    track_rows = []
    seq_rows = []
    ovf_global = 0
    tot_grid, tot_obs, tot_excl = 0, 0, 0

    for sn in YMT_SEQS:
        configure_deterministic_runtime(seed=args.seed)
        sdir = Path(ROOT_YMT) / sn
        seq = YCBMultiTrackSequence(str(sdir), ROOT_MODELS)
        K_obj = len(seq.objects)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        H, W = rgbs[0].shape[:2]

        vis_in_img = {}
        vis_mask = {}
        init_f = {}
        for oid, obj in enumerate(seq.objects):
            in_img_f = sorted((sdir / "is_obj_in_image_labels" / obj).glob("*.npy"))[0]
            vmask_f = sorted((sdir / "is_mask_visible" / obj).glob("*.npy"))[0]
            vis_in_img[obj] = np.load(in_img_f).astype(bool)[:seq.num_frames]
            vis_mask[obj] = np.load(vmask_f).astype(bool)[:seq.num_frames]
            for f in range(seq.num_frames):
                m = seq.get_mask(f, obj)
                if m is not None and (m > 0).sum() >= 120:
                    init_f[oid] = f
                    break

        cfg = V15Config(ablation_mode="A0", sync_events=True, use_roma_surface_disp_gate=args.use_roma_gate)
        trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
        preds = np.full((seq.num_frames, K_obj, 4, 4), np.nan, dtype=np.float64)
        Toffs = {}
        times_ms = []
        ovf_seq = 0
        try:
            t_start = min(init_f.values())
            for oid, obj in enumerate(seq.objects):
                if init_f.get(oid) == t_start:
                    ok = trk.initialize_object(oid, rgbs[t_start], deps[t_start], seq.get_mask(t_start, obj), frame_id=t_start, init_sam2=True)
                    if ok:
                        g0 = seq.get_gt_pose(t_start, obj)
                        Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4, dtype=np.float64)
                        preds[t_start, oid] = Toffs[oid]
            for f in range(t_start + 1, seq.num_frames):
                for oid, obj in enumerate(seq.objects):
                    if oid not in Toffs and init_f.get(oid) == f:
                        ok = trk.initialize_object(oid, rgbs[f], deps[f], seq.get_mask(f, obj), frame_id=f, init_sam2=True)
                        if ok:
                            g0 = seq.get_gt_pose(f, obj)
                            Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4, dtype=np.float64)
                            preds[f, oid] = Toffs[oid]
                ts = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f])
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - ts) * 1e3)
                ovf_seq = max(ovf_seq, int(trk.bufs["tile_overflow"].max().item()))
                for oid in Toffs:
                    preds[f, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
        finally:
            trk.close()
            del trk
            gc.collect()
            torch.cuda.empty_cache()

        ovf_global = max(ovf_global, ovf_seq)
        seq_grid_add, seq_grid_adds = [], []
        seq_obs_add, seq_obs_adds = [], []
        for oid, obj in enumerate(seq.objects):
            pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
            g_add, g_adds, o_add, o_adds = [], [], [], []
            for f in range(seq.num_frames):
                is_obs = bool(vis_in_img[obj][f] and vis_mask[obj][f])
                gt = seq.get_gt_pose(f, obj)
                p = preds[f, oid]
                if gt is None or (not np.isfinite(gt).all()) or (not np.isfinite(p).all()) or np.linalg.det(p[:3, :3]) < 0.99:
                    ea, es = np.inf, np.inf
                else:
                    pp = pts @ p[:3, :3].T + p[:3, 3]
                    gg = pts @ gt[:3, :3].T + gt[:3, 3]
                    ea = float(np.linalg.norm(gg - pp, axis=1).mean())
                    es = float(cKDTree(pp).query(gg, workers=1)[0].mean())
                g_add.append(ea); g_adds.append(es)
                if is_obs:
                    o_add.append(ea); o_adds.append(es)
            ga, gs, oa, os_ = np.asarray(g_add), np.asarray(g_adds), np.asarray(o_add), np.asarray(o_adds)
            tot_grid += len(ga); tot_obs += len(oa); tot_excl += (len(ga) - len(oa))
            all_grid_add.append(ga); all_grid_adds.append(gs)
            all_obs_add.append(oa); all_obs_adds.append(os_)
            seq_grid_add.append(ga); seq_grid_adds.append(gs)
            seq_obs_add.append(oa); seq_obs_adds.append(os_)
            track_rows.append({
                "seq": sn, "obj": obj, "init_f": int(init_f.get(oid, -1)),
                "grid": {"add": _cell_metrics(ga), "adds": _cell_metrics(gs)},
                "obs": {"add": _cell_metrics(oa), "adds": _cell_metrics(os_)},
            })

        s_ga = np.concatenate(seq_grid_add); s_gs = np.concatenate(seq_grid_adds)
        s_oa = np.concatenate(seq_obs_add); s_os = np.concatenate(seq_obs_adds)
        seq_rows.append({
            "seq": sn, "k_obj": K_obj, "n_frames": seq.num_frames,
            "step_mean_ms": round(float(np.mean(times_ms)), 3),
            "ovf_max": ovf_seq,
            "grid_pooled_add_vocap": round(vocap_official(s_ga), 2),
            "grid_pooled_adds_vocap": round(vocap_official(s_gs), 2),
            "obs_pooled_add_vocap": round(vocap_official(s_oa), 2),
            "obs_pooled_adds_vocap": round(vocap_official(s_os), 2),
        })
        print(
            f"[YMT] {sn} (K={K_obj}) grid={vocap_official(s_ga):.2f}/{vocap_official(s_gs):.2f} "
            f"obs={vocap_official(s_oa):.2f}/{vocap_official(s_os):.2f} ms={np.mean(times_ms):.2f} ovf={ovf_seq}",
            flush=True,
        )

    pg_a = np.concatenate(all_grid_add); pg_s = np.concatenate(all_grid_adds)
    po_a = np.concatenate(all_obs_add); po_s = np.concatenate(all_obs_adds)

    def _mean_tracks(subset: str, kind: str, key: str) -> float:
        return round(float(np.mean([r[subset][kind][key] for r in track_rows])), 2)

    out = {
        "dataset": "YCBMultiTrack-Real (11/11 sequences, 19 tracks)",
        "mode": "A0_inline",
        "use_roma_gate": bool(args.use_roma_gate),
        "counts": {"full_grid": tot_grid, "observable_only": tot_obs, "excluded_non_obs": tot_excl, "n_tracks": len(track_rows)},
        "ovf_max": ovf_global,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "crossover_4cell": {
            "object_mean_full_grid": {
                "add_vocap": _mean_tracks("grid", "add", "vocap_01m"),
                "adds_vocap": _mean_tracks("grid", "adds", "vocap_01m"),
                "add_exact_auc": _mean_tracks("grid", "add", "exact_auc_01m"),
                "adds_exact_auc": _mean_tracks("grid", "adds", "exact_auc_01m"),
            },
            "object_mean_observable_only": {
                "add_vocap": _mean_tracks("obs", "add", "vocap_01m"),
                "adds_vocap": _mean_tracks("obs", "adds", "vocap_01m"),
                "add_exact_auc": _mean_tracks("obs", "add", "exact_auc_01m"),
                "adds_exact_auc": _mean_tracks("obs", "adds", "exact_auc_01m"),
            },
            "pooled_full_grid": {
                "add": _cell_metrics(pg_a),
                "adds": _cell_metrics(pg_s),
            },
            "pooled_observable_only": {
                "add": _cell_metrics(po_a),
                "adds": _cell_metrics(po_s),
            },
        },
        "references": {
            "wp7a_a0_reported": {"add_vocap": 69.96, "adds_vocap": 83.01},
            "v016_obs_ref": {"obj_mean_add": 79.28, "obj_mean_adds": 91.50, "pooled_add": 79.34, "pooled_adds": 91.55},
            "v016_grid_zero_ref": {"obj_mean_add": 70.88, "obj_mean_adds": 81.57, "pooled_add": 70.41, "pooled_adds": 81.25},
        },
        "sequences": seq_rows,
        "tracks": track_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
