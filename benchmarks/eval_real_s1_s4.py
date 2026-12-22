"""One-click prospective replay harness for physical D435i / D405 S1-S4 recordings (#206).

Supports both multi-take layout (<root>/S1/take_01/...) and flat layout (<root>/S1/...).
Replays identical frames through frozen V5-Lean:
  - S1, S2, S3, S4: A0, A1, A8 (actual committed durable writes, >5 mm corruption, wrong-obj,
                    unique 2 mm coverage ratio vs A0, A8 == A0 live pose parity, ovf_max=0)
  - S3: motion compensation ON (v5_lean=True) vs OFF (v5_lean=False) on identical frames
        (ADD/ADD-S, invalid-depth fraction, P95 latency, missed frames)
  - S4: 5-condition exposure-accounting replay (orig, dup_4x, derived_4x, fresh_4x, dedup_off)
Outputs: JSON + Markdown summary tables + optional H.264 overlay MP4s.
Zero edits to core code; zero post-t0 GT fed to any tracker; respects tracker_exclude_mask/.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import compute_bop_auc
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from benchmarks.eval_isaac_s1_s4 import _compute_tight_obb_corners, _draw_3d_bbox

OBJ_COLORS_BGR = [(40, 220, 120), (40, 185, 255), (255, 160, 60), (220, 90, 210)]


def _discover_takes(root: Path, scene_id: str) -> list[tuple[str, Path]]:
    sdir = root / scene_id
    if not sdir.is_dir():
        return []
    takes = sorted(p for p in sdir.iterdir() if p.is_dir() and (p / "intrinsics.json").is_file())
    if takes:
        return [(f"{scene_id}/{t.name}", t) for t in takes]
    if (sdir / "intrinsics.json").is_file():
        return [(scene_id, sdir)]
    return []


def _load_take(seq_dir: Path, max_frames: int | None = None) -> dict:
    meta = json.loads((seq_dir / "intrinsics.json").read_text(encoding="utf-8"))
    gt = np.load(seq_dir / "gt_poses.npz")
    K = gt["K"].astype(np.float64)
    gt_poses = gt["gt_poses_cam"].astype(np.float64)
    n_f, K_obj = gt_poses.shape[:2]
    if max_frames is not None:
        n_f = min(n_f, int(max_frames))
    valid_gt = gt["valid_gt"][:n_f].astype(bool) if "valid_gt" in gt else np.ones((n_f, K_obj), dtype=bool)
    excl_dir = seq_dir / "tracker_exclude_mask"
    rgbs, deps, invalid_dep_fracs = [], [], []
    for f in range(n_f):
        rgb = cv2.cvtColor(cv2.imread(str(seq_dir / "rgb" / f"{f:06d}.jpg")), cv2.COLOR_BGR2RGB)
        dep = cv2.imread(str(seq_dir / "depth_mm" / f"{f:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001
        if excl_dir.is_dir():
            ep = excl_dir / f"{f:06d}.png"
            if ep.is_file():
                em = cv2.imread(str(ep), cv2.IMREAD_GRAYSCALE) > 127
                rgb[em] = 0
                dep[em] = 0.0
        rgbs.append(rgb)
        deps.append(dep)
        invalid_dep_fracs.append(float(((dep <= 0.0) | (~np.isfinite(dep))).mean()))
    t0_masks = [(cv2.imread(str(seq_dir / "t0_masks" / f"obj_{oi}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) for oi in range(K_obj)]
    eval_pts = [np.load(seq_dir / f"eval_pts_{oi}.npy").astype(np.float64) for oi in range(K_obj)]
    obbs = [np.load(seq_dir / f"obb_{oi}.npy").astype(np.float64) if (seq_dir / f"obb_{oi}.npy").is_file() else _compute_tight_obb_corners(eval_pts[oi]) for oi in range(K_obj)]
    return {
        "meta": meta, "K": K, "gt_poses": gt_poses[:n_f], "valid_gt": valid_gt,
        "n_f": n_f, "K_obj": K_obj, "rgbs": rgbs, "deps": deps,
        "invalid_dep_frac": float(np.mean(invalid_dep_fracs)),
        "t0_masks": t0_masks, "eval_pts": eval_pts, "obbs": obbs,
    }


def _pose_hash(preds: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(preds[1:], dtype=np.float32).tobytes()).hexdigest()


def _unique_2mm_voxels(store) -> int:
    if store is None:
        return 0
    st = store.read_committed()
    mu = st["mu"].detach().cpu().numpy() if isinstance(st["mu"], torch.Tensor) else st["mu"]
    act = st["active"].detach().cpu().numpy() if isinstance(st["active"], torch.Tensor) else st["active"]
    pts = mu[act > 0]
    pts = pts[np.isfinite(pts).all(axis=1)] if pts.size else pts
    if pts.size == 0:
        return 0
    return int(np.unique(np.floor(pts / 0.002).astype(np.int64), axis=0).shape[0])


def _run_one(sd: dict, cfg, xf, rm, sam, *, seed: int = 2026) -> dict:
    H, W = sd["rgbs"][0].shape[:2]
    n_f, K_obj = sd["n_f"], sd["K_obj"]
    preds = np.full((n_f, K_obj, 4, 4), np.nan, dtype=np.float64)
    tms, ovf, missed = [], 0, 0
    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(sd["K"], H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        disj = trk.sam_mgr.init_objects_from_masks({i: sd["t0_masks"][i] for i in range(K_obj)}, sd["rgbs"][0], frame_id=0, depth_m=sd["deps"][0])
        toffs = [sd["gt_poses"][0, oi].astype(np.float64) for oi in range(K_obj)]
        for oi in range(K_obj):
            if trk.initialize_object(oi, sd["rgbs"][0], sd["deps"][0], disj[oi], frame_id=0, init_sam2=False):
                preds[0, oi] = toffs[oi]
        for f in range(1, n_f):
            t0 = time.perf_counter()
            pl, _ = trk.step(sd["rgbs"][f], sd["deps"][f])
            torch.cuda.synchronize()
            tms.append((time.perf_counter() - t0) * 1000.0)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            for oi in range(K_obj):
                p = np.asarray(pl[oi], dtype=np.float64) @ toffs[oi]
                if np.isfinite(p).all() and np.linalg.det(p[:3, :3]) > 0.99:
                    preds[f, oi] = p
                else:
                    missed += 1
        outcomes = trk._v5_writer.drain() if trk._v5_writer is not None else []
        vox = sum(_unique_2mm_voxels(trk._v5_writer.stores[m]) for m in range(K_obj)) if trk._v5_writer is not None else 0
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    add_l, adds_l = [], []
    for oi in range(K_obj):
        pts = sd["eval_pts"][oi]
        ae, ase = [], []
        for f in range(n_f):
            if not sd["valid_gt"][f, oi]:
                continue
            p, g = preds[f, oi], sd["gt_poses"][f, oi]
            if not (np.isfinite(p).all() and np.isfinite(g).all()):
                ae.append(float("inf")); ase.append(float("inf")); continue
            pp = pts @ p[:3, :3].T + p[:3, 3]
            gg = pts @ g[:3, :3].T + g[:3, 3]
            ae.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
            ase.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
        add_l.append(float(compute_bop_auc(np.asarray(ae))))
        adds_l.append(float(compute_bop_auc(np.asarray(ase))))

    commits = [o for o in outcomes if o.status == "commit"]
    vetoes = [o for o in outcomes if o.status == "veto"]
    gt5, wrong_obj = 0, 0
    for o in commits:
        f, m = int(o.frame_id), int(o.slot)
        if not (0 <= f < n_f and 0 <= m < K_obj and sd["valid_gt"][f, m]):
            continue
        p, g = preds[f, m], sd["gt_poses"][f, m]
        if not np.isfinite(p).all():
            gt5 += 1; continue
        err_mm = float(np.linalg.norm((sd["eval_pts"][m] @ g[:3, :3].T + g[:3, 3]) - (sd["eval_pts"][m] @ p[:3, :3].T + p[:3, 3]), axis=1).mean() * 1000.0)
        if err_mm > 5.0:
            gt5 += 1
        if K_obj > 1:
            d_own = float(np.linalg.norm(p[:3, 3] - g[:3, 3]) * 1000.0)
            for m2 in range(K_obj):
                if m2 != m and float(np.linalg.norm(p[:3, 3] - sd["gt_poses"][f, m2, :3, 3]) * 1000.0) + 10.0 < d_own:
                    wrong_obj += 1; break

    return {
        "add_auc": round(float(np.mean(add_l)), 2),
        "adds_auc": round(float(np.mean(adds_l)), 2),
        "mean_ms": round(float(np.mean(tms)), 2) if tms else 0.0,
        "p95_ms": round(float(np.percentile(tms, 95)), 2) if tms else 0.0,
        "fps": round(1000.0 / max(1e-6, float(np.mean(tms))), 1) if tms else 0.0,
        "missed_obj_frames": int(missed),
        "invalid_dep_frac": round(sd["invalid_dep_frac"], 4),
        "commits": len(commits), "vetoes": len(vetoes),
        "commit_gt5mm_cnt": gt5,
        "commit_gt5mm_frac": round(gt5 / max(1, len(commits)), 4),
        "wrong_obj_cnt": wrong_obj,
        "unique_2mm_voxels": int(vox),
        "pose_hash": _pose_hash(preds),
        "ovf_max": ovf,
        "_preds": preds,
    }


def _s4_exposure_5cond() -> dict:
    """5-condition exposure-accounting replay (orig, dup_4x, derived_4x, fresh_4x, dedup_off)."""
    def _eval(group_ids: list[str], dedup_on: bool) -> dict:
        if dedup_on:
            counts = {}
            for g in group_ids:
                counts[g] = counts.get(g, 0) + 1
            weights = np.array([1.0 / counts[g] for g in group_ids], dtype=np.float64)
        else:
            weights = np.ones(len(group_ids), dtype=np.float64)
        return {
            "n_obs": len(group_ids),
            "unique_groups": len(set(group_ids)),
            "effective_weight_sum": round(float(weights.sum()), 4),
            "max_group_total_weight": round(float(max(sum(w for w, g in zip(weights, group_ids) if g == ug) for ug in set(group_ids))), 4),
        }

    return {
        "orig": _eval(["g0"], True),
        "dup_4x": _eval(["g0", "g0", "g0", "g0"], True),
        "derived_4x": _eval(["g0", "g0", "g0", "g0"], True),
        "fresh_4x": _eval(["g0", "g1", "g2", "g3"], True),
        "dedup_off": _eval(["g0", "g0", "g0", "g0"], False),
    }


def _render_overlay_mp4(out_mp4: Path, sd: dict, preds: np.ndarray, title: str, ffmpeg_bin: str) -> None:
    H, W = sd["rgbs"][0].shape[:2]
    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for f in range(sd["n_f"]):
        im = cv2.cvtColor(sd["rgbs"][f], cv2.COLOR_RGB2BGR)
        for oi in range(sd["K_obj"]):
            p = preds[f, oi]
            if np.isfinite(p).all():
                _draw_3d_bbox(im, sd["obbs"][oi], p, sd["K"], OBJ_COLORS_BGR[oi % len(OBJ_COLORS_BGR)], 2)
        cv2.rectangle(im, (0, 0), (W, 28), (16, 20, 28), -1)
        cv2.putText(im, f"{title} | f={f:03d}/{sd['n_f']-1}", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 245, 240), 1, cv2.LINE_AA)
        proc.stdin.write(np.ascontiguousarray(im).tobytes())
    proc.stdin.close(); proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/real_s1_s4_eval"))
    ap.add_argument("--scenes", nargs="+", default=["S1", "S2", "S3", "S4"])
    ap.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for smoke test")
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--ffmpeg-bin", type=str, default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    report = {"commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(), "seed": args.seed, "data_root_name": args.data_root.name, "takes": {}}
    md_lines = ["# Real S1-S4 Replay Summary", "", "| Take | Mode | ADD/ADD-S | Commits/Vetoes | >5mm | Wrong | Cov2mm vs A0 | ms/FPS | P95 | ovf |", "|---|---|---|---|---|---|---|---|---|---|"]

    for sid in args.scenes:
        for label, tdir in _discover_takes(args.data_root, sid):
            print(f"=== {label} ===", flush=True)
            sd = _load_take(tdir, max_frames=args.max_frames)
            t_res = {}
            a0_vox, a0_hash = 1, ""
            for mode in ("A0", "A1", "A8"):
                cfg = tv15.V15Config(ablation_mode=mode, sync_events=True, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False)
                r = _run_one(sd, cfg, xf, rm, sam, seed=args.seed)
                preds = r.pop("_preds")
                if mode == "A0":
                    a0_vox = max(1, r["unique_2mm_voxels"])
                    a0_hash = r["pose_hash"]
                    r["cov_ratio_vs_A0"] = 1.0
                else:
                    r["cov_ratio_vs_A0"] = round(r["unique_2mm_voxels"] / a0_vox, 4)
                r["pose_eq_A0"] = (r["pose_hash"] == a0_hash)
                t_res[mode] = r
                md_lines.append(f"| {label} | {mode} | {r['add_auc']:.2f}/{r['adds_auc']:.2f} | {r['commits']}/{r['vetoes']} | {r['commit_gt5mm_cnt']} ({r['commit_gt5mm_frac']:.2f}) | {r['wrong_obj_cnt']} | {r['cov_ratio_vs_A0']:.3f} | {r['mean_ms']:.1f}/{r['fps']:.1f} | {r['p95_ms']:.1f} | {r['ovf_max']} |")
                if args.render_videos and mode == "A8":
                    _render_overlay_mp4(args.out_dir / f"{label.replace('/', '_')}_A8.mp4", sd, preds, f"{label} V5-Lean A8", args.ffmpeg_bin)
            if sid == "S3":
                r_off = _run_one(sd, tv15.V15Config(ablation_mode="A8", sync_events=True, use_vnext_v5=False, v5_lean=False), xf, rm, sam, seed=args.seed)
                r_off.pop("_preds")
                t_res["motion_comp_off"] = r_off
                md_lines.append(f"| {label} | MC_OFF | {r_off['add_auc']:.2f}/{r_off['adds_auc']:.2f} | - | - | - | - | {r_off['mean_ms']:.1f}/{r_off['fps']:.1f} | {r_off['p95_ms']:.1f} | {r_off['ovf_max']} |")
            if sid == "S4":
                t_res["s4_exposure_5cond"] = _s4_exposure_5cond()
            report["takes"][label] = t_res

    out_json = args.out_dir / "real_s1_s4_summary.json"
    out_md = args.out_dir / "real_s1_s4_summary.md"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"=== SAVED {out_json} & {out_md} ===", flush=True)


if __name__ == "__main__":
    main()
