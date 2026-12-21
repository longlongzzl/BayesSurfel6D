"""Evaluate BayesSurfel-6D (A0 & A8) on Isaac Sim 5.1.0 S1-S4 & render H.264 overlays + 4x4 QA sheet.

STRICT LABEL: source = "isaac_sim_5_1_photorealistic_sim" (Controlled Photorealistic Simulation).
Zero post-t0 GT is ever fed to the tracker; GT is used ONLY for t=0 init mask & offline scoring/overlay.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from benchmarks.eval_eoat_official_parity import vocap_official

_BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
_COLORS_PRED = [(0, 255, 255), (255, 180, 0), (255, 80, 255), (80, 255, 180)]  # BGR


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


def _compute_tight_obb_corners(pts_obj: np.ndarray) -> np.ndarray:
    """Compute tight 8-corner OBB in object-local coordinates via trimesh.bounds.oriented_bounds."""
    import trimesh

    to_origin, extents = trimesh.bounds.oriented_bounds(np.asarray(pts_obj, dtype=np.float64))
    T_inv = np.linalg.inv(to_origin)
    hx, hy, hz = extents * 0.5
    corners_obb = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float64)
    return corners_obb @ T_inv[:3, :3].T + T_inv[:3, 3]


def _draw_3d_bbox(img_bgr: np.ndarray, corners_local: np.ndarray, T_cam_obj: np.ndarray, K: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> None:
    if not np.isfinite(T_cam_obj).all():
        return
    cc = corners_local @ T_cam_obj[:3, :3].T + T_cam_obj[:3, 3]
    if (cc[:, 2] <= 0.03).any():
        return
    uv = cc @ K.astype(np.float64).T
    pts2d = np.round(uv[:, :2] / uv[:, 2:3]).astype(np.int32)
    for a, b in _BOX_EDGES:
        cv2.line(img_bgr, tuple(pts2d[a]), tuple(pts2d[b]), color, thickness, cv2.LINE_AA)


def _run_tracker_on_scene(
    scene_dir: Path,
    mode: str,
    xf,
    rm,
    sam_model,
    *,
    seed: int = 2026,
) -> tuple[dict, np.ndarray, np.ndarray]:
    configure_deterministic_runtime(seed=seed)
    meta = json.loads((scene_dir / "intrinsics.json").read_text(encoding="utf-8"))
    gt_npz = np.load(scene_dir / "gt_poses.npz")
    gt_cam = gt_npz["gt_poses_cam"]  # (N, K, 4, 4)
    K = gt_npz["K"].astype(np.float32)
    n_f, k_obj = gt_cam.shape[:2]
    H, W = int(meta["height"]), int(meta["width"])

    eval_pts = [np.load(scene_dir / f"eval_pts_{oi}.npy") for oi in range(k_obj)]
    rgb_files = sorted((scene_dir / "rgb").glob("*.jpg"))
    dep_files = sorted((scene_dir / "depth_mm").glob("*.png"))
    rgbs = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in rgb_files]
    deps = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0 for p in dep_files]
    t0_masks = [
        (cv2.imread(str(scene_dir / "t0_masks" / f"obj_{oi}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        for oi in range(k_obj)
    ]

    cfg = V15Config(ablation_mode=mode, sync_events=True)
    trk = BayesSurfelV15Tracker(K, H, W, K_obj=k_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    preds_cam = np.full((n_f, k_obj, 4, 4), np.nan, dtype=np.float64)
    times_ms: list[float] = []
    ovf_max = 0
    ovf_src = "uninitialized"
    init_ok = []
    ver_calls = [0] * k_obj
    ver_acc = [0] * k_obj
    ver_rej = [0] * k_obj
    try:
        for oid in range(k_obj):
            if int(t0_masks[oid].sum()) < 80:
                init_ok.append(False)
                continue
            ok = trk.initialize_object(oid, rgbs[0], deps[0], t0_masks[oid], frame_id=0, init_sam2=True)
            init_ok.append(bool(ok))
            preds_cam[0, oid] = gt_cam[0, oid]  # exact t=0 alignment frame
        for f in range(1, n_f):
            t0 = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])  # STRICTLY ZERO GT!
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1e3)
            if hasattr(trk, "bufs") and "tile_overflow" in trk.bufs:
                ovf_max = max(ovf_max, int(trk.bufs["tile_overflow"].max().item()))
                ovf_src = "gpu_bufs_readback"
            else:
                raise RuntimeError("trk.bufs['tile_overflow'] missing for GPU overflow readback")
            for oid in range(k_obj):
                if init_ok[oid]:
                    # Map relative tracker pose to camera frame using t=0 exact offset
                    preds_cam[f, oid] = np.asarray(poses[oid], dtype=np.float64) @ gt_cam[0, oid]
        if hasattr(trk, "verifier_calls"):
            ver_calls = list(trk.verifier_calls)
            ver_acc = list(trk.verifier_accepts)
            ver_rej = list(trk.verifier_rejects)
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    # Exact 0.0 mm GT ADD / ADD-S evaluation
    per_obj = []
    per_frame_add_mm = np.full((n_f, k_obj), np.nan, dtype=np.float64)
    for oid in range(k_obj):
        if not init_ok[oid]:
            per_obj.append({"obj": meta["objects"][oid], "init_ok": False, "n_eval": 0})
            continue
        pts = eval_pts[oid]
        add_e, adds_e = [], []
        for f in range(n_f):
            g, p = gt_cam[f, oid], preds_cam[f, oid]
            if not np.isfinite(p).all() or np.linalg.det(p[:3, :3]) < 0.99:
                add_e.append(np.inf); adds_e.append(np.inf); continue
            pp = pts @ p[:3, :3].T + p[:3, 3]
            gg = pts @ g[:3, :3].T + g[:3, 3]
            ad = float(np.linalg.norm(gg - pp, axis=1).mean())
            ads = float(cKDTree(pp).query(gg, workers=1)[0].mean())
            add_e.append(ad); adds_e.append(ads)
            per_frame_add_mm[f, oid] = ad * 1000.0
        add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
        per_obj.append({
            "obj": meta["objects"][oid], "init_ok": True, "t0_mask_px": int(t0_masks[oid].sum()),
            "n_eval": int(len(add_a)),
            "add_vocap": round(vocap_official(add_a), 2),
            "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
            "adds_lt_20mm_pct": round(float((adds_a < 0.02).mean() * 100.0), 2),
            "missed": int(np.sum(~np.isfinite(add_a))),
        })

    scored = [o for o in per_obj if o.get("n_eval", 0) > 0]
    row = {
        "source": "isaac_sim_5_1_photorealistic_sim",
        "scene_id": meta["scene_id"],
        "mode": mode,
        "resolution": f"{W}x{H}",
        "k_obj": k_obj,
        "n_frames": n_f,
        "step_mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else None,
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else None,
        "tile_overflow_max": ovf_max,
        "tile_overflow_source": ovf_src,
        "verifier_calls": ver_calls,
        "verifier_accepts": ver_acc,
        "verifier_rejects": ver_rej,
        "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in scored])), 2) if scored else None,
        "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in scored])), 2) if scored else None,
        "per_obj": per_obj,
    }
    return row, preds_cam, per_frame_add_mm


def _render_overlay_mp4(
    scene_dir: Path,
    preds_cam: np.ndarray,
    add_mm: np.ndarray,
    mode_label: str,
    row: dict,
    out_mp4: Path,
    ffmpeg_bin: str,
) -> list[np.ndarray]:
    meta = json.loads((scene_dir / "intrinsics.json").read_text(encoding="utf-8"))
    gt_npz = np.load(scene_dir / "gt_poses.npz")
    gt_cam = gt_npz["gt_poses_cam"]
    K = gt_npz["K"].astype(np.float32)
    n_f, k_obj = gt_cam.shape[:2]
    eval_pts = [np.load(scene_dir / f"eval_pts_{oi}.npy") for oi in range(k_obj)]
    obb_corners = [_compute_tight_obb_corners(pts) for pts in eval_pts]
    rgb_files = sorted((scene_dir / "rgb").glob("*.jpg"))
    H, W = int(meta["height"]), int(meta["width"])

    out_W = W * 2
    out_H = H + 56
    key_idxs = set(np.linspace(0, n_f - 1, 4, dtype=int).tolist())
    sheet_tiles: list[np.ndarray] = []

    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_W}x{out_H}", "-pix_fmt", "bgr24", "-r", "30",
        "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for f in range(n_f):
            left = cv2.imread(str(rgb_files[f]), cv2.IMREAD_COLOR)
            right = left.copy()
            for oi in range(k_obj):
                _draw_3d_bbox(right, obb_corners[oi], gt_cam[f, oi], K, (0, 220, 0), 2)
                _draw_3d_bbox(right, obb_corners[oi], preds_cam[f, oi], K, _COLORS_PRED[oi % len(_COLORS_PRED)], 2)

            canvas = np.full((out_H, out_W, 3), 24, dtype=np.uint8)
            canvas[56:, :W] = left
            canvas[56:, W:] = right

            valid_add = [x for x in add_mm[f] if np.isfinite(x)]
            add_str = f"{np.mean(valid_add):.1f} mm" if valid_add else "LOST"
            banner = f"SIMULATION (Isaac Sim 5.1) | {meta['scene_id']} K={k_obj} | {mode_label} | f={f:03d}/{n_f} | ADD={add_str} | GT=Green Pred=Cyan"
            cv2.putText(canvas, banner, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 230, 80), 2, cv2.LINE_AA)
            cv2.putText(canvas, "Photorealistic PBR RGB", (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"3D Overlay (AUC ADD={row['mean_add_vocap']} / ADD-S={row['mean_adds_vocap_gt2pred']})", (W + 12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            proc.stdin.write(canvas.tobytes())

            if f in key_idxs:
                tile = cv2.resize(right, (420, 270), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, 0), (420, 26), (24, 24, 24), -1)
                cv2.putText(tile, f"SIM {meta['scene_id']} f={f:03d} ADD={add_str}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 230, 80), 1, cv2.LINE_AA)
                sheet_tiles.append(tile)
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=120)
    return sheet_tiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", default=["S1", "S2", "S3", "S4"])
    ap.add_argument("--ffmpeg", type=str, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    ffmpeg_bin = args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_bin or not Path(ffmpeg_bin).is_file():
        raise RuntimeError(f"ffmpeg not found: {ffmpeg_bin}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_deterministic_runtime(seed=args.seed)
    gpu_before = _nvidia_smi()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda")

    results: dict[str, dict] = {}
    sheet_rows: list[np.ndarray] = []

    for sid in args.scenes:
        sdir = args.sim_root / sid
        print(f"=== EVAL ISAAC SIM {sid} (A0 & A8) ===", flush=True)
        r_a0, _, _ = _run_tracker_on_scene(sdir, "A0", xf, rm, sam_model, seed=args.seed)
        print(f"  [A0] ADD={r_a0['mean_add_vocap']} ADD-S={r_a0['mean_adds_vocap_gt2pred']} step={r_a0['step_mean_ms']}ms ovf={r_a0['tile_overflow_max']}", flush=True)
        r_a8, preds_a8, add_mm_a8 = _run_tracker_on_scene(sdir, "A8", xf, rm, sam_model, seed=args.seed)
        print(f"  [A8] ADD={r_a8['mean_add_vocap']} ADD-S={r_a8['mean_adds_vocap_gt2pred']} step={r_a8['step_mean_ms']}ms ovf={r_a8['tile_overflow_max']} ver_acc={r_a8['verifier_accepts']}/{r_a8['verifier_calls']}", flush=True)

        mp4_path = args.out_dir / f"{sid}_isaac_sim_A8.mp4"
        tiles = _render_overlay_mp4(sdir, preds_a8, add_mm_a8, "A8", r_a8, mp4_path, ffmpeg_bin)
        while len(tiles) < 4:
            tiles.append(np.zeros((270, 420, 3), dtype=np.uint8))
        sheet_rows.append(np.hstack(tiles[:4]))
        results[sid] = {"A0": r_a0, "A8": r_a8, "preview_mp4": mp4_path.name, "preview_mp4_mib": round(mp4_path.stat().st_size / (1024 ** 2), 2)}

    # Build 4x4 QA contact sheet with prominent SIMULATION banner
    grid = np.vstack(sheet_rows)
    header = np.full((42, grid.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(header, "SIMULATION (Isaac Sim 5.1.0 Photorealistic PBR) - S1..S4 QA Contact Sheet (NOT real camera data)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 230, 80), 2, cv2.LINE_AA)
    contact_path = args.out_dir / "isaac_s1_s4_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), np.vstack([header, grid]), [cv2.IMWRITE_JPEG_QUALITY, 90])

    sim_bytes = sum(f.stat().st_size for f in args.sim_root.rglob("*") if f.is_file())
    out_bytes = sum(f.stat().st_size for f in args.out_dir.rglob("*") if f.is_file())
    summary = {
        "source": "isaac_sim_5_1_photorealistic_sim",
        "disclaimer": "Controlled Photorealistic Simulation (Isaac Sim 5.1.0) — NOT real camera/hardware data.",
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "sim_root_gib": round(sim_bytes / (1024 ** 3), 4),
        "sim_within_2_0_gib": (sim_bytes / (1024 ** 3)) <= 2.0,
        "previews_mib": round(out_bytes / (1024 ** 2), 2),
        "previews_under_50_mib": (out_bytes / (1024 ** 2)) < 50.0,
        "contact_sheet": contact_path.name,
        "scenes": results,
    }
    (args.out_dir / "isaac_s1_s4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_dir / 'isaac_s1_s4_summary.json'} sim={summary['sim_root_gib']}GiB previews={summary['previews_mib']}MiB", flush=True)


if __name__ == "__main__":
    main()
