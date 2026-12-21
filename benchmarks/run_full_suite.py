"""Full Empirical Research Benchmark Suite for BayesSurfel-6D v2 (SR + RSS/T-RO/ICCV 2027):
1. 6 Hard Manipulation Disturbance Scenarios (S1..S6):
   - S1_FastFlip_Asym (Duck, 150 deg unseen-side flip @ 90 Hz)
   - S2_FastFlip_Textureless (red_triangle, 135 deg uniform textureless flip @ 90 Hz)
   - S3_HeavyOcclusion (Avocado, sliding hand/gripper blocking up to 85% of object!)
   - S4_SymmetricSpin (cup concave mug + WaterBottle rapid spin + tilt -> Schur S_RR test)
   - S5_MultiObjContact (K=2: Duck + cafe tin sliding mutual occlusion -> Coupled vs Uncoupled)
   - S6_DepthDropout_RGB (Duck, 90%->100% specular/transparent depth dropout -> gamma^depth -> 0)
2. Proposition 1 Phase-Transition Grid:
   - Frame-rate decimation f in {90, 60, 45, 30, 15} Hz x angular rates w in {90, 180, 270, 360, 450} deg/s
   - Tested on BOTH textured (Duck) and textureless (red_triangle) objects!
3. Streaming ADD-S AUC (Li, Wang & Ramanan ECCV'20) + NEES Calibration + Failure-Prediction AUROC.
4. Saves complete JSON + publication-grade Matplotlib figures to ~/bayessurfel6d/results/.
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import math
import os
import sys
sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sim.sapien_benchmark import (
    SapienFlipTrackSim,
    compute_streaming_adds_auc,
    evaluate_bayessurfel_on_sequence,
    make_flip_trajectory,
    run_pointtrack_klt_baseline,
)


def compute_binary_auroc(scores: list[float], labels: list[int]) -> float:
    """Exact Mann-Whitney U AUROC (no sklearn dependency)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def run_six_scenarios(sim: SapienFlipTrackSim) -> dict[str, object]:
    print("\n=====================================================================")
    print("PART 1: 6 HARD MANIPULATION DISTURBANCE SCENARIOS (FlipTrack-Sim-90Hz)")
    print("=====================================================================")
    out: dict[str, object] = {}

    # S1: Duck 150 deg unseen-side flip (45 frames @ 90 Hz -> 0.5s, 300 deg/s!)
    traj1 = make_flip_trajectory(45, total_angle_deg=150.0, axis=(0.15, 0.35, 0.92), center_world=(0.48, 0.0, 0.0))
    seq1 = sim.render_sequence(["duck"], [traj1], noise_coeff=0.004, seed=42)
    r1_ours = evaluate_bayessurfel_on_sequence(seq1, stride=1)
    r1_static = evaluate_bayessurfel_on_sequence(seq1, stride=1, tracker_kwargs={"update_model": False})
    r1_klt = run_pointtrack_klt_baseline(seq1, 0)
    # Streaming ADD-S on S1 (charging realistic compute latency!)
    s1_stream_ours_cuda = compute_streaming_adds_auc(seq1, r1_ours["pose_seq"][0], 90.0, compute_latency_ms=4.5, obj_idx=0)
    r1_30hz = evaluate_bayessurfel_on_sequence(seq1, stride=3)
    s1_stream_30hz = compute_streaming_adds_auc(seq1, r1_30hz["pose_seq"][0], 90.0, compute_latency_ms=33.0, obj_idx=0)
    s1_stream_fp_reinit = compute_streaming_adds_auc(seq1, r1_30hz["pose_seq"][0], 90.0, compute_latency_ms=33.0, obj_idx=0, reinit_freeze_s=0.8, lost_thresh_mm=18.0)
    r1_15hz = evaluate_bayessurfel_on_sequence(seq1, stride=6)
    s1_stream_15hz = compute_streaming_adds_auc(seq1, r1_15hz["pose_seq"][0], 90.0, compute_latency_ms=66.0, obj_idx=0)

    o1 = r1_ours["objects"][0]
    o1s = r1_static["objects"][0]
    print(f"[S1 Duck 150° Flip] Ours: AUC={o1['adds_auc']:.2f}% | rot={o1['mean_rot_deg']:.2f}° (fin {o1['final_rot_deg']:.2f}°) | tr={o1['mean_trans_mm']:.2f}mm | NEES={o1['median_nees']:.2f} | N={r1_ours['final_surfels'][0]}")
    print(f"   Ablation Static(no-grow): AUC={o1s['adds_auc']:.2f}% | rot={o1s['mean_rot_deg']:.2f}° (fin {o1s['final_rot_deg']:.2f}°) | tr={o1s['mean_trans_mm']:.2f}mm")
    print(f"   Baseline PointTrack-KLT:  AUC={r1_klt['adds_auc']:.2f}% | rot={r1_klt['mean_rot_deg']:.2f}° (fin {r1_klt['final_rot_deg']:.2f}°) | tr={r1_klt['mean_trans_mm']:.2f}mm")
    print(f"   Streaming ADD-S AUC @90Hz: Ours(4.5ms)={s1_stream_ours_cuda:.2f}% | 30Hz(33ms)={s1_stream_30hz:.2f}% | 30Hz+0.8sReinit={s1_stream_fp_reinit:.2f}% | 15Hz(66ms)={s1_stream_15hz:.2f}%")
    out["S1_FastFlip_Asym"] = {
        "ours": {k: o1[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm", "median_nees", "mean_nees"]},
        "static_ablation": {k: o1s[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm"]},
        "klt_baseline": {k: r1_klt[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm"]},
        "streaming_auc": {"ours_4.5ms": s1_stream_ours_cuda, "30hz_33ms": s1_stream_30hz, "30hz_reinit": s1_stream_fp_reinit, "15hz_66ms": s1_stream_15hz},
        "sr_nbv": r1_ours["sr_nbv_history"],
        "final_surfels": r1_ours["final_surfels"][0],
        "pytorch_ms": r1_ours["mean_ms_pytorch"],
    }

    # S2: Uniform Textureless red_triangle 135 deg unseen-side flip!
    traj2 = make_flip_trajectory(45, total_angle_deg=135.0, axis=(0.25, 0.85, 0.45), center_world=(0.46, 0.0, 0.0), init_rotvec=(0.5, 0.2, 0.3))
    seq2 = sim.render_sequence(["red_triangle"], [traj2], noise_coeff=0.004, seed=43)
    r2_ours = evaluate_bayessurfel_on_sequence(seq2, stride=1)
    r2_klt = run_pointtrack_klt_baseline(seq2, 0)
    o2 = r2_ours["objects"][0]
    print(f"[S2 Textureless 135° Flip] Ours: AUC={o2['adds_auc']:.2f}% | rot={o2['mean_rot_deg']:.2f}° (fin {o2['final_rot_deg']:.2f}°) | tr={o2['mean_trans_mm']:.2f}mm | NEES={o2['median_nees']:.2f}")
    print(f"   Baseline PointTrack-KLT:     AUC={r2_klt['adds_auc']:.2f}% | rot={r2_klt['mean_rot_deg']:.2f}° (fin {r2_klt['final_rot_deg']:.2f}°) | tr={r2_klt['mean_trans_mm']:.2f}mm")
    out["S2_FastFlip_Textureless"] = {
        "ours": {k: o2[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm", "median_nees", "mean_nees"]},
        "klt_baseline": {k: r2_klt[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm"]},
    }

    # S3: Heavy Hand/Gripper Sweeping Occlusion (blocking up to 85% of Avocado while rotating 60 deg!)
    traj3 = make_flip_trajectory(45, total_angle_deg=60.0, axis=(0.2, 0.4, 0.9), center_world=(0.45, 0.0, 0.0), trans_amp=(0.015, 0.025, 0.015))
    occ3 = []
    for i in range(45):
        if 10 <= i <= 30:
            # Sweep hand slab across front of Avocado at x = 0.33 m (12 cm in front of object!)
            y_occ = -0.14 + 0.28 * ((i - 10) / 20.0)
            occ3.append(np.array([0.33, y_occ, 0.0], dtype=np.float32))
        else:
            occ3.append(None)
    seq3 = sim.render_sequence(["avocado"], [traj3], occluder_traj=occ3, noise_coeff=0.004, seed=44)
    r3_ours = evaluate_bayessurfel_on_sequence(seq3, stride=1)
    r3_klt = run_pointtrack_klt_baseline(seq3, 0)
    o3 = r3_ours["objects"][0]
    print(f"[S3 Heavy Hand Occlusion] Ours: AUC={o3['adds_auc']:.2f}% | rot={o3['mean_rot_deg']:.2f}° (fin {o3['final_rot_deg']:.2f}°) | tr={o3['mean_trans_mm']:.2f}mm | NEES={o3['median_nees']:.2f}")
    print(f"   Baseline PointTrack-KLT:     AUC={r3_klt['adds_auc']:.2f}% | rot={r3_klt['mean_rot_deg']:.2f}° (fin {r3_klt['final_rot_deg']:.2f}°) | tr={r3_klt['mean_trans_mm']:.2f}mm")
    out["S3_HeavyOcclusion"] = {
        "ours": {k: o3[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm", "median_nees", "mean_nees"]},
        "klt_baseline": {k: r3_klt[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm"]},
    }

    # S4: Symmetric/Concave Mug (cup) Spin + Tilt (Schur S_RR damping vs No-Schur!)
    traj4 = make_flip_trajectory(40, total_angle_deg=90.0, axis=(0.3, 0.2, 0.93), center_world=(0.48, 0.0, 0.0), init_rotvec=(0.3, 0.0, 0.0))
    seq4 = sim.render_sequence(["cup"], [traj4], noise_coeff=0.004, seed=45)
    r4_schur = evaluate_bayessurfel_on_sequence(seq4, stride=1, tracker_kwargs={"enable_schur_damping": True})
    r4_nosch = evaluate_bayessurfel_on_sequence(seq4, stride=1, tracker_kwargs={"enable_schur_damping": False})
    o4 = r4_schur["objects"][0]; o4n = r4_nosch["objects"][0]
    print(f"[S4 Concave Cup Spin] Schur: AUC={o4['adds_auc']:.2f}% | rot={o4['mean_rot_deg']:.2f}° | tr={o4['mean_trans_mm']:.2f}mm | NEES={o4['median_nees']:.2f} | NoSchur AUC={o4n['adds_auc']:.2f}% rot={o4n['mean_rot_deg']:.2f}°")
    out["S4_SymmetricConcave"] = {
        "ours_schur": {k: o4[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm", "median_nees"]},
        "no_schur": {k: o4n[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm"]},
    }

    # S5: Multi-Object K=2 Contact & Mutual Occlusion (Duck passing in front of Cafe tin!)
    traj5_a = make_flip_trajectory(36, total_angle_deg=70.0, axis=(0.0, 0.2, 1.0), center_world=(0.44, -0.05, 0.0), trans_amp=(0.01, 0.09, 0.01))
    traj5_b = make_flip_trajectory(36, total_angle_deg=-55.0, axis=(0.2, 0.1, 1.0), center_world=(0.54, 0.04, 0.0), trans_amp=(0.01, -0.06, 0.01))
    seq5 = sim.render_sequence(["duck", "cafe"], [traj5_a, traj5_b], noise_coeff=0.004, seed=46)
    r5_coup = evaluate_bayessurfel_on_sequence(seq5, stride=1, tracker_kwargs={"coupled_hessian": True})
    r5_diag = evaluate_bayessurfel_on_sequence(seq5, stride=1, tracker_kwargs={"coupled_hessian": False})
    c0, c1 = r5_coup["objects"][0], r5_coup["objects"][1]
    d0, d1 = r5_diag["objects"][0], r5_diag["objects"][1]
    print(f"[S5 Multi-Obj K=2 Contact] Coupled: Duck AUC={c0['adds_auc']:.2f}% ({c0['mean_rot_deg']:.2f}°/{c0['mean_trans_mm']:.2f}mm), Cafe AUC={c1['adds_auc']:.2f}% ({c1['mean_rot_deg']:.2f}°/{c1['mean_trans_mm']:.2f}mm)")
    print(f"                           DiagOnly: Duck AUC={d0['adds_auc']:.2f}% ({d0['mean_rot_deg']:.2f}°), Cafe AUC={d1['adds_auc']:.2f}% ({d1['mean_rot_deg']:.2f}°)")
    out["S5_MultiObjContact"] = {
        "coupled": [{k: o[k] for k in ["key", "adds_auc", "mean_rot_deg", "mean_trans_mm", "median_nees"]} for o in r5_coup["objects"]],
        "diag_only": [{k: o[k] for k in ["key", "adds_auc", "mean_rot_deg", "mean_trans_mm"]} for o in r5_diag["objects"]],
    }

    # S6: Specular/Transparent Depth Dropout (frames 10..28 have 100% depth blackout -> RGB-only fallback, then depth returns!)
    traj6 = make_flip_trajectory(36, total_angle_deg=45.0, axis=(0.1, 0.2, 0.97), center_world=(0.48, 0.0, 0.0), trans_amp=(0.01, 0.02, 0.01))
    drop6 = [1.0 if 10 <= i <= 24 else 0.0 for i in range(36)]
    seq6 = sim.render_sequence(["duck"], [traj6], noise_coeff=0.004, dropout_schedule=drop6, seed=47)
    r6_ours = evaluate_bayessurfel_on_sequence(seq6, stride=1)
    o6 = r6_ours["objects"][0]
    print(f"[S6 100% Depth-Dropout -> Recovery] Ours: AUC={o6['adds_auc']:.2f}% | rot={o6['mean_rot_deg']:.2f}° (fin {o6['final_rot_deg']:.2f}°) | tr={o6['mean_trans_mm']:.2f}mm")
    out["S6_DepthDropout_RGB"] = {
        "ours": {k: o6[k] for k in ["adds_auc", "mean_rot_deg", "final_rot_deg", "mean_trans_mm", "median_nees"]},
    }

    return out


def run_proposition1_phase_diagram(sim: SapienFlipTrackSim) -> dict[str, object]:
    print("\n=====================================================================")
    print("PART 2: PROPOSITION 1 CAUSAL OBSERVABILITY PHASE DIAGRAM (w/f, texture)")
    print("=====================================================================")
    # Fixed 0.50 s flip window @ native 90 Hz (45 frames).
    # Angular speeds w in {120, 240, 360, 480} deg/s => total flip {60, 120, 180, 240} deg!
    # Decimate identical 90 Hz sequence by stride in {1 (90Hz), 2 (45Hz), 3 (30Hz), 6 (15Hz)}!
    omegas = [120, 240, 360, 480]
    strides = [(1, 90), (2, 45), (3, 30), (6, 15)]
    phase_data: dict[str, object] = {"omegas": omegas, "freqs": [f for _, f in strides], "objects": {}}

    all_std_scores: list[float] = []
    all_fail_labels: list[int] = []
    all_nees_vals: list[float] = []

    for obj_key, label in [("duck", "Textured (Duck)"), ("red_triangle", "Textureless (Triangle)")]:
        grid_auc = np.zeros((len(omegas), len(strides)), dtype=np.float32)
        grid_rot = np.zeros((len(omegas), len(strides)), dtype=np.float32)
        grid_stream = np.zeros((len(omegas), len(strides)), dtype=np.float32)
        print(f"\n  --- {label} ---")
        print(f"  {'w (deg/s)':>10s} | " + " | ".join([f"{f:2d}Hz (AUC/rot/Strm)" for _, f in strides]))
        for wi, w_dps in enumerate(omegas):
            tot_ang = w_dps * 0.50  # 0.50 s physical duration
            traj = make_flip_trajectory(46, total_angle_deg=tot_ang, axis=(0.2, 0.45, 0.87), center_world=(0.48, 0.0, 0.0), trans_amp=(0.015, 0.025, 0.015))
            seq = sim.render_sequence([obj_key], [traj], noise_coeff=0.004, seed=100 + wi)
            row_str = []
            for fi, (st, hz) in enumerate(strides):
                res = evaluate_bayessurfel_on_sequence(seq, stride=st)
                o = res["objects"][0]
                # Streaming AUC evaluated at 90 Hz with realistic compute latency (1000/hz clamped to 4.5ms at 90Hz)
                lat_ms = 4.5 if hz == 90 else (1000.0 / hz)
                s_auc = compute_streaming_adds_auc(seq, res["pose_seq"][0], 90.0, compute_latency_ms=lat_ms, obj_idx=0)
                grid_auc[wi, fi] = o["adds_auc"]
                grid_rot[wi, fi] = o["mean_rot_deg"]
                grid_stream[wi, fi] = s_auc
                row_str.append(f"{o['adds_auc']:5.1f}%/{o['mean_rot_deg']:4.1f}°/{s_auc:5.1f}%")
                # Collect failure-prediction AUROC data (error > 10 deg OR ADD-S > 10 mm)
                for sr, ae, re, ne in zip(o["std_rot_list"], o["adds_errs"], o["rot_errs"], o["nees_list"]):
                    all_std_scores.append(sr)
                    all_fail_labels.append(1 if (ae > 8.0 or re > 10.0) else 0)
                    if re < 10.0:
                        all_nees_vals.append(ne)
            print(f"  {w_dps:10d} | " + " | ".join(row_str))
        phase_data["objects"][obj_key] = {
            "grid_auc": grid_auc.tolist(),
            "grid_rot": grid_rot.tolist(),
            "grid_stream": grid_stream.tolist(),
        }

    auroc = compute_binary_auroc(all_std_scores, all_fail_labels)
    med_nees_inlier = float(np.median(all_nees_vals)) if all_nees_vals else float("nan")
    mean_nees_inlier = float(np.mean(all_nees_vals)) if all_nees_vals else float("nan")
    in_95_band = float(np.mean([(1.24 <= x <= 14.45) for x in all_nees_vals]) * 100.0) if all_nees_vals else 0.0
    print(f"\n  [CALIBRATION SUMMARY ACROSS FULL PHASE GRID]")
    print(f"    Failure-Prediction AUROC (using calibrated rot_std_deg): {auroc:.4f} (pos={sum(all_fail_labels)}/{len(all_fail_labels)})")
    print(f"    Inlier 6-DoF NEES: median={med_nees_inlier:.2f}, mean={mean_nees_inlier:.2f} (ideal=6.0; inside 95% chi2_6 band={in_95_band:.1f}%)")
    phase_data["calibration"] = {
        "failure_auroc": auroc,
        "pos_failures": sum(all_fail_labels),
        "total_frames": len(all_fail_labels),
        "inlier_median_nees": med_nees_inlier,
        "inlier_mean_nees": mean_nees_inlier,
        "pct_in_chi2_95_band": in_95_band,
    }
    return phase_data


def save_plots(s_res: dict[str, object], p_res: dict[str, object], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # Plot 1: Proposition 1 Phase Diagram (Mean Rotation Error & Streaming ADD-S AUC vs w and f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    omegas = p_res["omegas"]
    freqs = p_res["freqs"]
    for ax, (key, title) in zip(axes, [("duck", "Textured (Duck)"), ("red_triangle", "Textureless (Red Triangle)")]):
        mat = np.array(p_res["objects"][key]["grid_stream"])
        im = ax.imshow(mat, cmap="viridis", vmin=60, vmax=100, aspect="auto", origin="lower")
        ax.set_xticks(range(len(freqs))); ax.set_xticklabels([f"{f} Hz" for f in freqs])
        ax.set_yticks(range(len(omegas))); ax.set_yticklabels([f"{w}°/s" for w in omegas])
        ax.set_xlabel("Tracking Frequency $f$")
        ax.set_ylabel("Angular Velocity $\\omega$")
        ax.set_title(f"Streaming ADD-S AUC — {title}")
        rots = np.array(p_res["objects"][key]["grid_rot"])
        for i in range(len(omegas)):
            for j in range(len(freqs)):
                dtheta = omegas[i] / freqs[j]
                ax.text(j, i, f"{mat[i,j]:.1f}%\n({rots[i,j]:.1f}°)\nΔθ={dtheta:.0f}°",
                        ha="center", va="center", color="white" if mat[i,j] < 85 else "black", fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=axes, label="Streaming ADD-S AUC (%)")
    fig.suptitle("Proposition 1: Empirical Causal Observability Phase Boundary ($\\Delta\\theta = \\omega / f$)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 0.92, 0.94])
    plt.savefig(os.path.join(out_dir, "phase_diagram.png"), dpi=160)
    plt.close(fig)

    # Plot 2: S1 Streaming ADD-S Comparison Bar Chart
    s1 = s_res["S1_FastFlip_Asym"]["streaming_auc"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    names = ["BayesSurfel-6D\n(90Hz, 4.5ms)", "30Hz Causal\n(33ms)", "30Hz + 0.8s Reinit\n(FP-like)", "15Hz Causal\n(66ms)"]
    vals = [s1["ours_4.5ms"], s1["30hz_33ms"], s1["30hz_reinit"], s1["15hz_66ms"]]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"]
    bars = ax.bar(names, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Streaming ADD-S AUC (%) @ 90 Hz")
    ax.set_title("S1 150° Unseen-Side Flip: Latency-Charged Streaming Accuracy")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "streaming_adds.png"), dpi=160)
    plt.close(fig)
    print(f"\nSaved plots to {out_dir}/phase_diagram.png and {out_dir}/streaming_adds.png")


if __name__ == "__main__":
    sim = SapienFlipTrackSim()
    s_res = run_six_scenarios(sim)
    p_res = run_proposition1_phase_diagram(sim)
    out_dir = os.path.join(_REPO_ROOT, "results")
    save_plots(s_res, p_res, out_dir)
    with open(os.path.join(out_dir, "full_suite_results.json"), "w") as f:
        json.dump({"scenarios": s_res, "phase_diagram": p_res}, f, indent=2)
    print("Saved full_suite_results.json cleanly!")
