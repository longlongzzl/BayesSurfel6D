"""D1 Clean Diagnosis & Standalone c0 Camera Stats Persistence (#163).

Writes:
  1. results/vnext_v5/v5_c0_camera_stats.json  (closes #160 audit note)
  2. results/vnext_v5/v5_d1_diagnosis.json     (EOAT inline vs async30, bleach0 84.12 vs 84.32,
                                                YMT hard3 & HO3D MPM10/AP10 dT_cam ON vs OFF vs BASE,
                                                4-row bleach0_async transport vs quarantine attribution)

Zero production edits; strictly read-only diagnostics with warn_only=False & ovf_max checks.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
import bayessurfel_v15.v5_release as v5r
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from benchmarks.eval_vnext_hard_suite import EOAT_HARD3, YMT_HARD3
from benchmarks.eval_vnext_v4 import _run_eoat_one, _run_ho3d_one, _run_ymt_one
from benchmarks.verify_vnext_v5b import run_c_dt_cam_table


def main() -> None:
    ext = Path(os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6"))
    seed = 2026
    out_dir = Path("results/vnext_v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    # 1. Standalone c0 camera stats JSON (closes #160 audit note)
    print("=== [D1.1] Standalone c0 camera stats (planar 6x6 SE(3) J^T J) ===", flush=True)
    t_c0 = time.perf_counter()
    res_c0, _ = run_c_dt_cam_table(ext, xf)
    s_hope = sum(v["counts"]["STATIC"] for v in res_c0["hope_10"].values())
    m_hope = sum(v["counts"]["MOVING"] for v in res_c0["hope_10"].values())
    u_hope = sum(v["counts"]["UNKNOWN"] for v in res_c0["hope_10"].values())
    u_info = sum(v["unknown_reasons"].get("degenerate_info_ratio", 0) for v in res_c0["hope_10"].values())
    all_i4 = (
        all(v["static_unknown_exact_i4"] for v in res_c0["hope_10"].values())
        and all(v["static_unknown_exact_i4"] for grp in ("eoat", "ho3d", "dexycb", "ymt") for v in res_c0[grp].values() if "static_unknown_exact_i4" in v)
    )
    c0_payload = {
        "protocol": "Standalone c0 v5_camera.py (planar 6x6 SE(3) J^T J, batched topk gather, single packed D2H sync)",
        "elapsed_s": round(time.perf_counter() - t_c0, 2),
        "hope_totals": {"STATIC": s_hope, "MOVING": m_hope, "UNKNOWN": u_hope, "unk_degenerate_info_ratio": u_info},
        "static_cameras_false_moving_total": res_c0["static_cameras_false_moving_total"],
        "all_i4_ok": all_i4,
        "results": res_c0,
    }
    (out_dir / "v5_c0_camera_stats.json").write_text(json.dumps(c0_payload, indent=2) + "\n")
    print(f"  SAVED v5_c0_camera_stats.json (HOPE M={m_hope}, unk_info={u_info}, static_false_M={res_c0['static_cameras_false_moving_total']}, I4={all_i4})", flush=True)

    # 2. EOAT inline vs async30 vs async_det & quarantine toggle
    print("=== [D1.2] EOAT inline vs async30 vs async_det (and bleach0 84.12 vs 84.32) ===", flush=True)
    eoat_diag = {}
    for sn in EOAT_HARD3:
        rows = {}
        for tag, cfg, paced in [
            ("inline_lean_q1", tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=True, v5_quarantine_delayed=True), False),
            ("inline_lean_q0", tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=True, v5_quarantine_delayed=False), False),
            ("inline_base",    tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=False), False),
            ("async30_lean",   tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=True, v5_lean=True, v5_paced_30hz=True), True),
            ("async_det_lean", tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=True, v5_lean=True, v5_paced_30hz=False), False),
        ]:
            r, h, _, ovf, aud = _run_eoat_one(sn, cfg, xf, rm, sam, seed, paced_30hz=paced)
            st = aud.get("v5_lean_stats") or {}
            rows[tag] = {
                "add": r["add_vocap"], "adds": r["adds_vocap"],
                "first_drift": r["first_drift_frame"], "worst_frame": r["worst_frame"], "worst_add_mm": r["worst_add_mm"],
                "ms_mean": r["step_mean_ms"], "ms_p95": r["step_p95_ms"],
                "hash": h[:16], "ovf": ovf,
                "cam": {k: int(st.get(f"cam_{k.lower()}", 0)) for k in ("STATIC", "MOVING", "UNKNOWN")} if st else None,
                "v5_rel_log_len": aud.get("v5_release_log_len", 0),
            }
            print(f"  [EOAT {sn:26s} {tag:14s}] ADD={r['add_vocap']:5.2f}/{r['adds_vocap']:5.2f} drift={r['first_drift_frame']} worst={r['worst_frame']}({r['worst_add_mm']}mm) h={h[:10]} ovf={ovf} cam={rows[tag]['cam']}", flush=True)
        eoat_diag[sn] = rows

    # 3. YMT hard 3 & HO3D MPM10/AP10: V5-Lean (dT_cam ON) vs V5-shadow (dT_cam OFF) vs BASE (#104)
    print("=== [D1.3] YMT hard 3 & HO3D MPM10/AP10 (dT_cam ON vs OFF vs BASE) ===", flush=True)
    ymt_diag = {}
    for sn in YMT_HARD3:
        rows = {}
        for tag, cfg in [
            ("base_A0",       tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=False)),
            ("v5_dt_off",     tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=False, v5_camera_shadow=False)),
            ("v5_lean_dt_on", tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=True)),
        ]:
            r, h, _, ovf, aud = _run_ymt_one(sn, cfg, xf, rm, sam, seed)
            st = aud.get("v5_lean_stats") or {}
            rows[tag] = {
                "add": r["mean_add_vocap"], "adds": r["mean_adds_vocap"],
                "per_obj": [{k: o[k] for k in ("obj", "add_vocap", "adds_vocap", "first_drift_frame")} for o in r["per_obj"]],
                "ms_mean": r["step_mean_ms"], "hash": h[:16], "ovf": ovf,
                "cam": {k: int(st.get(f"cam_{k.lower()}", 0)) for k in ("STATIC", "MOVING", "UNKNOWN")} if st else None,
            }
            print(f"  [YMT {sn[:18]:18s} {tag:13s}] ADD={r['mean_add_vocap']:5.2f}/{r['mean_adds_vocap']:5.2f} h={h[:10]} ovf={ovf} cam={rows[tag]['cam']}", flush=True)
        ymt_diag[sn] = rows

    ho3d_diag = {}
    for sn in ("MPM10", "AP10"):
        rows = {}
        for tag, cfg in [
            ("base_A0",       tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=False)),
            ("v5_dt_off",     tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=False)),
            ("v5_lean_dt_on", tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=True)),
        ]:
            r, h, _, ovf = _run_ho3d_one(sn, cfg, xf, rm, sam, seed)
            rows[tag] = {
                "add": r["add_vocap"], "adds": r["adds_vocap"],
                "first_drift": r["first_drift_frame"], "worst_frame": r["worst_frame"],
                "ms_mean": r["step_mean_ms"], "hash": h[:16], "ovf": ovf,
            }
            print(f"  [HO3D {sn:5s} {tag:13s}] ADD={r['add_vocap']:5.2f}/{r['adds_vocap']:5.2f} drift={r['first_drift_frame']} h={h[:10]} ovf={ovf}", flush=True)
        ho3d_diag[sn] = rows

    # 4. Separate V5a transport vs quarantine 4-row attribution on bleach0_async (non-paced det)
    print("=== [D1.4] bleach0_async 4-row Transport vs Quarantine attribution ===", flush=True)
    tq_rows = {}
    orig_q = v5r.quarantine_delayed_result
    orig_tr = v5r.V5ReleaseAdapter.transport_result

    def _run_tq(label: str, use_transport: bool, use_quarantine: bool) -> None:
        if not use_transport:
            def _no_tr(self, snap, fid, P_ord, P_res, **kw):
                return P_res, np.eye(4, dtype=np.float64), "ok"
            v5r.V5ReleaseAdapter.transport_result = _no_tr
        else:
            v5r.V5ReleaseAdapter.transport_result = orig_tr

        if not use_quarantine:
            def _no_q(**kw):
                d = orig_q(**{**kw, "quarantine_enabled": False})
                return d
            v5r.quarantine_delayed_result = _no_q
        else:
            def _yes_q(**kw):
                # Force quarantine even for small/non-transported delayed results
                return v5r.DelayedDisposition(
                    action="reference_only", reason="quarantine_all_delayed",
                    kind=str(kw.get("kind", "")), fid=int(kw.get("fid", 0)),
                    submit_fid=int(kw.get("submit_fid", 0)), disp_mm=0.0, rot_deg=0.0,
                )
            v5r.quarantine_delayed_result = _yes_q if not use_transport else orig_q

        try:
            cfg = tv15.V15Config(
                ablation_mode="A0", sync_events=False, use_vnext_v5=True,
                v5_lean=False, v5_paced_30hz=False, v5_quarantine_delayed=use_quarantine,
            )
            r, h, _, ovf, aud = _run_eoat_one("bleach0", cfg, xf, rm, sam, seed, paced_30hz=False)
            tq_rows[label] = {
                "use_transport": use_transport, "use_quarantine": use_quarantine,
                "add": r["add_vocap"], "adds": r["adds_vocap"],
                "first_drift": r["first_drift_frame"], "worst_frame": r["worst_frame"], "worst_add_mm": r["worst_add_mm"],
                "ms_mean": r["step_mean_ms"], "hash": h, "ovf": ovf,
            }
            print(f"  [TQ {label:22s}] ADD={r['add_vocap']:5.2f}/{r['adds_vocap']:5.2f} drift={r['first_drift_frame']} worst={r['worst_frame']}({r['worst_add_mm']}mm) h={h[:16]} ovf={ovf}", flush=True)
        finally:
            v5r.quarantine_delayed_result = orig_q
            v5r.V5ReleaseAdapter.transport_result = orig_tr

    _run_tq("1_raw_no_tr_no_q", False, False)
    _run_tq("2_transport_only", True, False)
    _run_tq("3_quarantine_only", False, True)
    _run_tq("4_transport_and_q", True, True)

    diag = {
        "protocol": "V5-Lean D1 Diagnosis (#163)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "eoat_inline_vs_async": eoat_diag,
        "ymt_dt_cam_ablation": ymt_diag,
        "ho3d_dt_cam_ablation": ho3d_diag,
        "bleach0_transport_vs_quarantine": tq_rows,
    }
    (out_dir / "v5_d1_diagnosis.json").write_text(json.dumps(diag, indent=2) + "\n")
    print(f"=== SAVED v5_d1_diagnosis.json ({diag['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
