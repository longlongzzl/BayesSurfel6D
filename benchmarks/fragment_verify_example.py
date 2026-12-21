"""Minimal pure-in-memory caller example for `bayessurfel.fragment_verify`.

Demonstrates online verification without GPU, or disk I/O:
1. Two collinear occluded fragments + crossing top rod + consistent bridge view -> accepted.
2. Same fragments when the gap is observed as empty free-space -> rejected.
3. Missing bridge view -> rejected_no_bridge (while reporting occlusion_consistent=True).
"""
from __future__ import annotations

import math
import numpy as np

from bayessurfel.fragment_verify import CalibratedView, VerifyConfig, verify_fragments


def _rod(p0: tuple[float, float, float], p1: tuple[float, float, float],
         n: int = 320, r: float = 0.004, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a)
    e1 = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.8 else [1, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    s = rng.uniform(0.0, np.linalg.norm(b - a), size=n)
    th = rng.uniform(0.0, 2.0 * math.pi, size=n)
    return a + s[:, None] * d + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def _render_top(K: np.ndarray, T_wc: np.ndarray, H: int, W: int, z_floor: float,
                boxes: list[tuple[float, float, float, float, float]]) -> np.ndarray:
    z_cam = float(T_wc[2, 3])
    depth = np.full((H, W), z_cam - z_floor, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for x0, x1, y0, y1, z_top in boxes:
        d = z_cam - z_top
        xw = (xx - K[0, 2]) * d / K[0, 0] + T_wc[0, 3]
        yw = -(yy - K[1, 2]) * d / K[1, 1] + T_wc[1, 3]
        depth[(xw >= x0) & (xw <= x1) & (yw >= y0) & (yw <= y1)] = np.minimum(
            depth[(xw >= x0) & (xw <= x1) & (yw >= y0) & (yw <= y1)], d
        )
    return depth


def main() -> None:
    H, W = 160, 200
    K = np.array([[280.0, 0.0, 100.0], [0.0, 280.0, 80.0], [0.0, 0.0, 1.0]])
    T_wc = np.array([[1, 0, 0, 0.0], [0, -1, 0, 0.0], [0, 0, -1, 0.28], [0, 0, 0, 1]], float)
    frag_a = _rod((-0.055, 0.0, 0.035), (-0.012, 0.0, 0.035), seed=1)
    frag_b = _rod((0.012, 0.0, 0.035), (0.055, 0.0, 0.035), seed=2)
    frag_top = _rod((0.0, -0.050, 0.056), (0.0, 0.050, 0.056), seed=3)

    d_occ = _render_top(K, T_wc, H, W, 0.015, [
        (-0.056, -0.011, -0.004, 0.004, 0.035),
        (0.011, 0.056, -0.004, 0.004, 0.035),
        (-0.014, 0.014, -0.050, 0.050, 0.056),
    ])
    # Reference view shifted by -10 mm along X where the continuous lower rod is directly seen.
    T_cur_from_ref = np.eye(4)
    T_cur_from_ref[0, 3] = 0.010
    d_ref = _render_top(K, T_wc, H, W, 0.015, [
        (-0.066, 0.046, -0.004, 0.004, 0.035),
    ])
    cur = [CalibratedView("cam_now", d_occ, K, T_wc, depth_range=(0.07, 0.50), trajectory_id="demo")]
    ref = [CalibratedView("cam_prev", d_ref, K, T_wc, T_cur_from_view=T_cur_from_ref,
                          depth_range=(0.07, 0.50), trajectory_id="demo")]
    frags = {"frag_a": frag_a, "frag_b": frag_b, "frag_top": frag_top}

    r_ok = verify_fragments(frags, cur, ref, trajectory_id="demo", config=VerifyConfig())
    print("1. bridged:", r_ok.accepted_matches, "crossings:", [(c.pair, c.sep_3d_m) for c in r_ok.crossings])

    d_free = _render_top(K, T_wc, H, W, 0.015, [
        (-0.056, -0.011, -0.004, 0.004, 0.035),
        (0.011, 0.056, -0.004, 0.004, 0.035),
    ])
    r_free = verify_fragments({"frag_a": frag_a, "frag_b": frag_b},
                              [CalibratedView("cam_free", d_free, K, T_wc)], trajectory_id="demo")
    print("2. free_space:", r_free.accepted_matches, r_free.rejected_pairs)

    r_miss = verify_fragments(frags, cur, (), trajectory_id="demo")
    pe = next(p for p in r_miss.pairs if p.pair == ("frag_a", "frag_b"))
    print("3. missing_ref:", pe.status, "occ_consistent=", pe.occlusion_consistent, "free_refuted=", pe.free_space_refuted)


if __name__ == "__main__":
    main()
