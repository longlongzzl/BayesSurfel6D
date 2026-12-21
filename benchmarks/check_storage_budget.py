"""Verify WP-6 /home, /tmp, and repository disk budgets."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
EXT_ROOT = Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6"))


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    total = 0
    for f in p.rglob("*"):
        if f.is_file() and not f.is_symlink():
            total += f.stat().st_size
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gib = float(1024 ** 3)
    hope_b = dir_bytes(EXT_ROOT / "hope_video")
    dex_b = dir_bytes(EXT_ROOT / "dexycb_s1_836212060125")
    ext_total_b = dir_bytes(EXT_ROOT)
    tmp_left = list(Path("/tmp").glob("wp6_*"))
    repo_du = subprocess.check_output(
        ["du", "-sm", "--exclude=datasets", "--exclude=weights", "--exclude=third_party", "--exclude=bayessurfel/xfeat_fast", str(_REPO_ROOT)],
        text=True,
    ).split()[0]
    df_out = subprocess.check_output(["df", "-h", "/home", "/tmp"], text=True).strip()

    report = {
        "ext_root": str(EXT_ROOT),
        "hope_video_gib": round(hope_b / gib, 4),
        "dexycb_gib": round(dex_b / gib, 4),
        "ext_total_gib": round(ext_total_b / gib, 4),
        "repo_mib_excl_symlinks": int(repo_du),
        "tmp_staging_leftovers": [str(p) for p in tmp_left],
        "budgets": {
            "hope_le_3_5_gib": (hope_b / gib) <= 3.5,
            "dexycb_le_5_0_gib": (dex_b / gib) <= 5.0,
            "ext_total_le_9_25_gib": (ext_total_b / gib) <= 9.25,
            "repo_lt_100_mib": int(repo_du) < 100,
            "tmp_clean": len(tmp_left) == 0,
        },
        "df_home_tmp": df_out,
    }
    report["all_within_budget"] = all(report["budgets"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
