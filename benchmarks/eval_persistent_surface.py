"""WP-7A helper summarizing Endpoint M (corrupt-write rate & 2mm surface coverage) from map_corruption_a0_a8.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(map_json: Path) -> dict:
    d = json.loads(map_json.read_text(encoding="utf-8"))
    modes = d["modes"]
    return {
        "n_eval_proposals": d["n_eval_proposals"],
        "A5_corrupt_5mm": modes["A5"]["corrupt_write_rate_gt5mm"],
        "A6_corrupt_5mm": modes["A6"]["corrupt_write_rate_gt5mm"],
        "A7_corrupt_5mm": modes["A7"]["corrupt_write_rate_gt5mm"],
        "A8_corrupt_5mm": modes["A8"]["corrupt_write_rate_gt5mm"],
        "A7_uniq_2mm_cov": modes["A7"]["unique_2mm_coverage_ratio"],
        "A8_uniq_2mm_cov": modes["A8"]["unique_2mm_coverage_ratio"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(summarize(args.inp), indent=2))


if __name__ == "__main__":
    main()
