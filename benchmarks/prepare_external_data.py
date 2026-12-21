"""WP-6 external dataset manifest & integrity verifier (HOPE-Video + DexYCB S1 1-cam).

Downloads are intentionally staged one archive at a time on /tmp (never stored in the repo)
and extracted selectively into BAYESSURFEL_EXT_DATA (default: ~/datasets/external_wp6).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

EXT_ROOT = Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6"))

HOPE_ARCHIVES = [
    {"filename": "hope_meshes_eval.zip", "drive_id": "1Y6Jo7EVM0ANjcWmYOKdGy7LWpld1VWfc", "md5": "619ee0142016369554e26592d0368a78", "dest": "meshes/eval"},
    {"filename": "hope_video_scene_0000.zip", "drive_id": "1PVYp08FShW_J0Z6lgPlsb8iUqruOg7sn", "md5": "02bbfcdd9f610d638ec26ddd607777fb", "dest": "hope_video/scene_0000"},
    {"filename": "hope_video_scene_0001.zip", "drive_id": "1-UB4AZVFr7g2nICI6vUeYDKSc5Od0sAv", "md5": "6cf92484944f338f86335a2018e4cb9e", "dest": "hope_video/scene_0001"},
    {"filename": "hope_video_scene_0002.zip", "drive_id": "15D6TXMRlHzL5IGjwvGObYJQ7fiTyPys_", "md5": "4d844a48ba961f7ced07a5af8549e50", "dest": "hope_video/scene_0002"},
    {"filename": "hope_video_scene_0003.zip", "drive_id": "10Zcu0c7n9OjGHLdIU3IGlqakDFYs_e6S", "md5": "125c6e388101ee4d5ac1fd0740fef560", "dest": "hope_video/scene_0003"},
    {"filename": "hope_video_scene_0004.zip", "drive_id": "1Gwwk77VdYvnbnaHQ6x5GPyEgIr3rZrSD", "md5": "6a7e42ac6f272c782f93ff23b0df3f4e", "dest": "hope_video/scene_0004"},
    {"filename": "hope_video_scene_0005.zip", "drive_id": "12ZIA_31M1UyaYdP8p_1mxZyaa0hggHRt", "md5": "26a4dfeac6f1299481c449b21c2f4e28", "dest": "hope_video/scene_0005"},
    {"filename": "hope_video_scene_0006.zip", "drive_id": "1x0e6wQI9gcMMqeZEzbVqCOqrOuj6WLbC", "md5": "0ab2e32f924a1477beebf8f4d947338b", "dest": "hope_video/scene_0006"},
    {"filename": "hope_video_scene_0007.zip", "drive_id": "15HtOzfy8v2V5IXKU6s4H_6nR3TjagOA-", "md5": "ce5066e41b2c88f609c928ff5b010109", "dest": "hope_video/scene_0007"},
    {"filename": "hope_video_scene_0008.zip", "drive_id": "1VAi4ScMSkTDY4Q6cuYje9OI_G6ko8kJi", "md5": "df522b2090e0ce53947d59072405376c", "dest": "hope_video/scene_0008"},
    {"filename": "hope_video_scene_0009.zip", "drive_id": "1BZbQDV0Dzm4YeVASKPNGkm6R4EMIYkYB", "md5": "708a02b3f5c15c68a4b3978a0065e908", "dest": "hope_video/scene_0009"},
]

DEXYCB_ARCHIVES = [
    {"filename": "calibration.tar.gz", "drive_id": "1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ", "md5": "adc6a643d15805af588e13e870bca4ba", "dest": "calibration"},
    {"filename": "models.tar.gz", "drive_id": "1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM", "dest": "models"},
    {"filename": "bop.tar.gz", "drive_id": "1CPqLjsaYNjE3xSJbuWmqaMsGvyGIxiKL", "dest": "bop"},
    {"filename": "20201002-subject-08.tar.gz", "drive_id": "1GTNZwhWbs7Mfez0krTgXwLPndvrw1Ztv", "dest": "20201002-subject-08", "select_cam": "836212060125"},
    {"filename": "20201015-subject-09.tar.gz", "drive_id": "1j0BLkaCjIuwjakmywKdOO9vynHTWR0UH", "dest": "20201015-subject-09", "select_cam": "836212060125"},
]


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(ext_root: Path) -> dict:
    gib = float(1024 ** 3)
    hope_root = ext_root / "hope_video"
    hope_scenes = []
    hv_dir = hope_root / "hope_video"
    if hv_dir.is_dir():
        for sd in sorted(p for p in hv_dir.iterdir() if p.is_dir()):
            n_rgb = len(list(sd.glob("*_rgb.jpg")))
            n_dep = len(list(sd.glob("*_depth.png")))
            n_json = len(list(sd.glob("*.json")))
            hope_scenes.append({
                "scene": sd.name,
                "n_rgb": n_rgb,
                "n_depth": n_dep,
                "n_json": n_json,
                "size_mib": round(dir_bytes(sd) / (1024 ** 2), 2),
            })
    hope_meshes = sorted(p.name for p in (hope_root / "meshes" / "eval").glob("*.obj")) if (hope_root / "meshes" / "eval").is_dir() else []

    dex_root = ext_root / "dexycb_s1_836212060125"
    cracker_pts = dex_root / "models" / "003_cracker_box" / "points.xyz"
    dex_info = {
        "has_calibration": (dex_root / "calibration").is_dir(),
        "has_models": (dex_root / "models").is_dir(),
        "cracker_box_points_xyz_exists": cracker_pts.is_file(),
        "cracker_box_points_xyz_sha256": sha256_file(cracker_pts) if cracker_pts.is_file() else None,
        "subjects_present": sorted(
            p.name for p in dex_root.iterdir() if p.is_dir() and p.name.startswith("2020")
        ) if dex_root.is_dir() else [],
        "selected_cam_serial": "836212060125",
        "size_gib": round(dir_bytes(dex_root) / gib, 4),
    }

    return {
        "ext_root": str(ext_root),
        "hope_video": {
            "source_repo": "swtyree/hope-dataset@621d855f/setup.json",
            "archives": HOPE_ARCHIVES,
            "extracted_meshes_count": len(hope_meshes),
            "extracted_scenes": hope_scenes,
            "total_frames": sum(s["n_rgb"] for s in hope_scenes),
            "size_gib": round(dir_bytes(hope_root) / gib, 4),
        },
        "dexycb_s1_836212060125": {
            "archives": DEXYCB_ARCHIVES,
            "extracted": dex_info,
        },
        "total_ext_gib": round(dir_bytes(ext_root) / gib, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=EXT_ROOT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = build_manifest(args.ext_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
