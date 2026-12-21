"""Inventory earlier baselines before requesting new inference, without copying weights or datasets."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def fingerprint(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return dict(bytes=path.stat().st_size,sha256=h.hexdigest())


def inventory(old,assets):
    paths = ("sota_2026_literature.json","ycbmultitrack_real_baselines.json","ycbmultitrack_real_h2h.json",
             "v15_2_frozen/v15_all33_frozen.json")
    missing = [name for name in paths if not (old/name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    result = {name:fingerprint(old/name) for name in paths}
    prior = json.loads((old/paths[0]).read_text())["methods"]
    ref = next(m for m in prior if m["name"]=="Point2Pose")
    poses = {x.name:fingerprint(x) for x in sorted((old/"ycb_poses").glob("*.npy"))}
    cached = {x.name:fingerprint(x) for x in sorted(assets.glob("*.pt")) if x.is_file()}
    return dict(summaries=result,pose_files=poses,pose_counts=dict(Counter(p.split("_")[0] for p in poses)),
                published={k:ref[k] for k in ("name","arxiv","ycbmultitrack_add","ycbmultitrack_adds",
                "ycbineoat_add","ycbineoat_adds","ho3d_add","ho3d_adds")},weights=cached)


if __name__=="__main__":
    p = ArgumentParser()
    for k in ("old","weights","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    data = inventory(a.old,a.weights)
    print(data["pose_counts"],data["published"])
    payload = json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+"\n"
    if a.out.exists() and a.out.read_text()!=payload:
        raise ValueError("asset inventory changed")
    a.out.write_text(payload)
