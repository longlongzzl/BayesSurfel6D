"""Paired real sequences. Summarize tracked objects, then scenes, retaining all raw timing samples."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


MODES = ("native","cycle","box","risk4","cycle4","light4","risk8","cycle8")
CONTRASTS = (("risk4","cycle4"),("risk8","cycle8"),("native","cycle"),
             ("native","box"),("risk4","light4"),("native","risk4"))
KEYS = ("add","adds","within20","reentry")


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def paired(d):
    """Only six independent scene units. Intervals illustrate variation across this set."""
    d = np.array(d)
    boot = np.random.default_rng(61277).choice(d,size=(40000,len(d)),replace=True)
    diffs = np.array([np.mean(sign*d) for sign in product([-1,1],repeat=len(d))])
    return dict(mean=float(np.mean(d)),ci=np.percentile(boot.mean(1),[2.5,97.5]).tolist(),
                sign_p=float(np.mean(np.abs(diffs)>=abs(d.mean())-1e-9)),delta=d.tolist(),
                leave_one_out=[float(np.mean(np.delete(d,i))) for i in range(len(d))])


def metrics(objects):
    gaps = [v for o in objects for v in o["reentry"]]
    return dict(add=float(np.mean([o["add"] for o in objects])),
                adds=float(np.mean([o["adds"] for o in objects])),
                within20=float(100*np.mean([o["within20"] for o in objects])),
                reentry=float(100*np.mean(gaps)) if gaps else None,
                gaps=len(gaps),objects=len(objects),samples=sum(o["n"] for o in objects),
                missed=sum(o["missed"] for o in objects))


def pack(roots):
    rows = {}
    configs = []
    for root in roots:
        config = read(root/"config.json")
        if configs and any(config[k]!=configs[0][k] for k in ("hashes","gpu","cuda","torch","sequences")):
            raise ValueError("different model or environment")
        for path in sorted(root.glob("*__*.json")):
            row = read(path)
            scene = rows.setdefault(row["seq"],{})
            mode = row["mode"]
            if mode in scene or mode not in config["modes"] or row["config"]!=digest(config):
                raise ValueError("repeated or unexpected experiment")
            scene[mode] = row
        configs.append(config)
    return dict(configs=configs,rows=rows)


def validate(data):
    if len(data["rows"])!=6:
        raise ValueError("YMT multi-object suite requires six scenes")
    for seq,scene in data["rows"].items():
        if set(scene)!=set(MODES):
            raise ValueError("incomplete method coverage")
        if len({row["input"] for row in scene.values()})!=1:
            raise ValueError("input mismatch")
        if len({row["stats"]["sam_digest"] for m,row in scene.items() if m.endswith(("4","8"))})!=1:
            raise ValueError("unequal fixed refresh schedule")
        ref = scene["native"]
        for mode,row in scene.items():
            if row["mode"]!=mode or row["seq"]!=seq or row["frames"]!=ref["frames"]:
                raise ValueError("different sequence")
            if (len(row["objects"]) not in (2,3) or
                [(o["name"],o["n"],len(o["reentry"])) for o in row["objects"]]!=
                [(o["name"],o["n"],len(o["reentry"])) for o in ref["objects"]]):
                raise ValueError("different masks of scored frames")
            if len(row["ms"])+len(row["entry_ms"])!=row["frames"]:
                raise ValueError("incomplete timing")
            stats = row["stats"]
            if stats["heavy"]!=sum(stats["roma_grants_per_obj"]+stats["rescue_grants_per_obj"]):
                raise ValueError("heavy count")
            if mode.endswith("8") and stats["heavy"]>(row["frames"]+7)//8:
                raise ValueError("budget exceeded")
            if mode=="light4" and stats["heavy"]!=0:
                raise ValueError("unexpected correction")
            for o in row["objects"]:
                if (not 0<=o["missed"]<=o["n"] or
                    any(not 0<=v<=1 for v in [o["within20"],*o["reentry"]]) or
                    any(not 0<=o[k]<=100 for k in ("add","adds"))):
                    raise ValueError("invalid score")


def summarize(data):
    validate(data)
    scenes = sorted(data["rows"])
    out = {}
    for m in MODES:
        rows = [data["rows"][seq][m] for seq in scenes]
        timings = np.concatenate([r["ms"] for r in rows])
        objects = [o for r in rows for o in r["objects"]]
        per = [metrics(r["objects"]) for r in rows]
        out[m] = dict(scenes=per,instance_macro=metrics(objects),
            macro={k:float(np.mean([p[k] for p in per])) for k in KEYS},
            counts={key:sum(r["stats"][key] for r in rows) for key in ("heavy","contested","sam_batches")},
            raw_frames=sum(r["frames"] for r in rows),lost=sum(sum(r["lost"]) for r in rows),
            time_ms=dict(mean=float(timings.mean()),p95=float(np.percentile(timings,95)),
                         p99=float(np.percentile(timings,99))))
    differences = {a+"-"+b:{k:paired([x[k]-y[k] for x,y in zip(out[a]["scenes"],out[b]["scenes"],strict=True)])
                            for k in KEYS} for a,b in CONTRASTS}
    return dict(input=digest(data),scenes=scenes,modes=out,contrasts=differences,
                note="Timing has concurrent workloads. Never use this run for throughput claims.")


def write(dst, obj):
    result = json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))
    if dst.exists() and dst.read_text()!=result:
        raise ValueError("refusing to replace a different result")
    dst.write_text(result)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--sources",nargs="+",type=Path)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--summary",required=True,type=Path)
    args = parser.parse_args()
    raw = pack(args.sources) if args.sources else read(args.archive)
    report = summarize(raw)
    write(args.archive,raw)
    write(args.summary,report)
    for k,v in report["contrasts"].items():
        print(k,"ADD/ADD-S/20mm/reentry",np.round([v[m]["mean"] for m in KEYS],3),
              "ADD-S CI",np.round(v["adds"]["ci"],3))
