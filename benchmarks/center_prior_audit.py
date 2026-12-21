"""Detached evaluation of frame-zero alternatives under identical V21 motion."""
import hashlib
import json
from pathlib import Path
import os
import numpy as np


def load(folder, key):
    path = folder/(key+".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["archive"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"changed prediction in {folder}")
    return dict(np.load(path))


def summary(err):
    return dict(n=len(err), median=np.median(err, axis=0).tolist(),
                mean=np.mean(err, axis=0).tolist(),
                p95=np.quantile(err, .95, axis=0).tolist(),
                within20=np.sum(err < 20., axis=0).tolist(),
                wins=int(((err[:, 0] >= 20) & (err[:, 1] < 20)).sum()),
                losses=int(((err[:, 0] < 20) & (err[:, 1] >= 20)).sum()))


def alternatives(m):
    """Recompute the discarded shallow-depth heuristic from saved online measurements only."""
    t = np.array(m["pose"])[:3,3]
    alt = t.copy()
    if m["cap"] and "partial_depth" in m["flags"]:
        normal = np.array(m["plane"][:3])
        ray = t-normal*(t@normal)
        ray /= max(1.e-9, np.linalg.norm(ray))
        width = max(m["visible_span"][:2])
        alt += ray*max(0., .4*width - (t-m["median"])@ray)
    return np.stack([t, alt])


def compare(root, cache, rows):
    table = []
    all_errors = []
    by_stream = {}
    for i, r in enumerate(rows):
        name = r["name"]
        key = name+"__causal"
        obj = json.loads((root/"ym_inputs"/(name+".json")).read_text())["objects"]
        j = obj.index(r["object"])
        truth = np.load(root/"ym_eval_only"/f"{name}_{j}.npz")
        ids, y = truth["ids"], truth["y"]
        assert len(ids) == r["N"] and ids[0] == 0 and np.all(np.diff(ids)>0)
        # Recover the CAD box centre only in the reference coordinate system.
        offset = y[0,:3,:3].T @ (r["reference"]-y[0,:3,3])
        center = y[:,:3,:3] @ offset + y[:,:3,3]
        first = json.loads((root/"ym_init1"/(key+".json")).read_text())["items"][j]
        initial = alternatives(first)
        t = load(root/"ym_v21", key)["poses"][ids, j]
        if cache:
            with np.load(Path(cache)/(name+".npz")) as pred:
                np.testing.assert_allclose(t, pred["p"][0, ids, j], atol=1e-6, rtol=0)
                np.testing.assert_allclose(initial,[pred[k][j] for k in ("init","prior")],atol=1e-7)
        np.testing.assert_allclose(t[0], np.eye(4), atol=1e-6)
        np.testing.assert_allclose(initial[0], np.asarray(r["record"]["pose"])[:3,3], atol=1e-7)
        est = initial @ t[:,:3,:3].transpose(0,2,1) + t[:,None,:3,3]
        e = 1000 * np.linalg.norm(est-center[:,None], axis=2)
        t20 = load(root/"ym_v20", key)["poses"][ids, j]
        e20 = 1000 * np.linalg.norm(t20[:,:3,:3]@initial[0]+t20[:,:3,3]-center,axis=1)
        assert abs(np.median(e20)-r["medians"][1]) < .002
        assert abs(e[0,0]-r["first"][1]) < .002
        by_stream.setdefault(name, []).append(e)
        all_errors.append(e)
        table.append(dict(index=i+1, sequence=r["index"], slot=j,
                          changed=not np.array_equal(*initial), first=e[0].tolist(),
                          shift_mm=float(1000*np.linalg.norm(initial[0]-initial[1])),
                          depth_mm=r["reference_depth_mm"], table_mm=r["reference_min_table_mm"],
                          **summary(e)))
    errors = np.concatenate(all_errors)
    assert len(by_stream)==11 and len(table)==19 and len(errors)==24848
    first = np.array([e[0] for e in all_errors])
    per_stream = [np.mean(np.concatenate(metrics) < 20, axis=0) for metrics in by_stream.values()]
    return dict(first=summary(first), score=summary(errors), rows=table,
                sequence_within20=np.mean(per_stream,axis=0).tolist(),
                sequence_delta=np.diff(per_stream,axis=1).ravel().tolist())


if __name__ == "__main__":
    vroot = Path(os.environ["VROOT"])
    rows = json.loads((vroot/"evidence/perception/initial_centres.json").read_text())["rows"]
    report = compare(Path(os.environ["SP"]),os.environ.get("SPAN_REPLAY"),rows)
    dst = vroot/"evidence/perception/center_prior.json"
    dst.write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    for r in report["rows"]:
        if r["changed"]:
            print(r)
    print({k:v for k,v in report.items() if k!="rows"})
