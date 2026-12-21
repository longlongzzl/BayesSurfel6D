"""Compact inspector statistics derived from validated archives, with no raw video."""
import json,os
from pathlib import Path

base=Path(os.environ["VROOT"])/"evidence/perception"
dst=Path(os.environ["REPLAY"])/"models/Pose24.js"
d=json.loads((base/"motion24.json").read_text())
data=[]
for r,label in zip(d,["YCBMultiTrack","YCBInEOAT","HO3D"]):
    note=json.loads((base/("witness_"+r["group"]+".json")).read_text())
    assert note["online_replay"] and all(max(h["stream"]["max_abs"])<=1e-6 for h in note["measurements"].values())
    p,q,b=(note["pooled"][k] for k in ("primary","bounded","short"))
    raw,new,display=r["scored"]
    assert p["both"]==raw["both"] and b["both"]==new["both"] and sum(r["counts"])==p["n"]
    data.append(dict(label=label,n=p["n"],base=p["both"],bank=q["both"],short=b["both"],preview=display["both"],
                     before=p["jumps10"],after=b["jumps10"],screen=display["jumps10"],
                     direct=r["counts"][1],temporary=r["counts"][4]))
assert sum(x["n"] for x in data)==52434
dst.write_text("window.poseStats="+json.dumps(data,separators=(",",":"))+";\n")
print(data)