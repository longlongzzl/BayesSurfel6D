"""Compare uniform area samples from three surface constructions on identical RGB-D frames."""
from pathlib import Path
import os,json,argparse
import numpy as np
from benchmarks import tangent_trials as trials,registered_store as store
from benchmarks.shell_report import audit
from benchmarks.registered_report import COLUMNS,summarize,DIR
from benchmarks.matched_pose import digest
from benchmarks.material_report import reference
from benchmarks.fusion_score import metric


def compare(root,dest,g):
    earlier=dest/f"surface_{g}.json"
    rows=[]
    for row in json.loads(earlier.read_text())["rows"]:
        name,j=row["sequence"],row["slot"]
        path,data=store.sealed(root,g,name)
        c,v=store.sample(path,data,j,trials.prior.TARGET)
        surfaces,record=trials.read(root,g,name,j)
        assert record["origin"]==row["hash"]
        refs,ids=reference(root,root/DIR[g],name,j,g)
        assert set(ids).isdisjoint(c["frames"])
        results=row["methods"].copy()
        geometry={"surface":row["topology"]}
        for mode,s in surfaces.items():
            xyz,topo=audit(s,c)
            results[mode]=dict(n=len(xyz),frames=len(s["frames"]),
                           **{k:metric(xyz,x) for k,x in refs.items()})
            geometry[mode]=topo
        rows.append(dict(sequence=name,slot=j,state=row["state"],record=record,
                         methods=results,geometry=geometry))
        t="mesh" if g=="hand" else "depth"
        print(g+str(len(rows)),*[round(results[k][t]["f5"][2],2) for k in results],
              *[round(v["main_percent"],1) for v in geometry.values()],flush=True)
    assert len(rows)==dict(ym=19,eoat=9,hand=13)[g]
    doc=dict(group=g,columns=COLUMNS,summary=summarize(rows),rows=rows,prior=digest(earlier),
        code=trials.code()+[digest(__file__)],units="mm and percent",
        notes="Unfitted frame-zero surface audit with 75,000 area samples per mesh. "
           "Depth 6 mod 12 held out of reconstruction, tracker saw all frames. "
           "HO3D CAD only, four motions. Provisional cases lack complete reference views. "
           "surface requires eight corners in common, rays and planes require direct centroid depth "
           "evidence in two frames. Open shells. Development results.")
    (dest/f"triangles_{g}.json").write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=DIR,required=True)
    compare(Path(os.environ["SP"]),Path(os.environ["VROOT"])/"evidence/perception",p.parse_args().group)
