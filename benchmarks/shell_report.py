"""Detached audit of triangles, retained depth coverage, missing geometry and CAD."""
import os,argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from benchmarks import shell_trials as trial,registered_store as store
from benchmarks.registered_report import summarize,COLUMNS,DIR
from benchmarks.matched_pose import digest
from benchmarks.fusion_score import metric
from benchmarks.material_report import reference


def topology(points,f):
    # Count unique undirected edges, ambiguous winding and boundaries before rendering.
    directed=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    edges,idx,count=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    flip=np.bincount(idx.ravel(),directed[:,0]<directed[:,1])
    edge_len=np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
    matrix=coo_matrix((np.ones(len(edges)),edges.T),shape=(len(points),len(points)))
    nc,k=connected_components(matrix,directed=False)
    return k[f[:,0]],dict(components=nc,boundary=int(sum(count==1)),nonmanifold=int(sum(count>2)),
              inconsistent=int(sum((count==2)&(flip!=1))),max_edge_mm=float(edge_len.max()*1000))


def area_samples(t,area,size=75000):
    rng=np.random.default_rng(776)
    f=rng.choice(len(t),size=size,p=area/area.sum())
    bary=rng.exponential(size=(size,3))
    return (t[f]*bary[:,:,None]).sum(1)/bary.sum(1,keepdims=True)


def audit(surface,grid):
    p=surface["p"]
    f=surface["faces"]
    chosen=surface["selected"]
    h=surface["pitch"]
    assert (p.shape[1:]==f.shape[1:]==(3,) and len(f) and f.min()>=0 and f.max()<len(p)
            and np.isfinite(p).all() and len(np.unique(f))==len(p)
            and np.all(chosen[surface["cell"]]) and np.array_equal(grid["frames"],surface["frames"]))
    hits=surface["witnesses"]
    assert hits.shape==(len(f),) and 2<=hits.min()<=hits.max()<=len(grid["frames"])
    t=p[f]
    area=.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    assert np.all(area>0)
    component,topo=topology(p,f)
    assert topo["max_edge_mm"]<=np.sqrt(3.)*h*1000+.0001
    by_area=np.bincount(component,weights=area)
    xyz=area_samples(t,area)
    pts=grid["p"][chosen]
    tree=cKDTree(pts)
    gap=tree.query(p,workers=1)[0]
    np.testing.assert_allclose(gap,surface["distance"],atol=1.e-7)
    assert gap.max()<.00375
    op=tree.query(xyz,workers=1)[0]*1000
    back=cKDTree(xyz).query(pts,workers=1)[0]*1000
    topo.update(vertices=len(p),triangles=len(f),area_cm2=round(1.e4*area.sum(),3),
        main_percent=round(float(100*by_area.max()/area.sum()),4),
        tiny_percent=round(float(100*by_area[by_area<1.e-5].sum()/area.sum()),4),
        under4=round(float(100*area[hits<4].sum()/area.sum()),4),
        witness_quantiles=np.quantile(hits,[0.,.05,.5,.95,1.]).tolist(),
        sampled_to_points_mm=np.quantile(op,[.5,.95,1.]).round(5).tolist(),
        lost5=round(float(100*np.mean(back>=5.)),5))
    return xyz,topo


def report(root,dest,g):
    registered=dest/f"registered_{g}.json"
    old=json.loads(registered.read_text())
    rows=[]
    for row in old["rows"]:
        name,j=row["sequence"],row["slot"]
        s,record=trial.read(root,g,name,j)
        path,data=store.sealed(root,g,name)
        assert digest(path)==row["stamp"]
        grid,views=store.sample(path,data,j,trial.TARGET)
        refs,ids=reference(root,root/DIR[g],name,j,g)
        assert set(ids).isdisjoint(s["frames"])
        xyz,topo=audit(s,grid)
        methods={k:row["methods"][k] for k in ("original","current","current_connected")}
        assert record["samples"]==methods["current_connected"]["n"]
        methods["surface"]=dict(n=len(xyz),frames=len(s["frames"]),
               **{label:metric(xyz,ref) for label,ref in refs.items()})
        rows.append(dict(sequence=name,slot=j,methods=methods,topology=topo,**record))
        target="mesh" if g=="hand" else "depth"
        print(g+str(len(rows)),*(round(methods[k][target]["f5"][2],2) for k in methods),
              topo["main_percent"],topo["lost5"],topo["nonmanifold"],flush=True)
    assert len(rows)==dict(ym=19,eoat=9,hand=13)[g]
    doc=dict(group=g,columns=COLUMNS,summary=summarize(rows),rows=rows,registered=digest(registered),
             code=trial.code()+[digest(__file__)],units="mm and percent",
             evaluation="75,000 independent uniform area samples per surface with fixed seed. "
                "Point baselines use the actual measured points, not area resampling. "
                "All use the same frame zero gauge. No test depth or CAD enters the reconstruction. "
                "HO3D compares CAD only. Visible shells are open and are not collision solids.")
    (dest/f"surface_{g}.json").write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=DIR,required=True)
    report(Path(os.environ["SP"]),Path(os.environ["VROOT"])/"evidence/perception",p.parse_args().group)
