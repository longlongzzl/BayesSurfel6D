"""Post-hoc RGB-D review, after the pose archives have been frozen."""
import os
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from benchmarks.bank_trials import groups
from benchmarks.delivery_report import pack,SOURCES
from benchmarks.hand_run import Hand
from benchmarks.matched_masks import load_masks
from benchmarks.matched_pose import RGBD
from benchmarks.readout_report import truth,error
from benchmarks.tile_trials import suite
from benchmarks.transfer_eoat import Recorded


ROOT=Path(os.environ["SP"])
DEST=Path(os.environ["REPLAY"])/"real"
SHOTS=[
  ("can","ym","005_tomato_soup_can",0,280,356,"汤罐重新出现","第 336 帧重新定位。第 356 和 364 帧的短时核验排除了反向估计。第 399 帧后只剩短时推算，随后仍会跟丢。"),
  ("pair","ym","006_mustard_bottle_010_potted_meat_can_hard",0,1344,1479,"多物体交叉遮挡","同一画面有多个运动物体。只跟踪芥末瓶，检查重新出现时的朝向和物体中心。"),
  ("grip","eoat","tomato_soup_can_yalehand0",0,288,370,"转动中的圆柱罐","圆柱体转动时，外框很相似。对照指向同一个框角的箭头，单独检查旋转误差。"),
  ("hand","hand","SM1",0,444,496,"手持转动与短暂跳变","短时核验和较早的参考帧交替起作用。第 496、500、508 帧可以检查方向是否连续。"),
  ("drift","hand","SM1",0,730,844,"局部遮挡与漂移","第 805 帧恢复较好。第 844 帧运动推算改善了位置，旋转仍超出 10°。最后一段跟踪仍然不稳定。"),
]
LENGTH=168
FPS=24
DATASETS={"ym":"YCBMultiTrack-Real","hand":"HO3D","eoat":"YCBInEOAT"}
STATE=("首帧","首帧复核通过","短时图像核验","参考帧重定位","运动推算","沿用纠正量","原跟踪 · 未复核")


@lru_cache(maxsize=1)
def scene(group,name,slot):
    out,kinds,age,d,h=pack(ROOT,group,name)
    seq=(RGBD(Path(suite.ROOT_YMT)/name) if group=="ym" else
         Hand(ROOT/"hand_test/prompts",name) if group=="hand" else Recorded(name))
    masks,note=load_masks(seq,name,ROOT/groups(group)[1],"causal")
    assert note["causal"]==h["inputs"]
    # Reference geometry is for rendering and evaluation only.
    ids,y=list(truth(ROOT,group,name))[slot]
    if group=="ym":
        raw=suite.YCBMultiTrackSequence(str(Path(suite.ROOT_YMT)/name),suite.ROOT_MODELS)
        pts=raw.model_pts[raw.objects[slot]]
    elif group=="hand":
        from bayessurfel.ho3d_eval import HO3DSequence
        raw=HO3DSequence(str(Path(suite.ROOT_HO3D)/name),suite.ROOT_MODELS)
        pts=raw.model_pts
    else:
        raw=suite.YCBInEOATSequence(str(Path(suite.ROOT_EOAT)/name),suite.ROOT_MODELS)
        pts,_,_=suite.deterministic_centered_model_pts(raw)
    corners=np.array(list(product(*np.stack([pts.min(0),pts.max(0)]).T)))
    trajectories=[d[t]["poses"][:,slot] for t in ("primary","bounded","short")]+[out[:,slot]]
    ev=np.stack([error(p,y,ids) for p in trajectories],1)
    tracks=[p@np.linalg.inv(p[0])@y[0] for p in trajectories]
    truth_at=dict(zip(ids,y))
    errors=dict(zip(ids,ev[:,:,:2]))
    return seq,masks,corners,tracks,truth_at,errors,kinds[:,slot],age[:,slot]


def info(item):
    tag,g,name,j,start,poster,title,description=item
    camera,masks,box,tracks,gt,err,state,age=scene(g,name,j)
    rows=[]
    for i in range(start,start+LENGTH):
        r=dict(i=i,source=SOURCES[state[i]],label=STATE[state[i]],age=int(age[i]))
        if i in gt:
            r["errors"]=err[i].round(3).tolist()
        rows.append(r)
    return dict(tag=tag,dataset=DATASETS[g],sequence=name,slot=j,start=start,poster=poster,
                title=title,text=description,rows=rows)
