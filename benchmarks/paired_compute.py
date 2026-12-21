"""Paired compute controls for RGB-D tracking. Ground-truth poses enter the evaluator only."""
import argparse
from dataclasses import replace
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmarks import eval_v15_all33_frozen as suite
from bayessurfel_v15.scheduler_v15 import DynamicMultiObjectScheduler

MODES = ("risk4", "cycle4", "native", "light4", "box", "cycle", "risk8", "cycle8")


class AuditScheduler(DynamicMultiObjectScheduler):
    """Intervene only on refresh cadence and choice between competing eligible requests."""
    def __init__(self, k, cfg, mode):
        if mode.endswith(("4", "8")):
            cfg = replace(cfg, sam_occ_stride=4, sam_base_stride=4, sam_calm_stride=4)
        super().__init__(k, cfg)
        self.mode = mode
        self.pointer = 0
        self.slots = []
        self.sam = []
        self.contested = 0

    def choose_sam2_subset(self, frame_id, active_ids, obj_health):
        subset = super().choose_sam2_subset(frame_id, active_ids, obj_health)
        if subset:
            self.sam.append((int(frame_id), list(subset)))
        return subset

    def arbitrate_heavy_op(self, frame_id, rescue_requests, roma_requests):
        if self.mode == "light4" or (self.mode.endswith("8") and frame_id % 8):
            return None
        if self.mode.startswith("cycle"):
            # For K<=3 there are no per-object deferrals. Keep emergency precedence.
            # Restrict each tier to its next circular requester. Preserve all cooldowns.
            key = lambda r: (int(r["m"])-self.pointer) % self.K_obj
            rr = sorted(rescue_requests,key=key)[:1]
            rm = sorted(roma_requests,key=key)[:1]
        else:
            rr, rm = rescue_requests, roma_requests
        pick = super().arbitrate_heavy_op(frame_id, rr, rm)
        if pick is not None:
            self.pointer = (int(pick["m"])+1) % self.K_obj
            contenders = rescue_requests if pick["kind"]=="rescue" else roma_requests
            self.contested += int(len(contenders)>1)
            self.slots.append((int(frame_id), pick["kind"], int(pick["m"]), len(contenders)))
        return pick

    def summary(self):
        return {**self.stats(), "contested":self.contested, "heavy":len(self.slots),
                "sam_batches":len(self.sam), "sam_digest":digest_json(self.sam),
                "grants_digest":digest_json(self.slots)}


def digest_json(obj):
    return sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def inputs(seq):
    h = sha256(seq.K.tobytes())
    rgbd = []
    for i in range(seq.num_frames):
        rgb, depth = seq.get_rgb(i), seq.get_depth(i)
        h.update(rgb.tobytes())
        h.update(depth.tobytes())
        rgbd.append((rgb,depth))
    prompts = {}
    for m, name in enumerate(seq.objects):
        for i in range(seq.num_frames):
            if not seq.observable[name][i]:
                continue
            mask = seq.get_mask(i,name)
            if mask is not None and np.count_nonzero(mask)>=120:
                prompts.setdefault(i,{})[m] = mask
                h.update(f"{m}/{name}/{i}".encode())
                h.update(mask.tobytes())
                break
    return rgbd, prompts, h.hexdigest()


def init_objects(trk, frame, rgb, depth, masks, box):
    if not masks:
        return set()
    if box:
        boxes = {}
        for m, mask in masks.items():
            y,x = np.nonzero(mask)
            boxes[m] = (int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1)
        return {m for m in masks if trk.initialize_object(
                m,rgb,depth,None,frame_id=frame,bbox_xyxy=boxes[m])}
    batch = len(masks)>1
    seed = trk.sam_mgr.init_objects_from_masks(
        {m:a.copy() for m,a in masks.items()},rgb,frame_id=frame,depth_m=depth) if batch else masks
    return {m for m in masks if trk.initialize_object(
        m,rgb,depth,seed[m].copy(),frame_id=frame,init_sam2=not batch)}


def track(K, count, frames, prompts, models, mode):
    torch.manual_seed(2026)
    np.random.seed(2026)
    cfg = suite.V15Config(sync_events=True, use_event_sam2=True, use_roma_fallback=mode!="light4")
    trk = suite.BayesSurfelV15Tracker(K,*frames[0][0].shape[:2], K_obj=count,cfg=cfg,**models)
    trk.scheduler = AuditScheduler(count,trk.scheduler.cfg,mode)
    preds = [{} for _ in range(count)]
    active = set()
    timings, entry, lost = [], [], [0]*count
    info = {}
    try:
        torch.cuda.synchronize()
        start = perf_counter()
        for i,(rgb,depth) in enumerate(frames):
            masks = prompts.get(i,{})
            tick = perf_counter()
            joined = init_objects(trk,i,rgb,depth,masks,mode=="box")
            for m in joined:
                preds[m][i] = np.eye(4)
            if active:
                # Frame time advances even if all initialized objects have been lost.
                poses,info = trk.step(rgb,depth,skip_obj_ids=list(masks))
                for m in active:
                    lost[m] += int(info["states"][m]=="LOST")
                    if np.isfinite(poses[m]).all():
                        preds[m][i] = poses[m].copy()
            torch.cuda.synchronize()
            if masks or active:
                (entry if masks else timings).append((perf_counter()-tick)*1000)
            active.update(joined)
        elapsed = perf_counter()-start
        counts = trk.scheduler.summary()
    finally:
        trk.close()
    return preds, dict(stats=counts, lost=lost, roma_calls=info.get("roma_calls",[]),
                       wall_s=round(elapsed,4), entry_ms=np.round(entry,3).tolist(),
                       ms=np.round(timings,3).tolist())


def score(seq,preds):
    out = []
    for m,name in enumerate(seq.objects):
        # Alignment and visibility filtering are applied after the complete tracking pass.
        visible = [i for i in range(seq.num_frames) if seq.observable[name][i]]
        assert visible
        est = preds[m]
        ids = [i for i in visible if i in est]
        err = np.ones((2,len(visible)),dtype=float)
        if ids:
            offset = seq.get_gt_pose(min(est),name)
            p = [est[i] @ offset for i in ids]
            g = [seq.get_gt_pose(i,name) for i in ids]
            a,b,_,_ = suite.compute_add_adds_batch(p,g,seq.model_pts[name])
            err[:,np.isin(visible,ids)] = np.stack([a,b])
        assert np.isfinite(err).all()
        gaps = np.where(np.diff(visible)>=6)[0]+1
        # Re-entry after at least five unobservable frames, evaluated on ten observable frames.
        gaps10 = [float(np.mean(err[1,j:j+10]<.02)) for j in gaps if j+10<=len(visible)]
        out.append(dict(name=name, n=len(visible), missed=len(visible)-len(ids),
                        add=suite.compute_bop_auc(err[0]), adds=suite.compute_bop_auc(err[1]),
                        within20=float(np.mean(err[1]<.02)), reentry=gaps10))
    return out


def write_once(dst, obj):
    blob = json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+"\n"
    if dst.exists() and dst.read_text()!=blob:
        raise ValueError(f"mismatched experiment at {dst}")
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(blob)
    tmp.replace(dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--modes",choices=MODES,nargs="+",default=list(MODES[:5]))
    parser.add_argument("--sequences",choices=suite.YMT_SEQS,nargs="+",default=suite.YMT_SEQS)
    args = parser.parse_args()
    if len(set(args.modes))!=len(args.modes):
        raise ValueError("repeated mode")
    args.out.mkdir(parents=True,exist_ok=True)
    hashes = suite.code_hashes()
    for item in (suite.BayesSurfelV15Tracker, AuditScheduler, suite.YCBMultiTrackSequence,
                 suite.GPUXFeatAnchor, suite.FastRoMaV15, suite.get_shared_fast_sam2,
                 DynamicMultiObjectScheduler):
        path = Path(inspect.getfile(item)).resolve()
        assert path.is_relative_to(Path(__file__).resolve().parents[1]), path
        digest = sha256(path.read_bytes()).hexdigest()
        assert hashes.get(path.name,digest)==digest
        hashes[path.name] = digest
    config = dict(hashes=hashes,torch=torch.__version__,cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(),modes=args.modes,sequences=args.sequences)
    write_once(args.out/"config.json",config)
    models = dict(xfeat=suite.GPUXFeatAnchor.get(device="cuda"),
                  roma=suite.FastRoMaV15.get(res=336,device="cuda"),
                  sam_model=suite.get_shared_fast_sam2(image_size=512,device="cuda"))
    for index,name in enumerate(args.sequences):
        seq = suite.YCBMultiTrackSequence(f"{suite.ROOT_YMT}/{name}",suite.ROOT_MODELS)
        if len(seq.objects)<2:
            continue
        assert len(seq.objects)<=3
        frames,prompts,digest = inputs(seq)
        shift = index % len(args.modes)
        for mode in args.modes[shift:]+args.modes[:shift]:
            dst = args.out/f"{name}__{mode}.json"
            if dst.exists():
                saved = json.loads(dst.read_text())
                assert (saved["config"],saved["input"],saved["mode"])==(digest_json(config),digest,mode)
                continue
            preds,diag = track(seq.K,len(seq.objects),frames,prompts,models,mode)
            obj = score(seq,preds)
            write_once(dst,dict(config=digest_json(config),seq=name,input=digest,mode=mode,
                                objects=obj,frames=len(frames),**diag))
            print(name,mode,"ADD/ADD-S",np.round([np.mean([o[k] for o in obj])
                  for k in ("add","adds")],2),"grants",diag["stats"]["heavy"],
                  "contested",diag["stats"]["contested"],"ms",round(np.mean(diag["ms"]),2),flush=True)
        del frames


if __name__=="__main__":
    main()
