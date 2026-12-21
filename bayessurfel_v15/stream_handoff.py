"""Explicit CUDA producer/consumer ordering and allocator lifetime protection."""
from collections.abc import Mapping
import torch


def _record(value, stream):
    if isinstance(value, torch.Tensor) and value.is_cuda:
        value.record_stream(stream)
    elif isinstance(value, Mapping):
        for item in value.values():
            _record(item, stream)
    elif isinstance(value, (tuple,list)):
        for item in value:
            _record(item, stream)


def seal(job, device):
    # Record after all copies, including the final clone of a result.
    job["_producer"] = torch.cuda.current_stream(device).record_event()
    return job


def acquire(job, stream):
    stream.wait_event(job["_producer"])
    _record(job, stream)
    return job


def publish_masks(manager, masks, active, metadata, frame):
    """Publish an immutable mask snapshot. Readers never race an in-place writer."""
    prev = manager._latest_masks_gpu
    writer = torch.cuda.current_stream(manager.device)
    writer.wait_event(manager._snapshot_ready)
    prev.record_stream(writer)
    fresh = prev.clone()
    for m in active:
        fresh[m].copy_(masks[m])
        manager._latest_meta[m] = metadata[m]
        manager._latest_frame[m] = frame
    manager._latest_masks_gpu = fresh
    manager._snapshot_ready = writer.record_event()


def read_masks(manager):
    reader = torch.cuda.current_stream(manager.device)
    reader.wait_event(manager._snapshot_ready)
    manager._latest_masks_gpu.record_stream(reader)
    return manager._latest_masks_gpu


def clear_stale_silhouettes(distances, fresh_ids):
    """A zero distance disables the CUDA silhouette term even if a carried mask remains valid."""
    if fresh_ids:
        # Full zeroing is one coalesced pass. Fresh geometries are filled immediately afterwards.
        distances.zero_()
    return bool(fresh_ids)


def consistent_large_rotation(result, rows, calc_inliers):
    """Only accept delayed large-turn proposals with independent current-frame support."""
    def scores(row):
        vis, tight, occ, bg, dz, c, l, mask = map(float,row)
        return .52*max(-.25,c)+.48*max(-.25,l), calc_inliers(vis,tight,occ,mask)

    a,b = rows
    photo0, inlier0 = scores(a)
    photo1, inlier1 = scores(b)
    return bool(result["n_rm"] >= 140 and result["cert_rm"] >= .22
                and b[1]>=24 and b[4]<.010 and b[7]>=max(.45,.65*a[7]) and b[3]<=a[3]+.16
                and (photo1>=photo0+.14 or inlier1>=inlier0+.12))
