# Baseline inventory and reuse

The earlier project stores its Point2Pose row under
`results/sota_2026_literature.json`, lines 96–111. The accompanying note
explicitly labels this a cross-publication comparison. The earlier local
research report also identifies the figures as published values. The file
digest is the same in the research notes and on the evaluation host.

| Artifact | Existing evidence | Use |
| --- | --- | --- |
| YCBMultiTrack-Real and models | Eleven sequences and nineteen instances | Reuse existing RGB, metric depth, labels, masks and meshes |
| `results/ycb_poses/` | 19 files each under bs, fp, icp and bundletrack | Preserve historical trajectories with their own initialization and evaluation conventions |
| `results/ycbmultitrack_real_baselines.json` | ICP and BundleTrack | Historical baseline |
| `results/ycbmultitrack_real_h2h.json` | BayesSurfel and FoundationPose | Historical head-to-head data |
| `results/v15_2_frozen/v15_all33_frozen.json` | Snapshot of three evaluation suites | Historical tracker version, not the new shared-input run |
| Point2Pose | Published ADD / ADD-S values in the comparison table | Attribute externally. Do not use aggregate scores for paired tests |

The prior result directory contained no identifiable Point2Pose trajectory
for the new [matched protocol](MATCHED_PROTOCOL.md). This inventory cannot
establish whether inference ran elsewhere. A stored scalar mean cannot be
reweighted by sequence, rescored with new mesh sampling, or associated with
the new, hashed causal mask stream. The paired experiment therefore evaluates
the pinned implementation and reuses completed scene predictions on restart.

Rebuild the [manifest](../../evidence/baseline_inventory.json) with
`baseline_inventory.py --old <original-results> --weights <checkpoint-dir> --out <manifest>`.
It contains names, lengths and hashes, not model weights, dataset images or
chat content. Before adding another inference run, compare the existing
per-scene input, code and prediction hashes in the matched archive.
If the input protocol matches, reuse the prediction. A scoring change only
requires the detached evaluation. A missing checkpoint is not a reason to
rerun an existing prediction.

Source for external values is the [Point2Pose paper](https://arxiv.org/abs/2604.10415).
The cited [reference runner](https://github.com/tzuyuan/point-to-pose/blob/51856226610df75e5c06e8de545bd27f7c4ba99c/experiments/ycbinisaac/run_ycbinisaac_single.py#L368-L403)
loads per-frame masks and handles evaluation alignment. Our shared input
conditions and detached scoring are disclosed separately.
