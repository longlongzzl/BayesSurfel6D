# Repeated video replay and floating-point order

## Scope

This is an engineering intervention on the public development suite. Two
previous synchronous runs differed by 40.57 ADD points on AP13. An initial
340-frame AP13 prefix was used to test implementation. No tile exceeded
128 entries on that prefix. Two original runs disagreed. Sorting alone
and deterministic recovery each produced identical output over two passes.
Full-sequence inputs were seen in prior work. There is no claim of fresh
domain generalization.

## Hypotheses fixed before full replay

* H1. Replaying identical input leads to different geometric decisions under
  the current GPU implementation. Sorting tile entries by stable surfel ID,
  with an explicit policy in truncated tiles, reduces this disagreement.
* H2. Different **deterministic** addition orders can still change outcomes.
  Exact reproducibility under one implementation is distinct from robustness
  to numerical perturbations. We do not hypothesize an accuracy gain.
* Separate order and membership wherever there are overflows. One tile list
  belongs to exactly one object. Cross-object competition occurs later.

## Locked comparisons

Run `tile_trials.py --methods native strata --repeats 2` on all 33 sequences.
Both call the original projection and the replay diagnostic counter kernel.
Native keeps the first 128 atomically allocated entries in arrival order.
Strata sorts by surfel ID. Above 128, it rebuilds membership from projected
bounds and selects the last member of each equal-rank interval, then sorts.
Require counter 5 (membership mismatch) to be zero. If it is nonzero, this
is a failed intervention that needs a repair and a rerun. Where overflows
occur also test `order`, which sorts only retained entries, and `prefix`,
which takes the first 128 in stable ID order. Run one pass each of
`strata_71` and `strata_2486` on the same 33 sequences. These XOR keys change
the order of the retained entries only. Also report native-vs-fixed and
fixed-vs-perturbed results where no overflow occurs.

Use every frame from the historical initialization, synchronous segmentation
and estimation, no pacing or frame skipping. Per-scene seed 7291, one CPU
worker in OpenCV. The requested frame index, original RGB, depth and camera
intrinsics, and initial box or mask are hashed. Require the entire sequence of
cumulative hashes and all object identities to agree. Only after tracking,
align the relative trajectory by the first valid annotated pose. HO3D uses
the first valid projected box from annotated 3D corners, EOAT and YMT use a
first-frame object mask. Invalid or unobservable frames are excluded by the
same visibility rule on both sides. Disclose initialization. No new absolute
pose benchmark. Throughput is descriptive under concurrent GPU work.

## Endpoints

Primary is paired binary disagreement on whether translation is below 50 mm
AND angular error below 5 degrees, per jointly evaluated frame. This is a
retrospective correctness label, not authorization to actuate. First average
frames per instance, then instances per sequence, then sequences equally.
Report the paired change in disagreement, percentile interval from 20,000
whole-sequence bootstrap draws with seed 7292 and per-dataset summaries.
Object identities and domains recur. No independent frame hypothesis tests.
Secondary diagnostics include exact repeat rates, event-schedule disagreement,
first difference exceeding 0.0001 in a transform entry, relative rotation
disagreement over five degrees, difference in translation above 10 mm, and
mean correctness, ADD and ADD-S AUC (historical sampled points and direction).
Report each run, including weak cases. Keep per-frame receipts, pose and event
histories, candidate counts and timed intervals. Archive compact diagnostics
with raw archive hashes. No real robot or device interaction.
