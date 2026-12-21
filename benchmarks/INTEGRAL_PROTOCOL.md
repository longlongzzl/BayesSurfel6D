# Order-independent sums in layered RGB-D tracking

Follow-up to [paired tile replay](TILE_PROTOCOL.md), after observation of
native disagreement on development videos. The unit-level GPU check at
implementation time had zero integral disagreements in 384 arbitrary
permutations. There were 300 different results under floating accumulation.
No complete sequence using integral accumulation or either XOR key had been
evaluated when defining these tests. This is a chronological development
lock. Repeated sweeps on previously seen videos cannot test domain shift.

## Controlled change

In each object and pixel, only the sums for integrated opacity, depth
weight and weighted depth change. Convert each nonnegative float32 term
to a 64-bit unsigned integer by rounding to nearest even after scaling by
2^40. Products for weighted depth are rounded once before encoding.
For at most 128 terms, each at most 2^16, the exact sum fits in 2^63 and
the accumulated encoding error is at most 128 × 2^-41 = 2^-34 in the units
of the unscaled sum. Decoding incurs float32 rounding. This bound concerns
the computed terms before decoding. It gives no bound on pose error or
on error relative to continuous rendering. Keep object compositing and
the depth-dependent weights. The reference implementation uses fast math.
Nonfinite or out-of-range terms, invalid active depth or prefactors and
inconsistent recovered counts invalidate the trajectory. These diagnostics
are checked at frame boundaries on the tested GPU.

At most 128 entries, retain arrival order. On overflow reproduce the exact
stratified membership of V16. Repeat with two fixed permutations of the
same membership (ID XOR 71 and 2486 followed by sorting). Fixed-point
reductions have established precedents in GPU simulation
([OpenMM](https://pmc.ncbi.nlm.nih.gov/articles/PMC5549999/)).
We test their effect on recurrent estimation and adaptive event schedules.

## Evaluation

* Same 33 sequences, initialization, seeds, mask policy, frame receipts
  and after-the-fact labels as the tile study. One pass per ordering using
  `integral_trials.py`. Require identical relative pose bytes, event
  histories and tile counts, for both alternate orders relative to
  arrival order. Report every failure. Repeat the first pass on all videos
  if resources allow. Compare accuracy against stratified float32 and
  native float32. Do not interpret changing the summation as a gain in
  accuracy. Shared-device times are diagnostic only.
* Secondary question for the float32 variants. Does the magnitude of
  disagreement between two deterministic orders identify frames where
  a fixed trajectory is incorrect? Form predictions using only the first
  frame and the current and past camera-relative poses. Score the V16
  stratified trajectory. Rank risk by the maximum discrepancy of this
  trajectory to either XOR replay. Divide angular discrepancy by 5 degrees
  and predicted displacement of an initial measured anchor by 10 mm,
  and take their maximum. Anchor is the coordinate-wise median point
  from the first supplied mask, or projected box for HO3D. Also report
  disagreement between two native repeats, speed since the previous
  frame using the same normalization, and tracker state alone. Never use
  annotated poses to calculate the risk score. Replays measure sensitivity,
  and require multiple tracks to be computed.
* Primary risk diagnostic is the difference in retained error between
  order sensitivity and speed at 80% retrospective coverage. Evaluate
  20/40/60/80/100% with uniform fractional inclusion of tied scores.
  The event is joint 5 cm and 5 degree failure. Average within each
  observable instance, then each sequence, then all 33 equally. Use
  20,000 paired whole-sequence bootstrap replicates, seed 7294. Report
  each dataset, and a fixed sensitivity gate of one without labels or
  retrospective quantiles. The comparison concerns ranking on the given
  stream. It does not promise calibrated probabilities, physical safety
  or free online uncertainty. Native disagreement and speed are diagnostic
  alternatives with different inference cost.
