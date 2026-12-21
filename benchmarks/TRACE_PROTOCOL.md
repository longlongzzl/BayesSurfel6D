# Separating list truncation and numerical order in closed-loop tracking

Development test, locked after identifying a large historical ADD change in
AP13 and counting all tile incidences on the 33 sequences. The paired V18
accuracy results and these traced runs have yet to be evaluated. We use
full AP13 (1,616 frames) and 005_tomato_soup_can_008_pudding_box_hard
(1,587 frames). The latter had the most excess incidence among multi-object
sequences in the first V15 replay (181,764). The choices intentionally seek
failures. They do not estimate an incidence rate across arbitrary scenes.

## Intervention

Use the same prompts, original object order, RGB-D bytes, frame indices,
seed, precision, pose estimator, refresh and lifecycle of complete_trials.
Block after every step. Use three fresh tracker initializations per method
and scene. Rotate execution order, without changing object identities.

* Native V15 atomically appends into the original 128-word lists.
* Wide floating point retains the same atomic append and the original
  float32 mathematical expressions, including the birth test. Allocate
  4,096 words per tile. Above 128 gather terms directly from projected
  records in append order. At lower occupancy use the original shared-memory
  loops. No list sorting. A change in allocation can itself change atomic
  scheduling. This control is diagnostic and has no memory advantage.
* V18 uses the full membership set, encoded in the original 128 words, and
  integer sums. Its paired intervention XORs all candidate traversal keys by
  2,486. The traversal test keeps global surfel IDs and neural features
  intact. The separate operator tests permute actual projected records.

Instrument every projection and likelihood launch with compact device-side
fingerprints of the active projected records, counts, member set, ordered
list and maps. Ignore stale list suffixes and inactive projected bytes.
Record per-launch overflow counts, first differences, per-frame poses,
events, counters and RGB-D history digests. Device fingerprints can collide.
Only equality of raw saved outputs means byte identity. Neural features
are recomputed by the normal offline loop. The instrumentation changes
scheduling, so no timing claims are derived from these runs.

## Interpretation

For each pair of repeats record the first unequal projection, membership,
order, likelihood, event and pose. A disagreement before any overflow is
evidence against attributing the entire failure to truncation. A change in
upstream data before a change in likelihood prevents localizing the onset
to the tile reduction. A first divergence can be amplified, cancelled or
followed by new divergences. It does not establish a unique cause of the
final accuracy change. If V18 repeats or the XOR pair differ, restrict the
reproducibility claim to the verified operator and name every exception.
Compare the sequence ranges and means of ADD and ADD-S with the historical
evaluator. Do not call determinism lossless if accuracy decreases. No
result licenses claims of device-independent determinism, correctness of
object identities or universal accuracy.
