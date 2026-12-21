# Complete tile membership under a fixed index allocation

## Hypothesis and scope

V17's integer sums address the order of contributions given a fixed set.
The chosen set still depends on surfel numbering when more than 128
projected footprints meet a tile. The XOR runs in V16 and V17 permute
traversal **after** truncation. They do not permute the underlying
allocation. Here we address both reduction order and list truncation.
The estimator, segmentation, relocalization and inter-object compositor
are unchanged. This is a follow-up on a previously studied benchmark.

For a maximum pool of 4,096 surfels a tile's 128 32-bit slots also fit its
entire binary incidence vector. Use the original list up to and including
128. If the integer count exceeds 128, recover incidence from the stored
conic bounds in a single ballot pass, validate the count, and overwrite
the unused list with the 128 words. Both the two-pass opacity/depth
calculation and the local minimum-distance test for map growth read this
same representation. Count 129 is the first dense case. No per-pixel
sorting, second global membership table or variable-length allocation
is needed. Compaction and counter overhead are not zero. The claim
concerns membership memory, not end-to-end CUDA memory or runtime.

The reduction rounds each already evaluated nonnegative term to nearest
even at scale 2^40, rejecting terms above 2^11. At most 4096 addends
give an integer at most 2^63. The absolute encoding error of a sum is at
most 2^-29 before float decoding. This proof does not cover pose accuracy,
the unstabilized rest of the tracker, estimation of a hidden surface,
or changes in compiler/GPU. No signed Hessian element is accumulated in
this code. It applies only to per-object per-pixel sums.

## Locked comparisons

* Unit controls first decode the tile bits on CPU and compare actual
  membership at boundaries through 4,096. Test relabelling by physically
  permuting all projected records in synthetic examples, including
  different depth and weights, and by explicit XOR traversal. Require
  byte identity for all three output tensors. Compare opacity with a
  float64 reference; a truncated V17 control should change under actual
  slot permutations. Check birth decisions with a unique disqualifying
  neighbour at the end of a spilling list. Inject a wrong count.
* Before full sequences, two smoke prefixes (AP13 and mustard easy, 160
  frames each) check sparse and dense paths. Use all 33 complete sequences
  for the test, with exactly the same data, prompts, random seed, models,
  synchronization and frame counters as V17. Counter four in human
  numbering measures restored excess incidence under V18, discarded
  incidence under V17. Traverse the full set in native or alternate orders
  71 and 2486. Test identity of poses, events and counts on the same GPU.
  The sequence-level check is a traversal intervention. It does not
  renumber the whole map or guarantee invariance of the other kernels.
* Verify identical RGB-D receipts for every frame. Check the first
  pose/event difference against V17 relative to the first observed
  overflow on either path. Report every unexpected prefix change. Log the
  fraction of tiles promoted, recovered items and frames affected. Compare
  sequence-mean ADD AUC, ADD-S AUC and 5 cm / 5 degree success with V17,
  both native float32 replays and V16. Recompute detached scores with
  the historical evaluator and its point sample. Do not compare them
  numerically to full-surface matched-mask metrics without relabelling.
  Bootstrap 20,000 times over sequences. Accuracy is diagnostic.
* An exploratory diagnostic measures disagreement between full-set and
  capped estimates using the common first visible depth anchor, following
  the earlier 10 mm / 5 degree score. At 80% retained frames compare
  V18 risk ordered by this score with speed and state. Handle ties by
  fractional selection. Also report failures with the score at most one
  and with identical poses. Invariance is not a correctness certificate.
  No ground-truth pose or symmetry is used by these scores. They require
  two online trajectories and offline sorting for coverage.
* Running times under concurrent simulation and deliberate pauses are
  excluded from performance claims. Measure separate isolated speed tests
  before drawing efficiency conclusions.
