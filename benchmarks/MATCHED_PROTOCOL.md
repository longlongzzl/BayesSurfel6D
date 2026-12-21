# Matched RGB-D inputs on YCBMultiTrack-Real

Locked before full pose runs. A nine-frame two-object smoke test checked the
interface. These public scenes have already been used in development.
This is a paired replication experiment on a shared evaluation split.

1. Use all eleven real sequences and all nineteen object instances. Each
   instance has an available mask on frame zero. Disclose the sequence counts
   and use the dataset's in-image AND mask-visible labels only during scoring.
2. The primary condition has one dataset mask per object at frame zero.
   FastBatchedSAM2V15 (SAM 2.1 Hiera Tiny, 512) propagates every object every
   frame, causally, exactly once. Both trackers consume the bit-identical stream.
   The diagnostic condition uses available dataset masks on every frame,
   including empty masks. No pose correction, oracle reset or future frame.
3. Use the same 480x640 RGB, K, float32 depth in metres (invalid outside
   0.05–5.0 m is zero), mask order, frame order and seed 7119. Store SHA-256 of
   uncompressed inputs, predictions and code. A shape mismatch, missing output
   file or inconsistent hash invalidates a pairing. Keep failed predictions
   in the denominator. A crash is a reported failure requiring investigation.
4. Surfel V15 uses external masks through its public step API. No event
   trigger or asynchronous worker supplies additional masks. Point2Pose
   uses the upstream modular pipeline at 51856226610df75e5c06e8de545bd27f7c4ba99c
   and configs/ycbinisaac/eccv_final.yaml, per-object masks, with file
   logging and visualization disabled. Use its supported CPU TSDF path where
   PyCUDA is unavailable. No GT pose passed into either predictor. Runtime is a
   descriptive engineering measurement of these integrations only.
5. Align predictions to the first visible pose once, after all predictions.
   Evaluate all vertices of textured_simple.obj. Primary endpoint is the
   difference (surfel minus Point2Pose) in ADD-S AUC integrated exactly over
   0–100 mm. Nearest neighbour direction is GT to prediction as in the reference
   implementation. Report ADD, the upstream discrete AUC convention, fractions
   under 20 mm, simultaneous 5 cm / 5 degree success, re-entry after gaps, and
   latency as secondary diagnostics. Distinguish these scores from earlier
   sampled, reverse-direction AUC. Do not compare numbers from unlike protocols.
6. Average within sequence then equally across sequences for inference. Give
   object-instance averages secondarily. Enumerate 2^11 sequence sign flips,
   two-sided. Bootstrap complete sequences 20,000 times (seed 7130) with
   percentile intervals. Repeated object identities across scenes limit
   independence. Report individual sequences to expose influential cases.
   Benchmarks do not imply a population guarantee. Include input generation
   separately, pose-only timings with GPU synchronization, and the sequential
   sum. No claim of measured end-to-end speed from a sum of cached timings.

## Query chunk sensitivity and runtime amendment

The upstream TAPIR module supports a `query_chunk_size` setting. The YAML
defaults to 64. On the first scene this fixed size produced more than 15
serial refinement passes per frame by frame 476. Before scoring either pose
trajectory we ran `tapir_batches.py` on 1,031 points sampled once from the
initial supplied mask, then tracked the same points through frames 1–4.
The other joint experiments yielded GPU time during this check. The
median steady-state tracking time on frames 2–4 was 464 ms for 64 vs 80 ms
for 1,024. Over 4,124 points the median displacement difference was 0.044
pixels, maximum 0.233 pixels, with no visibility bit flips between those
two sizes. A chunk of 1,536 changed one visibility bit. Rounding can propagate
through the estimator. These checks do not establish pose equivalence.

To keep a complete paired run tractable we also register a 1,024-query
variant. All points are retained. No motion reset, sampling cap, reduction in
network iterations, or mixed precision is introduced. The new setting is
recorded in the predictor manifest. Score the entire matched suite at one
chunk size per table. Preserve the original 64-query run in its own output
directory. Report the common subset at both sizes, starting with the first
sequence and provided masks in the original run order. If the 64 run
completes across all inputs it remains the primary comparison. Otherwise
report 1,024 separately as an amended comparison, with explicit coverage
of the 64 baseline. The two are never spliced together. Retain timing
outliers due to interrupted jobs in raw files and exclude the interrupted
runs from throughput claims.
