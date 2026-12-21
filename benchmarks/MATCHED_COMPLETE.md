# Paired external masks with complete membership

Extension to MATCHED_PROTOCOL.md after the original V15 predictions and
the Point2Pose sensitivity check on one sequence. No full V18 prediction
on the matched mask panel or aggregate Point2Pose score is available at
this lock. V15 versus Point2Pose under causally propagated masks remains
the original comparison. This is an additional development replication.

Use exactly the same 11 sequences, 19 object instances, input hashes,
frame-zero masks, seed, detached mesh scorer, first-pose convention,
visibility and aggregation rules. No external pose, mesh or label may
enter inference. Compare V18 external-mask outputs with the archived V15
predictions and the original 64-query Point2Pose baseline. Keep the
every-frame provided masks separate. For V18 run the same 22 streams
again with XOR 2486 and record the number of byte-identical trajectory,
event and count arrays, plus any first differences. No external mask
changes are allowed to compensate for a tracking failure. Never pool
two chunk sizes, mask sources or model revisions.

For the two additional V18 comparisons use exact ADD-S AUC with causal
masks, paired by sequence, 20,000 bootstrap draws and exact 2^11 sign
flips as in the original study. Adjust these two tests with Holm. Show
the original comparison separately. All other accuracy and deadline
statistics for this extension are descriptive. Do not claim equivalence
from non-significance. Disclose hardware, implementation and scheduling
differences. Materialized masks permit computing a sequential sum of
two costs. End-to-end latency requires separate measurement.
