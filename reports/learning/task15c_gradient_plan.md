# Matched gradient probes · 16 December 2026

Recorded before model execution following acceptance of the stability audit. Preserve all production files. Task 15D remains on hold.

Use best.pt for seeds 42 (epoch 20), 123 (26) and 2026 (14) to compare the three selected states. Include only seed 2026 latest.pt (22) to compare later amplification within that seed. Training age differs between seeds. Never load production optimizer or RNG state into a trainer.

Use the following seed-2026 training groups in recorded hourly/event/hourly/event order on every state.

| Step | Cutoff minutes | Reason |
|---|---|---|
|1504|19320, 30410, 28080, 33071|Epoch 8 before sustained growth, observed norm 2.38|
|2089|25260, 16918, 20400, 31893|First crossing above 100|
|3940|14640, 13301, 24060, 19101|Maximum recorded norm|

These are matched stress probes. No pre-update state for 3940 exists. Use training mode, unchanged dropout and full post-warmup coefficients for every state, batch one and global two-plus-two denominators. Reset Python, NumPy and Torch CPU/CUDA RNG before each graph with seed 100000 + 10 × group step + zero-based position, shared across states. Compare RNG digests. No exact replay or bitwise GPU determinism assumed.

One forward per graph and six reverse traversals of its graph (five nonzero-coefficient objectives and total). Scale gradients analytically for weighted comparisons. Measure individual label contributions at likelihood outputs and head parameters where identifiable. Compare summed weighted gradients against direct total before clipping. Use no optimizer. Stop at 48 forwards across 12 groups. No validation or test supervision.
