# DH-STGN gradient stability audit · 16 December 2026

**Production reconciliation and integrity passed. Hold Task 15D pending review of seed 2026.** The accepted runs stand. Seed 2026 shows a sustained increase in gradient magnitude before clipping, already present at selection. No specific defect or causal objective has been established.

[Machine-readable audit](task15c_gradient_stability_audit.json) · [Reproduction script](../../scripts/gradient_audit15c.py) · [Production report and curves](task15c.md) · [Protocol](experimental_protocol.md)

## Evidence and scope

Run `.\.venv\Scripts\python.exe -X utf8 -B -m scripts.gradient_audit15c` from the repository root. This writes only the audit JSON. It reads production JSONL logs, training cutoff indices, saved reports and CPU checkpoint tensors with weights-only deserialization. Frozen integrity uses the existing verifier. No model construction, prediction, backward pass, optimizer update or held-out supervision. The analysis checks recorded measurements and cannot reconstruct MAEs from unlogged individual predictions or recompute original derivatives. The 229 passing tests are the accepted prior result.

The script independently shuffled training pools and reconstructed all 16,212 ordered four-graph updates, two hourly and two event, including the seed-42 resume boundary. It checked every step, epoch, learning rate, term finiteness, coefficient, weighted loss and norm pair. It reconciled every field of 84 epoch CSV and JSON rows including training, validation and GPU summaries, with numeric tolerance 1e-12 absolute or relative. Update timings are logged observations. The audit did not re-time execution. It confirmed the ten-update save cadence and improvement steps from the ledger. Historical rotated checkpoint bytes are unavailable.

The learning rate warmed to 0.0003 over 386 steps then followed the 9,650-step cosine schedule toward 0.00003. Weighted total equals arrival + station + 0.5 severe classification + 0.05 severe agreement + scheduled hierarchy weight × raw hierarchy. Independent departure stayed zero. Hierarchy weight was zero through epoch 3, rose by 0.02 per epoch through epoch 8 and stayed at 0.10.

## Validation and stopping

Composite = (hourly visit MAE + event visit MAE)/4 + (H1 + H2 + H3)/6. Each validation covered 3,294 graphs, 41,181 and 47,109 visits and 37,321 / 37,318 / 37,298 station observations. Issue-level errors are separate. Strict improvement resets patience and ties preserve the earlier epoch. All best epochs and stale counters matched, with eight consecutive non-improvements at each stop.

| Seed | Selected / final epoch | Selected / final MAE (min) | Updates | Train / validation graphs |
|---|---:|---:|---:|---:|
|42|20 / 28|13.619717 / 13.889211|5,404|21,616 / 92,232|
|123|26 / 34|13.608276 / 14.027883|6,562|26,248 / 111,996|
|2026|14 / 22|14.583531 / 15.265553|4,246|16,984 / 72,468|

Totals are 64,848 training and 276,696 validation graphs. Selected across-seed means ± sample SD (divisor 2) in minutes are hourly 8.586892 ± 0.532906, event 8.350515 ± 0.480934, H1 13.332481 ± 0.697930, H2 20.788844 ± 0.818722, H3 24.095614 ± 0.361953 and composite **13.937175 ± 0.559790**. These describe three validation runs only.

## Gradient distributions

Global L2 norm before clipping, linearly interpolated percentiles across updates.

| Seed | Mean | Median | P95 | P99 | Max | Above 1 | Above 100 / 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
|42|5.094|4.564|9.946|15.654|49.297|5,387 (99.69%)|0 / 0|
|123|5.703|4.836|11.384|22.200|99.642|6,536 (99.60%)|0 / 0|
|2026|144.677|26.512|609.376|1,113.145|3,550.625|4,224 (99.48%)|1,483 / 60|

Post-clip means were 0.999497, 0.999524 and 0.999270 respectively. Minima were 0.687909, 0.566665 and 0.700585. Each median and P99 rounded to 1.000000. Maximum across runs was 1.00000024, within FP32 rounding. All pairs matched g × min(1, 1/(g + 1e-6)) within 1e-5. Similar clipping rates mask large differences in the rescaling applied to the combined gradient.

### Onset

Epoch 9 is the first clear sustained departure. This is a descriptive boundary. At epoch 8 seed 2026 had mean 4.39 and median 4.01. Median norms in successive 32-update blocks starting at steps 1569, 1601, 1633, 1665 and 1697 were 5.09, 6.93, 6.90, 9.45 and 13.40. First crossings of 20, 50, 100 and 1,000 occurred at 1616, 1700, 2089 and 3235. The change was gradual with local reversals.

| Epoch | Mean 42 | Mean 123 | Mean 2026 | Median 2026 | Mean loss 2026 |
|---|---:|---:|---:|---:|---:|
|9|4.23|4.02|9.30|7.49|6.635|
|14|4.91|4.66|82.77|76.69|6.652|
|22|6.14|6.61|643.72|550.78|6.716|

The seed-2026 mean rose every epoch from 8 through 22. The selected checkpoint predates the maximum but already exhibits the shift. A single unusual graph cannot account for the sustained median increase.

### Update 3,940

Epoch 21, update 80 of 193, learning rate 0.00021325998. Ordered cutoff minutes were hourly 14640, event 13301, hourly 24060, event 19101. Norms over steps 3938–3942 were 578.18, 682.54, **3550.62**, 1249.22 and 785.00. At the peak the post-clip norm was 0.99999994, a scale factor of about 0.000282. The total 8.258026 was at the 96.3rd empirical percentile. The JSON contains all five records.

| Term | Peak update value | Seed 2026 percentile | Within-epoch correlation with norm, 42 / 123 / 2026 |
|---|---:|---:|---:|
|Arrival|4.149278|97.5|0.266 / 0.165 / 0.073|
|Station|3.991025|73.8|0.114 / 0.057 / 0.066|
|Severe classification|0.206685|94.6|0.112 / 0.079 / 0.013|
|Severe agreement|0.001452|43.6|0.044 / 0.040 / 0.001|
|Hierarchy|0.143077|35.4|0.075 / 0.023 / 0.002|
|Total|8.258026|96.3|0.219 / 0.128 / 0.080|

Pearson correlations use all updates after subtracting each epoch's mean separately from both variables. Percentiles count values at or below the observation. Pooled and epoch-mean correlations are in JSON. Centering reduces shared time trends but leaves autocorrelation, outlier sensitivity and mixing across graphs. Arrival and classification were elevated at the peak. Scalar losses do not identify the size or direction of each gradient. No particular extreme label, distribution parameter or graph can be attributed to this update from the logs.

### Hierarchical consistency

Raw loss for 2026 rose from 0.0856 at epoch 1 to 0.152 by epoch 3 while its coefficient was zero. It was 0.1444 at epoch 8, 0.1451 at selection and 0.1522 at stopping. At stopping it contributed roughly 0.0152 of 6.716 (0.23%). Seeds 42 and 123 also reached 0.1407 and 0.1444 at stopping without comparable norm growth. The observed rise warrants monitoring of cohort agreement. It provides weak evidence for explaining the gradient growth. A small scalar contribution does not bound its gradient. The combined term cannot distinguish mean disagreement from log-variance disagreement or reveal calibration.

## Checkpoint evidence

All six SHA-256 values matched the accepted [checkpoint inventory](task15c.md) and save records. ZIP CRC, sizes, signatures, step, validation count, best score, scheduler, stale counter and finite model and AdamW tensors passed. Each saved model contained 2,171,943 scalar entries. The JSON stores exact hashes and per-tensor L2, absolute maximum and endpoint differences. The complete frozen release passed for five raw files, all 35 physical and logical tables and supporting pins. Release SHA-256 was `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`.

| Seed | Model L2 best → terminal | Max absolute weight best → terminal | Input projection share best → terminal | Share since selection |
|---|---:|---:|---:|---:|
|42|555.270 → 555.516|4.644 → 4.639|47.48% → 55.64%|57.81%|
|123|554.989 → 555.146|4.977 → 4.979|54.19% → 59.24%|60.60%|
|2026|553.423 → 553.725|4.932 → 4.921|66.39% → 78.62%|81.71%|

No global parameter explosion appears at these endpoints. Large embeddings can obscure local changes, and pre-onset weights were unavailable for 2026.

**Localization evidence.** Sum AdamW exp_avg_sq across elements of the station and train input projection weight matrices, divided by the corresponding sum over all parameters. Parameter assignment follows the single model.parameters() group in engine.py, checked against serialized order, shapes and step counts. The post-selection column subtracts 0.999^1544 times the selected second moments from terminal moments before taking shares. This isolates the exponentially weighted contribution of eight later epochs. Reconstructing total second moments from logged squared post-clip norms agreed within 0.000013 absolute. For 2026 the station and train matrices contributed 49.93% and 31.77% after selection.

This localizes substantial **post-clipping** gradient energy to shared input projections. The trace combines many updates and cannot recover raw per-layer magnitudes at step 3940. Increased sensitivity downstream can propagate to these matrices even if their implementation is correct.

## Implementation and numerical review

- Training staging clears gradients once, accumulates four backward calls using shared sampled counts (2,2) and population/global-denominator scaling. The engine clips the global norm once before AdamW and measures it again. The returned pre-clip norm, finite guard, scheduler and validation ordering agree with the logs. No evidence of accidental cross-update accumulation or a missing clip was found.
- Delay distributions bound zero logits to ±12, location to −2 through 9 and scale to 0.15 through 1.50. Likelihood calculations promote to FP64, use log-CDF or survival differences and a narrow-bin fallback. Severe BCE uses logits and agreement uses squared probability difference. Finite losses do not rule out small-scale tail sensitivity, saturated transforms or large intermediate Jacobians. Raw logits, scales, standardized residuals, extreme label counts, branch usage and per-term gradients were not logged.
- Hierarchy uses a detached variance denominator for normalized mean residuals, Huber penalties and log-variance differences. The masked variance square root avoids differentiating through zero on the excluded branch. Sparse attention shifts by segment maximum and guards empty segments. The shared input projection concatenates numeric, categorical, type and elapsed features before GELU and LayerNorm. Feature scale, low activation variance and downstream amplification are plausible checks. No activation telemetry establishes them.
- Reviewed training/engine.py, production.py, staging.py, losses/normalization.py, multitask_loss.py, task_objectives.py, hierarchical_consistency.py and models/delay_distributions.py, input_representation.py and shgt.py under src/learning. Static review and reconciliation found no specific defect explaining the divergence. They cannot certify all derivatives or infer cause from the timing of warmup.

## Decision and bounded proposal

**Hold Task 15D.** Preserve all three selections. The main unresolved risk is that strong global rescaling changes how much gradient reaches different modules, with persistent seed-dependent sensitivity already present at epoch 14. No tuning or exclusion is justified by this audit.

Subject to separate approval, use disposable copies of the three selected states and seed 2026 terminal state. Use three fixed training-only groups from seed 2026 (steps 1504, 2089 and 3940). Cap work at 12 four-graph evaluations, 48 graph forwards and six gradient calculations per graph (five weighted terms plus total). Use the locked FP32/FP64 paths, fixed RNG, training mode and original denominators. Never step an optimizer or save updated weights. Compare matched inputs across states. Record per-layer and per-term gradient norms, vector-sum agreement, input and activation ranges, LayerNorm variance, logits, scale boundary proximity, label extrema, tail residuals and both hierarchy components. Stop on nonfinite values, integrity failure or memory pressure. Preserve production hashes.

The checkpoint immediately preceding step 3940 is unavailable. These probes would test sensitivity on the same cutoffs with different weights and stochastic state. Exact replay and causal attribution would remain limited. No probes were executed.
