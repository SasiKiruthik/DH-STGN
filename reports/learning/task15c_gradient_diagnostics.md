# DH-STGN · Matched gradient diagnostics · 16 December 2026

**Recommendation** — Preserve all three selections. No corrective code change or retraining is justified by these observations. Recommend authorizing Task 15D under the locked protocol after review, with seed sensitivity disclosed and all three seeds retained. Task 15D remains on hold. The prior gradient audit is formally accepted.

## What changed across states

On identical training groups with matched stochastic draws, both seed-2026 states exhibited much larger parameter gradients. The largest change in backward propagation occurred across the second sparse heterogeneous graph transformer (SHGT) attention residual. The third attention head in that layer also had unusually large query–key score operators on three relations. This identifies a likely amplification path. The measurements cannot identify the training event that produced those weights or prove that one head alone caused the divergence.

[Pre-execution plan](task15c_gradient_plan.md) · [Full measurements](task15c_gradient_diagnostics.json) · [Probe script](../../scripts/gradient_diagnostics15c.py) · [Offline reduction](../../scripts/summarize_gradients15c.py) · [Accepted audit](task15c_gradient_stability_audit.md)

## Execution and integrity

Four disposable instances used the selected weights of seeds 42, 123 and 2026 at epochs 20, 26 and 14 plus seed 2026 terminal weights at epoch 22. Each contained 2,171,943 trainable entries. The three matched groups are recorded seed-2026 training update keys. The first precedes the sustained growth, the second first crossed 100 and the last had the historical maximum. The checkpoint immediately before 3940 is unavailable. These measurements are sensitivity probes, never exact replay.

| Group | Hourly, event, hourly, event cutoff minutes | 42 selected | 123 selected | 2026 selected | 2026 terminal |
|---|---|---:|---:|---:|---:|
|1504|19320, 30410, 28080, 33071|3.509|4.613|55.500|392.775|
|2089|25260, 16918, 20400, 31893|5.083|6.016|77.019|557.247|
|3940|14640, 13301, 24060, 19101|19.217|16.774|95.453|772.498|

Values are global pre-clipping L2 norms of summed four-graph gradients. The historical 3,550.62 was not reproduced. Group 3940 was the largest of the three for every state. Seed 2026 terminal also produced 392.8 on the earlier group, so the effect extends beyond those peak-update cutoffs.

- Executed **12 four-graph evaluations, 48 forwards, 288 reverse traversals (240 objective-specific and 48 direct total), zero optimizer updates**. No extra forward for hooks or individual labels. No optimizer, clipping, validation or test evaluation. Peak CUDA allocation was 2.35 GiB.
- Used the existing single-cutoff Inputs path with training-only keys, avoiding the production cache's validation preload. Stage and training-only multiplicity weights retain global two-hourly/two-event denominators. Context histories are strictly pre-issue. Group and prediction identities were checked by the training adapters.
- FP32 CUDA model, FP64 likelihood, four CPU threads, train mode with configured dropout 0.1. Python, NumPy and Torch CPU/CUDA seeds were reset to 100000 + 10 × step + zero-based graph position. Corresponding Torch CPU/CUDA RNG digests before and after each forward and feature summaries agreed across states. The probes do not restore historical RNG or guarantee bitwise CUDA determinism. Only one dropout realization per graph was measured.
- All six accepted production SHA-256 fingerprints and the complete frozen release passed before and after. Five raw files, 35 tables and supporting pins passed. Release SHA-256 remained `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`. The JSON stores both inventories. No changes to production or training settings.
- Execution command was `.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.gradient_diagnostics15c`. The one-shot guard and ledger under artifacts/results/gradient15c prevent reuse. The forward budget is exhausted. The offline command `.\.venv\Scripts\python.exe -X utf8 -B -m scripts.summarize_gradients15c` checks matching and adds weight-only and gradient summaries without model execution.

## Parameter gradients by module

Each cell is a four-graph norm for group 3940. Modules include their direct weight and bias gradients. Families combine disjoint parameters in quadrature. The JSON includes all groups, named modules and projection columns. Omitted modules such as embeddings and edge encoders also enter the global norm.

| Module | 42 selected | 123 selected | 2026 selected | 2026 terminal |
|---|---:|---:|---:|---:|
|Train projection|6.755|7.858|54.97|461.3|
|Station projection|15.64|11.09|68.69|535.1|
|SHGT layers|5.995|7.581|35.39|304.0|
|Regular GD-TCN branches|2.068|0.763|0.307|0.546|
|Irregular event encoder|4.257|1.436|0.866|1.215|
|Spatial-temporal fusion|0.741|0.590|0.272|0.448|
|Bidirectional hierarchy|0.501|0.669|0.695|0.643|
|Query representation|1.657|2.622|1.135|1.025|
|Heads|1.976|4.140|1.224|1.313|

The train and station projections together accounted for 83.1–85.0% of squared global norm in the six seed-2026 groups. Corresponding ranges were 47.8–78.6% for 42 and 51.9–65.7% for 123. These are pre-clip observations, complementary to the prior audit's AdamW second moments. The median gradients at the current train and station projection outputs rose from 0.105 and 0.074 for 42 to 2.44 and 2.31 for selected 2026 and 12.42 and 18.82 at termination. Both projections receive large incoming derivatives.

## Localization of amplification

Median L2 gradients over 12 graphs per state at hooked tensor boundaries. Follow the table downward in reverse propagation order. Residual means the sum entering the attention LayerNorm. The SHGT layer numbers below are one-based.

| Boundary | 42 selected | 123 selected | 2026 selected | 2026 terminal |
|---|---:|---:|---:|---:|
|Hierarchy output|0.00818|0.00923|0.00763|0.00821|
|Spatial-temporal fusion output|0.01231|0.01508|0.01335|0.01369|
|Temporal branch fusion output|0.00574|0.00877|0.00763|0.00859|
|SHGT layer 2 output|0.00961|0.01227|0.01072|0.01093|
|Layer 2 attention residual|0.01368|0.01736|0.01612|0.02002|
|Layer 2 input / layer 1 output|0.03231|0.06096|0.4626|1.572|
|Layer 1 attention residual|0.03303|0.05952|0.531|2.475|
|Layer 1 input, shared with temporal path|0.04757|0.08696|1.312|9.013|

The median **per-graph** ratio of layer 2 input gradient to attention residual gradient was 2.64, 3.23, 27.96 and 81.71 respectively. This is a measured directional gain including the skip and dropout paths. It is distinct from a worst-case Jacobian norm. The first-layer input is shared, so that boundary also includes other consumers. The regular and irregular temporal branches and both fusions showed no comparable escalation. Median recent GD-TCN input gradients were 0.00160, 0.00212, 0.00146 and 0.00217. Event branch input medians were 0.00200, 0.00314, 0.00281 and 0.00355.

### Weight-only corroboration

For each attention head, compute the spectral norm of QᵀK/√32 from its 32-row query and key weight blocks. This describes the bilinear part of each attention score before edge terms and softmax. The largest layer 2 values across all relations and heads were 0.338, 0.357, 5.197 and 11.959. All four maxima occurred on connected_to. In seed 2026, the third head measured 5.197 → 11.959 on connected_to, 4.227 → 9.368 on scheduled_to_visit and 1.693 → 2.902 on latest_observed_at. The other three connected_to heads remained below 0.21 for both states. The largest layer 1 values stayed below 0.50 across all states.

The combination of a large layer 2 backward gain and a concentrated change in the learned score operator supports attention sensitivity as a plausible mechanism. These are separate observations. The probes did not isolate actual per-head logit gradients, realized attention entropy, dropout dependence or causal effects of removing a path.

## Objective decomposition

Gradients of normalized terms were obtained from the same retained forward graph. The table reports weighted L2 norms. Arrival and station coefficients are 1. Severe classification, severe agreement and hierarchy use 0.5, 0.05 and 0.10. Their unweighted norms are therefore 2, 20 and 10 times the entries respectively. Independent departure is identically zero under unified dwell. The logged JSON includes explicit unweighted norms and weighted module breakdowns.

| State | Group | Arrival | Station | Severe classification | Agreement | Hierarchy |
|---|---:|---:|---:|---:|---:|---:|
|42 selected|1504|1.807|2.950|0.086|0.00160|0.204|
|42 selected|2089|4.137|2.539|0.208|0.00160|0.200|
|42 selected|3940|18.72|4.043|0.369|0.00143|0.213|
|123 selected|1504|2.290|4.298|0.060|0.00201|0.222|
|123 selected|2089|5.279|2.901|0.188|0.00253|0.229|
|123 selected|3940|15.32|4.794|0.457|0.00192|0.220|
|2026 selected|1504|36.52|41.06|0.882|0.00619|2.821|
|2026 selected|2089|37.64|65.75|2.117|0.05944|2.750|
|2026 selected|3940|54.66|67.09|6.139|0.01443|3.527|
|2026 terminal|1504|250.0|297.7|4.882|0.03495|19.66|
|2026 terminal|2089|232.7|495.1|10.14|0.07458|16.94|
|2026 terminal|3940|606.9|441.1|23.35|0.08222|16.30|

For terminal group 3940, the unweighted severe, agreement and hierarchy norms were 46.71, 1.644 and 163.0. Hierarchy gradients do grow, but their weighted norms were 2.1–5.1% of total norm across seed 2026 probes. Ratios of norms are not additive contributions. Both likelihoods exhibit strong amplification. The corresponding scalar total loss on group 3940 was 7.981, 8.022, 8.223 and 8.194 across states, despite the large gradient spread.

**Direction and reconciliation.** Across seed 2026 groups arrival–station cosine ranged from −0.0082 to 0.1884. Hierarchy–total cosine ranged from −0.119 to 0.312. Some terms oppose one another, including arrival versus severe agreement at −0.573 on terminal group 1504, where agreement had norm only 0.035. No consistent destructive conflict between the two large objectives emerged. The JSON records every pair and each term against the total.

For each group, FP32 autograd vectors were accumulated in FP64 for analysis. The relative L2 residual between the weighted vector sum and the independently differentiated total ranged from 2.71 × 10⁻⁷ to 5.86 × 10⁻⁷. All passed the 10⁻³ diagnostic threshold allowing FP32 accumulation-order variation. Production arithmetic was unchanged. No nonfinite parameter gradient, loss or prediction was detected.

## Inputs, masks and normalization

Feature summaries matched exactly by graph across states. Present numeric rows across current and historical inputs had maximum absolute frozen feature values of 63.56 for train run_mean_delay_change_minutes and 37.09 for station rolling_24h_mean_minutes. These are transformed model inputs, not original-minute labels. Across present row–indicator pairs 0.339% of train and 23.945% of station missing flags were set. Flags were binary. The adapter also checks current validity masks against missing indicators. No refitting or imputation occurred. Repeated history appearances count separately.

Large transformed feature values exist. On terminal group 2089 the largest train projection weight-column norm was 102.13 for remaining_scheduled_distance_km. On terminal group 3940 the largest train and station columns were in the learned embedding portions. No single numeric outlier explains all groups. The JSON includes per-feature means, SDs, maxima, missing rates, input derivatives and weight-column norms.

Maximum absolute SHGT layer 2 outputs were 6.76, 6.02, 5.68 and 5.93. Minimum LayerNorm input variance over rows with nonzero output gradient was 0.01736, 0.01591, 0.01434 and 0.01487. No such row fell below epsilon 10⁻⁵ among 1,161,659 active row occurrences per state. Masked inactive rows were excluded from this test. The data do not implicate near-zero LayerNorm variance.

## Distribution and label diagnostics

Each state saw 17,554 eligible arrival observations and 18,543 station observations. An exploratory tail threshold of 180 minutes was used only for reporting. This leaves the approved severe-delay threshold unchanged. There were 1,344 arrival and 551 station observations in that tail. Maxima were 1,422 and 1,227 minutes.

Near-bound means within 1% of either end of the allowed parameter span. No eligible zero logit or location was that close to a bound. Some scales approached the floor or ceiling. The table gives percentages and maximum absolute derivatives of individual NLL with respect to transformed location and scale after removing the normalization multiplier.

| State | Arrival scale near bound | Station scale near bound | Arrival max μ / σ derivative | Station max μ / σ derivative | Tail share of raw score gradient squared, arrival / station |
|---|---:|---:|---:|---:|---:|
|42 selected|7.06%|0.194%|26.14 / 101.3|20.35 / 84.68|4.16% / 7.32%|
|123 selected|7.03%|0.642%|27.99 / 114.9|27.84 / 123.9|3.95% / 7.55%|
|2026 selected|5.09%|0.076%|33.04 / 210.7|16.16 / 49.72|4.14% / 7.29%|
|2026 terminal|5.40%|0.070%|29.68 / 177.8|17.12 / 73.33|6.38% / 6.41%|

For each extreme label, the script records its NLL, scaled parameter derivatives, raw linear-output norm and exact individual contribution to the likelihood head's weight-plus-bias gradient norm. With unique prediction rows, the last quantity is the raw score gradient norm × √(1 + squared input norm). This uses the existing graph. It does not attribute individual labels through the entire encoder.

In terminal 2026 the largest individual arrival head contribution came from a 64-minute label (0.831), versus 0.375 for the strongest extreme label (271 minutes). The largest station contribution came from 22 minutes (0.0261), versus 0.0223 for the strongest extreme (230 minutes). Scale sensitivity and large labels deserve attention, but the measured tail shares and head derivatives do not explain the much larger shared-encoder gradients on their own.

## Implementation review and remaining uncertainty

The production model, bounded hurdle-lognormal transformations, FP64 likelihoods, hierarchy normalization, severe terms and unified dwell checks were reused. The SHGT code scales dot products by head width, masks absent nodes, applies destination-segment softmax, adds residuals and applies LayerNorm. No concrete defect was found in those paths. The matched-state effect and weight evidence are consistent with learned attention sensitivity. The diagnostics do not certify every derivative, establish when the head became sensitive or determine why seed 2026 learned that state.

Three deliberately selected groups, different checkpoint ages and one matched dropout realization limit inference. There is no evidence here that requires invalidating a production selection, changing the protocol or retraining. Retain the gradient risk in the engineering handoff. Do not select seeds retrospectively. Further causal tests would require separate authorization. No held-out conclusions follow from these diagnostics.
