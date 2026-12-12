# DH-STGN Task 7 experimental protocol

This protocol specifies future experiments for review. The accepted RSTGCN September 2024 release is the sole data source. Candidate dates and reconstructed availability support a retrospective benchmark. Strict historical as-of eligibility is zero. Train and station queries, their masks and their realized cohort lineage come from the frozen release. [Frozen data protocol](../data_audit/experimental_protocol.md) · [Initial training configuration](../../configs/training_initial.yaml)

## Partitions and targets

| Partition | Start inclusive | End exclusive |
| --- | --- | --- |
| Context | 1 Sep 2024 00:00 | 8 Sep 2024 00:00 |
| Train | 8 Sep 2024 00:00 | 24 Sep 2024 02:00 |
| Validation | 24 Sep 2024 02:00 | 26 Sep 2024 08:00 |
| Test | 26 Sep 2024 08:00 | 1 Oct 2024 00:00 |

Keep frozen whole-run quarantine, target interval boundaries, duplicate and ambiguity handling, conditional clock semantics, strictly positive realized train target lead and cohort masks. Station horizon \(h\) is a single interval \([t+(h-1)60,t+h60)\). The primary target is the reported mean arrival delay among eligible candidate actual-hour visits. Run the scheduled-hour sensitivity separately with its own view and member masks. Train target horizons are 1–3 scheduled visit occurrences for hourly joint and event-driven families. They enter no hourly station head for event-only issues. Repeat the same valid-row masks for every competing model on a given task. Station models receive issue grids independent of target availability. Report counts for unavailable, clipped-by-boundary and excluded cohorts with the frozen explanations.

## Objective weighting, family balance and selection

For each task and stratum let \(V\) denote valid training rows and \(w_j\) their nonnegative training-only weights. The target objective is \(\sum_{j\in V}w_j\ell_j/\sum_{j\in V}w_j\). An empty valid population contributes zero and zero gradient. Gather rows with the eligibility mask before evaluating logs, BCE, or consistency. Keep arrival and severe objectives equally balanced by family, one half hourly and one half event-driven, after within-family normalization. The auxiliary probability loss uses those same severe masks and weights. Independent departure contributes zero under the current release.

For train loss weights, key by frozen source visit ID within each family and take \(w_j=1/n_v\), where \(n_v\) counts all eligible training issues for that visit in the family. The same visit may belong to both families. For station rows, use \(w_j=1/n_g\) across eligible repeated issues of a given (view, station, target hour). For hierarchy, count only complete eligible repeated issues of that same group. Inside one hierarchical group, weight each unique realized visit equally in the aggregate. All denominators and issue multiplicities use training sidecars only. For held-out reporting, visit- or target-macro estimates group observed errors after prediction; they never enter training weights or features.

Define an epoch as the 386 training grid hours exactly once in seeded shuffled order, paired with 386 event cutoffs from the 23,160 training event cutoffs. Sample events by seeded shuffled rotation without within-epoch duplicates. A contiguous fixed-size slice from a random permutation is marginally uniform before conditioning on previous updates. Rotate the slice across epochs. If a slice would straddle the end, start a fresh seeded permutation and take its first 386 cutoffs. All cutoffs in these pools have their original frozen issuance, including empty target batches.

The plan executes 772 training graphs and makes 193 optimizer updates per complete epoch, with two hourly and two event graphs per update. A complete 50-epoch run uses 38,600 training graph executions per seed and 115,800 across the three seeds. These counts exclude validation, profiling and any reduction from early stopping. [Training feasibility and future GPU profiling](complexity_and_feasibility.md#training-feasibility-and-future-gpu-profiling)

For a task and training stratum \(f\), with \(C_f\) possible cutoffs and \(W_f\) the global sum of valid row weights for that task, use the update estimator \(\frac{C_f}{m_fW_f}\sum_{c\in U_f}\sum_{j\in c}w_j\ell_j\) for \(m_f=|U_f|>0\) sampled cutoffs. Apply family and task weights to this normalized estimator. A stratum with \(m_f=0\) or \(W_f=0\) contributes zero. This fixed training denominator and inclusion factor preserve the globally weighted objective in expectation for uniform cutoff draws.

Plan the cutoff IDs for one update before its first forward pass, so the stratum counts \(m_f\) are known even in a short final update. Keep the global \(W_f\) fixed and use the same update-level coefficients for each graph in that stratum. A sampled graph with no valid rows contributes zero to the numerator and still counts as a sampled cutoff. Backpropagate each graph's scaled weighted row sum immediately, then release its computation graph. The sum of these gradients equals backpropagating the sum of the scaled losses once at fixed model parameters. Keep only detached scalar sums for logging. Zero gradients at the start of the update, and clip the accumulated gradient once before one optimizer step. Local valid-row counts do not replace the global denominators.

Use AdamW, learning rate \(3\times10^{-4}\), weight decay \(10^{-4}\), betas (0.9, 0.999), optimizer epsilon \(10^{-8}\) and global gradient norm 1.0. Warm up linearly over the first two epochs' updates and decay by cosine to \(3\times10^{-5}\) at epoch 50. Stop on eight epochs without improved validation selection score. Choose the checkpoint minimizing

\[
\tfrac12\!\left(\tfrac12\operatorname{MAE}^{\rm visit}_{\rm hourly}+\tfrac12\operatorname{MAE}^{\rm visit}_{\rm event}\right)
+\tfrac12\left(\tfrac13\textstyle\sum_{h=1}^{3}\operatorname{MAE}^{\rm station}_{h}\right).
\]

Use the analytic latent arrival mean and station mean in minutes for this selection. The train MAE first averages absolute errors against reported minutes across issues for each realized visit within the family. The station MAE at each horizon averages eligible station-hour rows. Fix ties to the earlier checkpoint. Report per-family, per-horizon and issue-weighted metrics alongside the selection score. Take seeds 42, 123 and 2026. Lock selection, distribution, severe decision threshold and any calibration using training and validation only. A validation threshold \(p^\star\) may be selected by visit-aware F1 with the larger threshold on ties, while keeping 60 minutes as the label threshold. Test exactly the locked choice and retain denominator and seed records.

Use four CPU threads, FP32, zero loader workers, batch size one and four graph-level gradient accumulation steps initially. GPU batch size one or two is conditional on actual headroom. Mixed precision awaits numerical and CUDA evidence. Keep likelihood, segment reductions, uncertainties and mask checks in FP32 or better if a later profile permits reduced-precision matrix operations. The config is a design artifact.

## Comparable baselines

| Model | Classification and comparable targets | Initial protocol |
| --- | --- | --- |
| Historical mean | New statistical reference for train and station | Fit train service/target station/step means on eligible training visits within family. Back off to target station/step then family mean. For station use station and hour-of-week, then station and pooled training mean. Use a minimum cell count of five for grouped priors and identical evaluation rows. |
| Last observed delay | New persistence reference for train and station | Use last cutoff-known observed run arrival for train forecasts. Use last eligible completed nonempty station-hour for station. Back off to the historical mean when a valid observation is missing. |
| LSTM | New reference for train and station | Single recurrent sequence model on the recent causal positions with shared cutoff-aligned exogenous inputs, matched queries and masks. A type-specific width-128 LSTM is the initial reference. |
| TCN | New reference for train and station | Ordinary causal kernel-3 sequence model with dilations 1, 2, 4 on the same recent sequence and query targets. |
| Standard HGT | Adapted graph reference, train and station | Standard typed HGT on the same sparse edge indices and current features, width 128, 2 layers and 4 heads initially. Use common query heads. A2 holds nonspatial branches fixed and swaps only SHGT. |
| RSTGCN | Paper-based approximation adapted to station-level comparison | Reconstruct frequency-aware spatial and temporal attention and static topology for station-hour means. Use the frozen baseline feature view, compare to DH-STGN on the exact same actual-hour station masks and 1–3 intervals. Report minutes; if training in hours convert prediction and uncertainty units consistently. |
| GAT-LSTM-GRU-MoE | Adapted paper-based train reference | Start with four-head graph attention (128 total), width-128 LSTM and GRU over causal train histories, and a softmax gate over four point-forecast MLP experts. Use frozen train states and cutoff-known interactions, and predict the same train family and next-stop targets. These engineering settings and the matched arrival objective are adaptations. |
| Complete DH-STGN | Proposed full architecture | Four heads and ablations evaluated on the same approved targets and snapshots. Keep RSTGCN departure score as a redundant reported-label check. |

The RSTGCN preprint describes frequency-aware topology, five station features, hourly mean arrival delays, hour units, preservation of extreme delays, 168 hours of context and a chronological split starting test on 26 September at 08:00. Its linked public repository lists datasets and documentation. An executable model and exact scoring/preprocessing parity were unverified in the inspected materials. The approved benchmark keeps its original frozen joins rather than assuming the paper's exact cohort can be reconstructed. A paper reproduction would require matching model, features, interval alignment, preprocessing, split and aggregation. [RSTGCN preprint, §§ IV–VI](https://arxiv.org/html/2510.01262v2) · [Authors' public repository](https://github.com/KoyenaChowdhury/RSTGCN)

Wu et al.'s available IEEE abstract describes a GAT–LSTM feature block, sequence forecasting, mixture of experts and delay-evolution loss. Exact recurrent, expert, sampling and loss details and a public executable implementation were unverified from accessible sources. The proposed comparison maps only compatible train delay targets to the frozen release. External training data and the paper's reported scores play no role in the experiment. [Wu et al., IEEE TII, DOI 10.1109/TII.2025.3593969](https://ieeexplore.ieee.org/abstract/document/11134098)

The terms **exact reproduction**, **paper-based approximation**, **adapted baseline**, and **new reference** distinguish evidence about original protocol and changes in task or data. None of the proposed references is certified for exact original parity. Keep HGT and TCN methods attributed. [HGT paper](https://arxiv.org/abs/2003.01332) · [TCN paper](https://arxiv.org/abs/1803.01271)

## Metrics and uncertainty

- Point forecasts. Report MAE and RMSE in minutes for predictive mean and median as separate outputs when available. Label the DH-STGN train forecasts by statistic and scale, including the latent mean used for selection and the reported-scale median. Label any additional reported-scale train mean separately. Report MAPE only on targets with \(|y|>0\), with the positive-support denominator, zero count and all-row MAE. If reproducing a different published zero convention, label and report it separately.
- Probabilistic forecasts. Score the reported train and RSTGCN departure distributions \(Y=\lfloor X+0.5\rfloor\) against reported minutes. Use integer-bin NLL, reported-scale CRPS and reported-scale 0.05/0.95 quantiles for inclusive PICP and interval width. Label any latent \(X\) quantiles, intervals or moments separately and keep them out of these reported-scale interval scores. For station targets retain the zero atom plus positive density in minutes. A density NLL changes under rescaling. For CRPS, use exact scores where practical or reproducibly seeded sample approximations from \(E|Z-y|-\frac12E|Z-Z'|\) with \(Z\) on the target's scale. Report the numerical budget and compare compatible observation laws and masks. Only evaluate probabilistic scores for a baseline with a specified probability law fit on approved training data. [Proper scoring rules](https://doi.org/10.1198/016214506000001437)
- Severe delay. Report precision, recall, F1, PR-AUC and ROC-AUC where scores and support allow, Brier score and reliability by fixed probability bins with support counts. Report prevalence and both explicit and distribution-derived probabilities separately. Calibration fitted on development data is frozen for test.
- Hierarchy. On compatible complete cohorts report absolute and signed mean discrepancy in minutes, absolute log-variance discrepancy with the stated floor, and direct variance discrepancy in minutes squared. Stratify by horizon, partition, view and singleton/multi-train support. Counts and membership never enter inference.
- Departure. Report reported-label MAE/RMSE for the frozen departure mask, equality to arrival metrics on their shared cohort under deterministic residual zero, and timing identity checks on valid candidate clocks. Independently verified dwell estimates and independent departure error require future labels.
- Efficiency. Report parameters, batch shape, train/edge/query counts, elapsed I/O and inference, peak host/device memory and training throughput when measured. Report any measured cache policy, numerical precision and hardware. Keep diagnostic timings separate from full-model profiling.

Use paired uncertainty estimates across models, stratified by task and issue family. In train scoring resample candidate runs as clusters containing every sampled occurrence and repeated issue, and retain shared visit/run assignments for comparisons across families. For station and hierarchy, resample contiguous target-date blocks and keep all horizons and repeated instances of each underlying station-hour together. A 24-hour block is an initial sensitivity choice, with longer blocks to probe multi-day dependence and station-stratified paired reporting. Report blocks, seed, cohort counts and instability when few held-out days or rare targets limit inference. Resample visit or run rows together rather than treating each repeated query as independent. Report 95% paired interval estimates only when support and stability are adequate.

## Hierarchical consistency diagnostics

- Report the hierarchy loss by horizon, with the mean and log-variance terms, weighted denominator and eligible count. On bounded diagnostic graphs measure the horizon-specific hierarchy gradient norm on the shared fusion and train and station distribution parameters before clipping. Record the current hierarchy weight and the corresponding weighted norm. Compare with task gradient norms on the same graphs.
- Report complete, partial and unmatched counts against all available station targets by horizon, split and view. Separate singleton and multi-train performance for discrepancy, delay error and calibration. Retain counts for any empty stratum.
- Compare individual train arrival, station delay, severe delay and reported departure metrics with and without consistency regularization (A0 versus A9) on matched seeds, masks and cohorts. Keep the reported departure redundancy visible.
- Compare target distributions and cohort sizes across complete, partial and unmatched groups, and report the scheduled-hour sensitivity separately. Consider how realized station-hour membership and horizon imbalance select the groups on which the regularizer acts. Interpret the result as evidence about an auxiliary regularizer under the released cohorts.

## Ablations and sensitivity

| ID | Controlled change relative to A0 |
| --- | --- |
| A0 | Complete DH-STGN with initial settings |
| A1 | Remove edge attribute conditioning in SHGT and hierarchical attention while keeping edge instances and scheduled query attributes |
| A2 | Replace SHGT with standard HGT, preserving the remaining branches and heads |
| A3 | Replace regular gated convolutions with ordinary causal TCNs on the same positions, keeping the irregular event aggregator |
| A4 | Retain recent history only and remove daily, weekly and irregular event branches |
| A5 | Replace the spatial–temporal feature gate with fixed equal weights and retain LayerNorm |
| A6 | Remove the bottom-up update |
| A7 | Remove the top-down update |
| A8 | Remove both hierarchical updates, keeping SHGT |
| A9 | Set the hierarchical consistency weight to zero |
| A10 | Replace probability-aware consistency with mean-only Huber on the discrepancy divided by a fixed 1-minute scale |
| A11 | Disable the explicit/distribution severe probability agreement penalty |
| A12 | Remove potential train-interaction edges while retaining the other five relations |

A10 removes both variance matching and uncertainty normalization. Include a variance-term-only removal sensitivity to isolate those effects. Prioritize A0, A8–A10, A2, A4 and A11 after profiling. Run directional and relation ablations next. Start sensitivity on development data for width 64/128/256 (four heads), SHGT depth 1/2/3, history lengths, correlation 0/0.1/0.3/0.5, hierarchy strength and bounded zero-atom alternatives such as gamma or log-normal positive parts. Keep the 12-position recent window as the initial setting. Compare it with 15 positions to cover the theoretical receptive field with the same kernel and dilations, and retain the station-weekly ablation. Preserve the observation model when comparing likelihoods. Match seeds, issue masks, selection budget and reported units. Publish deviations in parameter budgets rather than claiming capacity parity. Department CUDA and feasible ablation coverage remain pending.
