# Task 13 · Probability-aware hierarchical consistency and multi-task objectives

**12 December 2026 · Complete and awaiting formal review**

Tasks 1–12 were formally accepted at the start of Task 13. The clean starting checkpoint was `1fa8e62e0836a64a3b63a432c15df4e1f86297fa` on `main`. The Task 7 mathematics and configurations governed the implementation. No specification conflict required a design change.

## Implemented objective

| Term | Per-observation loss | Global weight |
| --- | --- | ---: |
| Arrival | Negative log mass of the reported integer observation, including the zero atom and rounded positive bins | 1.00 |
| Station | Negative log atom or continuous density for the fractional station-hour mean, primary actual-hour view | 1.00 |
| Independent departure | Differentiable zero in reported-delay mode. Departure reuses the arrival law and the dwell residual is zero | 0.00 |
| Severe classification | BCE with logits and the frozen reported-minute label \(1[Y\ge60]\) | 0.50 |
| Hierarchy | Huber of normalized mean discrepancy plus 0.1 times Huber of log-variance discrepancy | 0–0.10 |
| Severe agreement | \([\sigma(g)-(1-p)\Phi(-z(59.5))]^2\) with gradients through both predictions | 0.05 |

The loss gathers eligible rows before arithmetic and reuses Task 12’s stable FP64 likelihood intermediates. The cutoff-known prediction interface is unchanged. The one additive change to previously accepted code retains frozen actual and scheduled hours in retrospective supervision metadata. Training-only cutoff counts and exact graph, target, sample and source visit identities are validated before weighting.

Complete cohorts use equal member weights and latent train moments. Sparse indexed sums compute \(\bar m=\sum_j m_j/n\) and \(v_{\rm agg}=[(1-\rho)\sum_j v_j+\rho(\sum_j\sqrt{v_j})^2]/n^2\). Singleton variance equals the member variance exactly for every supported \(\rho\). The mean term divides \(m_S-\bar m\) by \(\sqrt{1+\operatorname{stopgrad}(v_S+v_{\rm agg})}\). The variance term uses \(\log(1+v_S)-\log(1+v_{\rm agg})\). The implementation uses a finite zero derivative at the zero-variance square-root boundary.

Hierarchy weights are 0 in epochs 1–3, then 0.02, 0.04, 0.06 and 0.08 in epochs 4–7 and 0.10 from epoch 8. A9 disables hierarchy. The variance-only removal sensitivity preserves uncertainty normalization, and A10 removes both the variance loss and normalization. A11 disables arrival–severe agreement. The reference \(\rho=0.1\) is a sensitivity setting. The implementation supports the accepted interval \([0,1]\).

## Training populations and normalization

| Stratum | Eligible training issues | Fixed denominator |
| --- | ---: | ---: |
| Arrival and severe, hourly | 1,095,963 each | 494,179 each |
| Arrival and severe, event | 1,508,514 each | 549,836 each |
| Station, actual-hour | 1,133,353 | 377,817 |
| Station, scheduled-hour | 1,134,446 | 378,187 |
| Hierarchy, actual-hour | 479,135 | 297,499 |
| Hierarchy, scheduled-hour | 365,463 | 237,630 |

Each objective’s eligible key has total mass one within its stratum. The two severe terms use identical masks and weights. The update coefficient is \(C_f/(m_f W_f)\), using 386 hourly and 23,160 event cutoffs, the actual sampled cutoff count and the fixed objective denominator. The train terms apply equal family weights after normalization. Station and hierarchy use hourly strata. Empty strata contribute zero, and an empty sampled training graph still counts toward the update’s sampled cutoff total.

Deterministic reconstruction and independent frozen recounts agreed for every stratum. Direct sidecar recounts also matched the individual lookup weights for both views at the selected cutoffs. The reconstructed inventory fingerprint is `74fd8b334bc2fa090efb1ecdc36eccf65fb636d253d569b3ca7c5b8a7f3c4056`. Production derives the inventory from the frozen sidecars. The diagnostic CLI optionally serializes sorted keys, integer multiplicities, denominators, cutoff IDs and the pinned release hash to a temporary NumPy file outside the release. Its round trip checks the fingerprint. Separate trusted local temporary files hold read-only prepared graph, history, queries and labels for memory-isolated profiling. None of these temporary files are part of the working tree.

## Independent validation

Tests use scalar rounded-bin and continuous-density references, a stable independent BCE and severe probability reference, and an independent closed-form combined loss and gradient comparison. A dense equicorrelation calculation on small synthetic PSD covariance matrices agrees with the production sparse reduction. Tests isolate the mean denominator stop-gradient using independent moments and verify gradients through both variance paths and both severe probability paths. Tests also cover valid extreme labels, zero variances, masked invalid values, empty graphs, exact lineage, duplicates, graph ownership and the one-based warm-up.

The accumulation test compares individual backward calls with a single independent batch under deterministic conditions, including unequal and empty micrographs. The test compares the sampled and full-population formulas independently and distinguishes them from local valid-count normalization. Task 13 registers zero parameters. The model has 2,171,943 unique active trainable parameters and zero registered future dwell parameters.

## Frozen coverage

Counts are available station-horizon issues. Complete singleton and multi-visit totals sum to the complete count. The accompanying JSON records the 18 individual split, view and horizon strata and their physical visit counts.

| View | Split | Available | Complete | Partial | Unmatched | Complete singleton | Complete multi-visit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actual | Train | 1,133,353 | 479,135 | 144,564 | 509,654 | 354,181 | 124,954 |
| Actual | Validation | 111,937 | 45,698 | 9,574 | 56,665 | 36,857 | 8,841 |
| Actual | Test | 295,633 | 124,971 | 34,087 | 136,575 | 94,522 | 30,449 |
| Scheduled | Train | 1,134,446 | 365,463 | 156,880 | 612,103 | 279,138 | 86,325 |
| Scheduled | Validation | 111,975 | 36,605 | 9,812 | 65,558 | 29,765 | 6,840 |
| Scheduled | Test | 296,028 | 97,103 | 36,861 | 162,064 | 75,256 | 21,847 |

At minute 11,580, the 3,938 train issues yielded 3,037 valid arrival and severe labels each. Actual-hour coverage was 2,246 station labels and 1,263 complete, 266 partial and 717 unmatched groups. Minute 11,880 had 3,444 train issues, 2,780 valid arrival and severe labels each, 3,519 valid station labels, and 1,184 complete, 485 partial and 1,850 unmatched groups. Event minute 14,821 had 198 train issues and 169 valid train labels, with zero station and hierarchy contributions. Context minutes 0 and 26 yielded zero loss and gradients.

Per-horizon diagnostics record the mean and variance components, signed and absolute mean error, absolute log-variance error, signed and absolute variance error in minutes squared, and local diagnostic weight mass. The minute 11,580 reference includes pre-clipping gradient norms for shared fusion and both delay heads, before and after the hierarchy coefficient, with arrival and station objective norms for comparison. All hourly diagnostic heads and the upstream encoder groups received finite, nonzero gradients. The JSON includes singleton/multi-visit results and sensitivity for \(\rho=0,0.1,0.3,0.5,1\).

## Performance and verification

Profiles use random seed 2026, evaluation mode, FP32 model parameters, FP64 likelihoods, four PyTorch threads, zero loader workers and batch size one. Each model timing has one warm-up and three measured samples. Preparation has one measured sample per cutoff. The JSON records medians and p95 values by stage, full backward timings, peak process working set and the initial same-process attempts that hit the 2 GiB guard. Model profiling and preparation ran in separate processes for the successful checks. Timings exclude the future sampler, optimizer and full training loop.

| Frozen minute | Epoch | Hierarchy coefficient | Objective | Objective ms median / p95 | Full backward ms median / p95 | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0.00 | 0 | 2.540 / 2.571 | 125.107 / 138.271 | 625.0 |
| 26 | 1 | 0.00 | 0 | 4.800 / 5.123 | 552.022 / 580.112 | 859.5 |
| 11,580 | 1 | 0.00 | 5.176113 | 107.208 / 108.736 | 2,697.957 / 3,085.764 | 2,151.5 |
| 11,580 | 8 | 0.10 | 5.177709 | 102.653 / 115.997 | 2,705.446 / 2,940.582 | 2,165.5 |
| 11,880 | 6 | 0.06 | 7.528840 | 94.319 / 96.342 | 2,475.592 / 2,499.428 | 2,124.9 |
| 14,821 | 8 | 0.10 | 5.689726 | 3.906 / 7.405 | 2,743.438 / 2,846.779 | 2,052.6 |

Inventory construction took 1,381.622 ms median and 1,450.449 ms p95 over three independent builds. All 204 tests passed, including 179 existing tests and 25 Task 13 cases. The sole warning was the existing PyTorch TorchScript deprecation. `pip check` and `git diff --check` passed.

Frozen integrity checks cover the 35 physical and logical table fingerprints, five raw hashes, the pinned architecture, metadata and validation reports. The only intentional change among the 90 preexisting protected files is the additive retrospective supervision metadata. Task 7 specifications and configurations, prior production neural modules and prior validation evidence remain byte-identical.

The file inventory and exact Git status are in the JSON evidence. Git remains on `main` at the Task 12 checkpoint with four modified tracked files, twelve untracked files and an empty index. This task performed zero optimizer steps.

## Limitations and handoff

Realized membership is conditional on future arrivals, and the train and station predictive objects differ. The hierarchy therefore provides auxiliary consistency. Reconciliation and improvements in predictive accuracy remain unverified. Rounding can change the train mean by at most half a minute per visit and can change variance. Full model memory and runtime in training, department CUDA and FP64 GPU performance, history and supervision throughput, baseline parity and controlled consistency ablations remain open. Strict historical forecast validity, conditional graph relationships, repeated forecast dependence, station-only weekly evidence, independent physical dwell and departure provenance, empirical interval calibration, and verification of absolute operational ETA and ETD timestamps retain their existing limitations.

The next gate is formal review and acceptance, then a Git checkpoint and the departmental GPU pause. Task 14 requires separate authorization. Training and scientific testing remain targeted before the Pongal 2027 break, subject to GPU access and feasibility. Application development remains deferred until after Pongal.
