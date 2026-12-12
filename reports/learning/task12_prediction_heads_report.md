# DH-STGN Task 12 production forecast queries and prediction heads

Task 12 is complete and awaiting review as of 12 December 2026. The integrated prediction model accepts a cutoff graph, prepared history and issued forecasts. It runs the accepted Tasks 8–11 components and converts enriched nodes into the four approved heads. The active mode uses the frozen September 2024 RSTGCN release. [Mathematical design](mathematical_design.md) · [Unified dwell specification](unified_dwell_specification.md)

## Issued forecasts and query representations

`ForecastIssuer` uses the accepted train query adapter, the cutoff-only station forecast index and the static schedule occurrence table. Station rows cross issued horizon intervals with the present station axis, including rows whose retrospective label will be unavailable. Context cutoffs without issued rows and event cutoffs without station queries retain empty typed axes. Train rows keep the frozen sample ID, candidate run, service, occurrence, step and station. Station rows keep the cutoff, station and hour-horizon key and both interval endpoints.

Train queries match the scheduled relation on local train, local target station, scheduled visit ID and step. The match must be unique, and row order follows issuance. The 12 frozen numerical edge columns are gathered in graph tensor order before learned edge encoding. The batched forward checks local indices against sample assignments and global node identities. It consumes issued inputs independently of retrospective supervision.

| Representation | Input | Transformation | Output |
| --- | --- | --- | --- |
| Train | 128 train + 128 station + 8 step + 12 scheduled edge | Biased 276 → 128 → 128 | `[Q_T,128]` |
| Station | 128 station + 8 hour horizon | Biased 136 → 128 → 128 | `[Q_S,128]` |

Each first affine layer is followed by GELU and dropout at 0.1. The second affine is the output. The step and horizon tables are independent, each `[3,8]`. The integrated forward preserves the Task 11 directional switches.

## Four prediction heads

The arrival and station heads have independent biased `128 → 3` affines. For raw \(a,b,c\), they use \(\ell_0=12\tanh(a/12)\), \(p=\sigma(\ell_0)\), \(\mu=3.5+5.5\tanh(b/5.5)\) and \(\sigma_+=0.15+1.35\sigma(c)\). The latent distribution is \(p\delta_0+(1-p)\mathrm{LogNormal}(\mu,\sigma_+^2)\). With \(b_+=\exp(\mu+\sigma_+^2/2)\), its mean is \((1-p)b_+\) and its variance is \((1-p)b_+^2[\operatorname{expm1}(\sigma_+^2)+p]\).

Arrival likelihood scores the integer observation \(Y=\lfloor X+0.5\rfloor\). Its zero atom combines the latent atom and the positive mass up to 0.5 with logaddexp. Positive integer bins use log-CDF differences on the left and crossing intervals, and log-survival differences on the right. The kernel gathers valid targets before logs or bin evaluation. It uses paired log-sigmoids, log-normal CDFs and \(A+\log[-\operatorname{expm1}(B-A)]\) in FP64. For intervals below floating-point log-CDF separation, the width times midpoint density gives the mass to machine precision. Released support uses the stable difference branches. The rounding law is a modeling assumption about reported minutes.

Station likelihood uses the zero atom or the continuous positive lognormal density on fractional nonnegative means. The station forecasts describe nonempty eligible station-hours. The nominal 90% intervals use 0.05 and 0.95 quantiles. Reported train intervals and medians use the ceiling-and-CDF boundary check on \(Y\). Analytic train moments are latent summaries of \(X\). The separately callable offline helper uses an explicit truncation minute to sum reported survival terms and returns remainder bounds from truncated lognormal moments.

The severe head has a biased \(128\to1\) logit and its sigmoid probability. The separate arrival-derived probability is \((1-p)\bar\Phi(z(59.5))\), the half-minute boundary for the reported event \(Y\ge60\). Both are differentiable.

The permanent departure head returns the same arrival distribution object in reported-delay mode, with a deterministic zero residual and zero parameters. Observation availability stays in the retrospective sidecar. `ScheduledTiming` carries separate candidate endpoint masks and terminal applicability. The timing helper uses raw dwell and unwrapped relative minutes. For eligible rows it applies \(\Delta W=W_a-W_s\), \(D_D=D_A+\Delta W\), \(\mathrm{ETA}=S_A+D_A\) and \(\mathrm{ETD}=\mathrm{ETA}+W_a=S_D+D_D\). Terminal rows may have a candidate ETA and never receive an onward ETD. Physical dwell and absolute schedule provenance remain unverified.

The isolated future conditional parameter transform implements the accepted \(p_W,\mu_W(d),\sigma_W\) equations for synthetic paired inputs. The future \(128\to64\to4\) estimator would add 8,516 parameters. Its mode is disabled in the active model. A future approved uncertainty calculation pairs each arrival draw with a dwell draw conditional on that arrival, then applies the same signed departure arithmetic.

## Parameter reconciliation

| Component | Trainable parameters |
| --- | ---: |
| Train and station embeddings | 24 each |
| Train query MLP | 51,968 |
| Station query MLP | 34,048 |
| Arrival head | 387 |
| Station head | 387 |
| Severe head | 129 |
| Reported departure head | 0 |
| **Task 12 total** | **86,967** |
| **Complete RSTGCN-mode model** | **2,171,943** |
| Future adaptive dwell increment and total | 8,516 and 2,180,459 |

Parameter identity checks count shared input and edge encoders once. The active total exactly matches Task 7. The future total remains a design count.

## Numerical and integration validation

The independent reference evaluates train bin probability by scaled quadrature of the normal density. It compares zero and positive bins, including the 4,336-minute extreme, at all eight combinations of minimum and maximum location, scale and zero logit. The station checks compare the atom and fractional density against independent formulas down to a positive label of \(10^{-30}\). Backward gradients were finite. Tests also exercise the reported-scale boundary at exact and immediately higher CDF values, masked invalid and empty labels, the bounded offline moment remainder, signed and zero dwell, midnight and multi-day arithmetic, terminal and invalid timing, shared departure distribution, separate severe probabilities and model state round trip.

The integrated forward uses cutoff-known data only. Replacing a batch's retrospective supervision left all compared predictions identical, and the test guards access to the supervision field. The batch also matched individual inference within the FP32 tolerance. The full suite passed **179 tests in 39.18 seconds**, including 22 Task 12 tests and all 157 previous tests. PyTorch emitted one existing TorchScript deprecation warning.

## Frozen graph forecast diagnostics

| Issue minute | Train runs / stations | Issued train / station queries | Valid arrival / actual-hour station / reported departure labels | Candidate ETA / ETD rows |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 / 4,735 | 0 / 0 | 0 / 0 / 0 | 0 / 0 |
| 26 | 6 / 4,735 | 0 / 0 | 0 / 0 / 0 | 0 / 0 |
| 11,580 | 1,341 / 4,735 | 3,938 / 14,205 | 3,037 / 2,246 / 3,037 | 3,938 / 3,808 |
| 11,880 | 1,269 / 4,735 | 3,444 / 14,205 | 2,780 / 3,519 / 2,780 | 3,444 / 3,147 |
| 14,821 | 1,247 / 4,735 | 198 / 0 | 169 / 0 / 169 | 198 / 189 |

At minute 11,880, parallel visit IDs **18,554** and **18,556** both resolved to their corresponding issued query rows. The training event at minute 14,821 produced 198 train forecasts and an empty station family. All five cutoffs passed full-model execution and backward diagnostics. The two context cutoffs had no issued forecasts and produced a connected zero-gradient diagnostic. Both hourly training cutoffs had finite real arrival and station likelihoods and nonzero gradients in the two query MLPs, three parameterized heads, both hierarchical directions and the upstream temporal, spatial, edge and shared input encoders. The separate reported departure forecast reused the arrival distribution at all cutoffs.

## CPU measurements

Model timings are median / p95 in milliseconds over three warm repetitions. The peak column takes the higher process working set of the forward and backward invocations.

| Minute | Query representations | Heads | Summaries | Likelihood | Full inference | Full autograd forward | Full backward | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.733 / 0.955 | 0.549 / 0.644 | 7.403 / 7.404 | 1.391 / 2.023 | 140.521 / 147.661 | 159.182 / 161.484 | 300.144 / 314.463 | 1,055.3 |
| 26 | 0.839 / 0.990 | 0.514 / 0.710 | 7.701 / 10.310 | 1.912 / 2.079 | 623.329 / 651.421 | 649.195 / 654.924 | 1335.193 / 1345.974 | 1,980.7 |
| 11,580 | 61.228 / 63.588 | 4.645 / 5.126 | 29.785 / 34.103 | 6.964 / 7.459 | 2633.201 / 2672.630 | 2786.645 / 2858.613 | 5743.561 / 6217.543 | 3,529.0 |
| 11,880 | 64.450 / 77.701 | 6.407 / 6.438 | 33.109 / 35.727 | 6.403 / 6.731 | 2698.303 / 2711.737 | 2596.179 / 2611.250 | 5747.032 / 5767.938 | 3,461.8 |
| 14,821 | 14.364 / 15.780 | 1.352 / 1.589 | 5.297 / 8.950 | 2.042 / 2.813 | 2533.843 / 2564.103 | 2739.045 / 2764.868 | 5666.687 / 5819.554 | 3,219.4 |

The forward processes also recorded these one-sample preparation times in milliseconds.

| Minute | Graph load and validation | History preparation | Query issuance | Supervision retrieval |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 205.106 | 1.372 | 42.933 | 55.291 |
| 26 | 536.218 | 71.505 | 15.917 | 43.323 |
| 11,580 | 703.888 | 4040.922 | 248.402 | 472.476 |
| 11,880 | 519.506 | 3678.617 | 276.838 | 407.286 |
| 14,821 | 538.881 | 3763.083 | 33.536 | 167.035 |

At minute 11,580, the query MLP weight products account for **683,657,216 estimated MACs** and the linear heads for **7,470,976**. These reconcile with the approximately 0.68B and 0.007B Task 7 estimates. The MAC calculation excludes the exact occurrence join, nonlinearities, timing masks and distribution operations.

Independent batching at minutes 26 and 11,580 matched separate inference for all head outputs. The batch produced 3,938 train forecasts and 14,205 station forecasts. Its full inference median and p95 were **3,323.424 ms** and **3,400.369 ms**. All full-size diagnostics and the batch completed under the guard. The highest process working set was **3,529.0 MiB**, measured during backward at minute 11,580.

## Integrity and working tree

Preflight and final verification matched the 35 production table physical and logical fingerprints, five raw hashes, approved architecture and pinned artifacts. The accepted Task 7 specifications, configurations and prior production and validation files matched all 91 protected starting hashes. `pip check` and `git diff --check` passed.

Git started on `main` at `7be2da8c6d91b969713bfed01dcbf057ed350a02` with a clean working tree. Task 12 adds the forecast issuer, five model modules, two test files, the CPU profiler and two review reports. The only modified tracked files are the three status documents. The work remains local with an empty index. [Machine-readable inventory and evidence](task12_prediction_heads_report.json) · [Progress log](../../PROGRESS.md)

## CPU methodology and scope limits

The bounded profiler uses the existing CPU FP32 model, four PyTorch threads, zero data-loader workers, FP64 likelihood intermediates and the accepted 2 GiB pre-load guard. Separate processes profile inference and autograd phases. Graph load, history preparation, query issuance and retrospective retrieval are timed separately from model stages. Autograd diagnostics use real valid arrival and station likelihoods and a synthetic explicit severe-logit diagnostic, with random initialization. The measurements characterize diagnostic execution and preserve the existing limitations on full-model training resources, department CUDA, baseline parity, throughput, historical forecasting validity and independently verified dwell.

The user-approved milestone is to complete model implementation, training and testing before the Pongal 2027 break. Application-layer development is deferred until after Pongal and remains separately gated. Task 13, Probability-Aware Hierarchical Consistency Loss and Multi-Task Objectives, requires separate authorization.
