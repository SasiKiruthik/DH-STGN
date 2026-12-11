# DH-STGN final Data & Preparation Layer validation

Release status is `validated_pending_user_acceptance`. Git reference `e9d39e01e375629b1c72766e8aee1da9e735f0fe`.

## Validation findings

| Classification | Check | Evidence |
| --- | --- | --- |
| PASS | Automated test gate | Existing and new independent validation tests passed. |
| PASS | Physical, logical and schema integrity | Five raw files, 35 published Parquet tables, upstream metadata, configuration and diagram hashes match. |
| PASS | Raw source and all four target heads | Original visits, label tokens, schedules, station map, topology and Task 3 provenance matched across the full population. |
| PASS | Independent cutoff-local event population | Rebuilt 1,182,876 history events from raw clock matches, static offsets and reported arrival labels. |
| PASS | Task 3 chronology and whole-run quarantine | 775,035 original visits match the independent split and exclusion audit. |
| PASS | Static topology and route occurrences | 4,735 stations, 18,672 directed source reversals, all three components and 85,055 schedule occurrences verified. |
| PASS | Full causal graph and cutoff-index replay | All persisted causal states, terminal evidence, 720 hourly relation-count rows and 43,089 event index rows matched. |
| PASS | Exact train query and label join | Both full query populations and each outcome/mask matched. No supervised visit crosses partitions. |
| PASS | Station targets, intervals and hierarchy | Every station mean and full/partial/unmatched cohort was independently reconciled in both grouping views. |
| PASS | Training-only normalization and vocabulary | Verified frozen training counts, mean/scale, zero variance and Task 3 vocabularies using independent aggregates. |
| PASS | Representative feature arithmetic and masks | Full historical station-hour and calendar checks plus deterministic train and station feature samples. |
| PASS | Future observation perturbation | Earlier inputs, query selection, interactions, temporal states and expiration decisions survived an isolated event perturbation. |
| PASS | Public graph input, history, supervision and batching | Verified exact sampled relations, x layouts, masks, temporal offsets, blocked/perturbed target reads and a typed batch. |
| PASS | Baseline data readiness | Mapped four comparison protocols to existing inputs, cohorts and horizon constraints. |
| DEFERRED | CPU PyTorch/PyG adapter | PyTorch/PyG are unavailable locally. Validate HeteroData conversion, batching, edge attributes, targets and presence before modelling. |
| DEFERRED | Baseline experimental parity | Exact original baseline configurations, adapted cohorts and scoring comparability require review before experiments. |
| DEFERRED | Learning-phase architecture settings | Neural dimensions, temporal sequence lengths, probability-aware aggregation/loss and weighting remain Learning-phase decisions. |
| KNOWN LIMITATION | Retrospective availability | Candidate timing uses an assumed source date, clock and availability proxy. Strict historical forecasting eligibility is zero. |
| KNOWN LIMITATION | Independent departures | Original reported labels are preserved. Independent departure provenance and identifiable physical dwell residuals remain unavailable. |
| KNOWN LIMITATION | Graph and cohort interpretation | The timetable, run activity and interactions are conditional proxies. Repeated query rows are correlated, and partial cohorts cannot support direct full-station consistency. |
| PASS | Post-audit immutable hashes and Git staging | Rechecked every immutable file and the original Git reference. No generated data, credential, environment or scratch paths are staged. |

Wall time was 62.481 seconds. Peak audit-process memory was 5.08 GiB. These are CPU data-layer measurements.

## Source, splits and sample populations

Reconciled 1,282,325 original visits and 2,564,650 typed arrival/departure labels. Raw schedule, station and topology counts match their descendants. All 30 TMA observations remain unmapped. The literal NAN station code and all 745 leading-zero service IDs are preserved.

| Partition | Start minute | End exclusive minute | Eligible original visits |
| --- | --- | --- | --- |
| context | 0 | 10080 | 0 |
| train | 10080 | 33240 | 579,195 |
| validation | 33240 | 36480 | 49,962 |
| test | 36480 | 43200 | 145,878 |

The whole-run quarantine flags 5,163 candidate runs across accepted boundaries. Nine cutoff/horizon combinations crossing station partition boundaries were excluded. Supervised train labels have strictly positive realized leads. The split approximates the base-paper protocol using assumed Asia/Kolkata wall time.

| Family | Queries | Supervised | Unique supervised visits |
| --- | --- | --- | --- |
| hourly_joint | 1871848 | 1444685 | 659039 |
| event_driven | 2513012 | 2015574 | 735193 |

The families share 659,039 visits and cover 735,193 in union. Repeats increase exposure to certain visits. Later comparisons can use equal query weights, inverse multiplicity within each visit and family, or a predeclared single issue per visit or horizon. Weight selection awaits the Learning phase.

| Family | Split | Step | Queries | Supervised | Visits | Runs | Missing | Lead P50/P95 min | Severe % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly_joint | test | 1 | 134620 | 91123 | 72523 | 7555 | 43497 | 26.0/140.0 | 16.16 |
| hourly_joint | test | 2 | 124801 | 90213 | 70605 | 7523 | 34588 | 73.0/275.0 | 16.35 |
| hourly_joint | test | 3 | 117707 | 85287 | 66657 | 7440 | 32420 | 120.0/403.0 | 16.78 |
| hourly_joint | train | 1 | 468573 | 373179 | 292498 | 28861 | 95394 | 27.0/149.0 | 18.80 |
| hourly_joint | train | 2 | 435126 | 371098 | 285745 | 28679 | 64028 | 76.0/294.0 | 18.96 |
| hourly_joint | train | 3 | 410619 | 351686 | 270343 | 28448 | 58933 | 125.0/429.0 | 19.37 |
| hourly_joint | validation | 1 | 64409 | 28332 | 23149 | 2830 | 36077 | 24.0/134.0 | 13.73 |
| hourly_joint | validation | 2 | 59720 | 27773 | 22373 | 2822 | 31947 | 66.0/264.0 | 13.88 |
| hourly_joint | validation | 3 | 56273 | 25994 | 20912 | 2787 | 30279 | 109.0/383.0 | 14.18 |
| event_driven | test | 1 | 178545 | 133544 | 133544 | 7607 | 45001 | 30.0/118.0 | 12.12 |
| event_driven | test | 2 | 170069 | 126008 | 126008 | 7602 | 44061 | 65.0/215.0 | 12.60 |
| event_driven | test | 3 | 161654 | 119372 | 119372 | 7540 | 42282 | 99.0/308.0 | 12.98 |
| event_driven | train | 1 | 616241 | 530721 | 530721 | 29043 | 85520 | 31.0/123.0 | 14.07 |
| event_driven | train | 2 | 587128 | 501636 | 501636 | 28969 | 85492 | 66.0/225.0 | 14.60 |
| event_driven | train | 3 | 558014 | 476157 | 476157 | 28776 | 81857 | 102.0/324.0 | 15.00 |
| event_driven | validation | 1 | 84530 | 45465 | 45465 | 2853 | 39065 | 28.0/108.0 | 10.15 |
| event_driven | validation | 2 | 80464 | 42604 | 42604 | 2851 | 37860 | 59.0/196.0 | 10.61 |
| event_driven | validation | 3 | 76367 | 40067 | 40067 | 2831 | 36300 | 91.0/276.0 | 10.97 |

Exact exclusion reasons, overdue counts, lead quantiles and repetition histograms are in the JSON report.

## Station and hierarchical supervision

| View | Targets | Full | Partial | Unmatched | Unique full station-hours | Unique full multi-visit station-hours |
| --- | --- | --- | --- | --- | --- | --- |
| actual | 1540923 | 649804 | 188225 | 702894 | 404180 | 108789 |
| scheduled | 1542449 | 499171 | 203553 | 839725 | 325043 | 80781 |

Underlying station-hours collapse repeated horizon views. An underlying group supports complete consistency if at least one eligible cutoff covers the entire cohort. Complete groups matched exact source visit sets and integer delay sums. Means were compared at an absolute tolerance of 1e-10 minutes. Partial groups retain their own subset means and mask.

| View | Split | Horizon | Size | Groups | Full | Partial | None | Mean coverage % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| actual | test | 1 | multi_visit | 28086 | 19340 | 8036 | 710 | 85.24 |
| actual | test | 1 | singleton | 70583 | 56255 | 0 | 14328 | 79.70 |
| actual | test | 2 | multi_visit | 28078 | 8717 | 13982 | 5379 | 57.34 |
| actual | test | 2 | singleton | 70496 | 27734 | 0 | 42762 | 39.34 |
| actual | test | 3 | multi_visit | 28065 | 2392 | 12069 | 13604 | 29.00 |
| actual | test | 3 | singleton | 70325 | 10533 | 0 | 59792 | 14.98 |
| actual | train | 1 | multi_visit | 115842 | 78851 | 34279 | 2712 | 85.15 |
| actual | train | 1 | singleton | 261975 | 209850 | 0 | 52125 | 80.10 |
| actual | train | 2 | multi_visit | 115839 | 35994 | 58725 | 21120 | 57.96 |
| actual | train | 2 | singleton | 261950 | 103809 | 0 | 158141 | 39.63 |
| actual | train | 3 | multi_visit | 115833 | 10109 | 51560 | 54164 | 29.95 |
| actual | train | 3 | singleton | 261914 | 40522 | 0 | 221392 | 15.47 |
| actual | validation | 1 | multi_visit | 8456 | 5698 | 2426 | 332 | 83.18 |
| actual | validation | 1 | singleton | 28865 | 22529 | 0 | 6336 | 78.05 |
| actual | validation | 2 | multi_visit | 8456 | 2465 | 4030 | 1961 | 53.71 |
| actual | validation | 2 | singleton | 28862 | 10446 | 0 | 18416 | 36.19 |
| actual | validation | 3 | multi_visit | 8456 | 678 | 3118 | 4660 | 25.53 |
| actual | validation | 3 | singleton | 28842 | 3882 | 0 | 24960 | 13.46 |
| scheduled | test | 1 | multi_visit | 28162 | 14981 | 11601 | 1580 | 76.17 |
| scheduled | test | 1 | singleton | 70665 | 47381 | 0 | 23284 | 67.05 |
| scheduled | test | 2 | multi_visit | 28152 | 5418 | 14642 | 8092 | 45.80 |
| scheduled | test | 2 | singleton | 70556 | 20341 | 0 | 50215 | 28.83 |
| scheduled | test | 3 | multi_visit | 28134 | 1448 | 10618 | 16068 | 22.48 |
| scheduled | test | 3 | singleton | 70359 | 7534 | 0 | 62825 | 10.71 |
| scheduled | train | 1 | multi_visit | 116424 | 58947 | 50416 | 7061 | 74.79 |
| scheduled | train | 1 | singleton | 261763 | 174664 | 0 | 87099 | 66.73 |
| scheduled | train | 2 | multi_visit | 116420 | 21508 | 61502 | 33410 | 45.42 |
| scheduled | train | 2 | singleton | 261731 | 75930 | 0 | 185801 | 29.01 |
| scheduled | train | 3 | multi_visit | 116415 | 5870 | 44962 | 65583 | 22.70 |
| scheduled | train | 3 | singleton | 261693 | 28544 | 0 | 233149 | 10.91 |
| scheduled | validation | 1 | multi_visit | 8518 | 4661 | 3205 | 652 | 75.12 |
| scheduled | validation | 1 | singleton | 28817 | 19047 | 0 | 9770 | 66.10 |
| scheduled | validation | 2 | multi_visit | 8518 | 1701 | 3971 | 2846 | 43.42 |
| scheduled | validation | 2 | singleton | 28814 | 7901 | 0 | 20913 | 27.42 |
| scheduled | validation | 3 | multi_visit | 8518 | 478 | 2636 | 5404 | 19.94 |
| scheduled | validation | 3 | singleton | 28790 | 2817 | 0 | 25973 | 9.78 |

Both station views use the same eligible source cohort. Empty cells have a false target mask and null label. The JSON report has station coverage, missing targets by split/horizon, delay quantiles and group-size distributions.

## Causal inputs and graph coverage

Independent replays covered all 720 hourly indices, all 43,089 event index rows, and 1,124,176 run-state updates. Reconstructed 23 hourly and 23 event-driven public snapshots. The sample includes split boundaries, extreme graph sizes and simultaneous arrival batches. Every sampled cutoff is recorded in JSON.

Recalculated all 765,624 nonempty historical station-hours and all calendar clocks, plus 20 train and 60 station feature samples. Independent training sums, means, population variance and category checks matched the frozen parameters.

Perturbed 800 future events in an isolated fixture and 128 future hierarchy rows at the read boundary. Earlier populations, state, edges, interaction ranks and query choices matched. Snapshots and history also loaded with supervision reads blocked. Strict historical forecast eligibility remains zero.

## Loader and batching

| Operation | Repetitions | Median ms | P95 ms |
| --- | --- | --- | --- |
| loader_initialization_new_instance_with_hashes | 3 | 339.231 | 409.148 |
| warm_hourly_snapshot | 9 | 12.023 | 60.085 |
| event_snapshot_same_station_hour | 9 | 11.942 | 15.015 |
| recent_three_snapshots | 4 | 38.505 | 203.526 |
| aligned_daily_and_weekly | 4 | 20.669 | 159.695 |
| train_supervision_128_keys | 5 | 98.555 | 101.402 |
| station_supervision_three_horizons_two_views | 5 | 71.712 | 74.437 |
| hierarchical_alignment_one_horizon | 5 | 6.84 | 14.974 |
| three_sample_array_batch | 9 | 2.645 | 3.034 |

The largest sampled graph had 1,341 active train nodes, 4,735 stations and 33,716 relation edges. Reference numeric arrays and supporting indexes and masks occupy 4,318,422 bytes. New loader instances verify hashes. OS disk caches may remain warm. Station data use a four-hour LRU and service history loads on first use. The three-snapshot NumPy batch verified type-specific offsets and within-sample edges.

## Baseline readiness

| Baseline | Available inputs and targets | Outstanding condition |
| --- | --- | --- |
| Persistence | Last eligible run delay and previous completed station-hour values | Specify missing-history fallback and compare separately by issue family and horizon. |
| Historical average | Training-only cohort and cutoff-local historical averages | Specify grouping, weighting and freeze the fallback policy. |
| RSTGCN | Static topology, hourly station cohort and separate five-field baseline view | Align minute/hour units, first 168 hours, horizons and event-clock assumptions. Original station-hour assembly and exact split are unverified. |
| GAT-LSTM-GRU-MoE | Typed run/time history, topology, and comparable train-visit supervision | Verify original protocol and adapt high-speed-rail feature definitions and horizon/task alignment before comparison. |

Baseline training and scoring await a separate task. Match eligible cohorts, units, horizons, and historical context when the protocols are approved. [Retained experimental protocol](./experimental_protocol.md)

[Model input contract](./model_input_contract.md) · [Learning handoff](./learning_phase_handoff.md) · [Release freeze manifest](../../configs/data_layer_release.json)
