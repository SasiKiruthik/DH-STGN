# DH-STGN Task 3 production feature validation

Task 3 published deterministic retrospective feature tables and supervision metadata from official RSTGCN September 2024. All 1,282,325 original visits retain their source identity and reported labels. The station feature grid contains 3,409,200 station-hours. 775,035 train visits qualify as supervised target candidates. Train cutoff and lead time remain unassigned pending selection of a train sampling policy.

## Input integrity

The same SHA-256 values were verified before generation, after each materialization and before publication. The Task 2 manifest also matches its saved validation report. The approved architecture and all four heads govern the release.

| Input | SHA-256 |
| --- | --- |
| stations_zones_mapping.json | `732308d17b3006856536061fdbe762026ca9d84489fa6b882d68d6cd4936e492` |
| README.md | `36b3ceb0b48f9d890a39cd5eafd197eb6d4db5535d413afbc594ee7918a5005b` |
| IRN_edges.csv | `127b933ca1baa1c23f595f6bb71f310634199be88c67a139a88f27912f702cb2` |
| train_delays_Sep2024.json | `b0864d086db014359f6253aaa19b010b0c33767c56e0bc56730e27a7374aa382` |
| train_routes_delays_Sep2024.csv | `8d9f04bff1b935bfb9b30aa37af630471b74dd1739a01310e3f298b68ca80482` |

| Task 2 table | Rows | SHA-256 |
| --- | --- | --- |
| railway_topology.parquet | 9,336 | `57c53a07e3d3cc3a660a20fc1cda683f54fd4a39dbef6c2c6a97d6a53d173e70` |
| station_metadata.parquet | 4,735 | `87b3038175c0fc843e71822d7756ae7d65b8fcaff16a563bf9be7e357418ef67` |
| train_observations.parquet | 1,282,325 | `16458f8d06b0f5587dea95c1da5effe2ace7858cd6a744e5dac3a3b3c264f418` |
| train_schedules.parquet | 85,055 | `99a6facfbfb84c1d5844be5e9325b92694e44258f0bc1067a17454f6168c5d65` |

Task 2 manifest SHA-256 is `3712334630466c544e438bbdfeb4c7d45f3d8f905cf9c1abc9c928eeb5d7b79d`. Architecture diagram SHA-256 is `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`.

## Approved split and cutoff contract

| Partition | Start inclusive | End exclusive | Hours |
| --- | --- | --- | --- |
| context | 2024-09-01T00:00:00 | 2024-09-08T00:00:00 | 168 |
| train | 2024-09-08T00:00:00 | 2024-09-24T02:00:00 | 386 |
| validation | 2024-09-24T02:00:00 | 2024-09-26T08:00:00 | 54 |
| test | 2024-09-26T08:00:00 | 2024-10-01T00:00:00 | 112 |

The 60-minute grid, 1/2/3-hour station horizons, 168-hour context, severe threshold of 60 minutes and delay units of minutes follow the approved retrospective configuration. The split approximates the paper's evaluation. Candidate event minutes serve as availability proxies on an assumed Asia/Kolkata wall clock. Verified event times and observation publication times remain unavailable. The strict historical forecasting cohort is empty.

An event must be strictly earlier than cutoff for historical inputs. Station features use completed intervals only. Later rolling-origin cutoffs may use earlier eligible validation and test history. Fitted parameters remain frozen. The target timing screen may depend on a later stop. It is confined to target tables. Historical input eligibility uses a row's own clock and label evidence against the static ordered schedule. [Definitions, support and leakage risks](./feature_specification.md)

## Feature inventory and coverage

Train snapshots use past arrivals and the conditional route context of the latest known stop. Scheduled progress describes the release template. Station features use arrival-weighted means, distinct train-run counts, daily and weekly lags, local history and completed-hour neighbour statistics over released connectivity. The baseline view has separate arrival and departure binning and template headway. Its channels share the duplicated source labels. [Definitions, support and leakage risks](./feature_specification.md)

| Table | Continuous | Categorical | Binary | Bounded calendar |
| --- | --- | --- | --- | --- |
| train_features | 50 | 2 | 2 | 0 |
| station_features | 39 | 2 | 14 | 0 |
| temporal_features | 0 | 2 | 1 | 4 |
| baseline_station_features | 5 | 0 | 0 | 0 |

| Feature table | Context rows | Training rows | Validation rows | Test rows |
| --- | --- | --- | --- | --- |
| train_features | 256,466 | 646,541 | 88,640 | 187,271 |
| station_features | 795,480 | 1,827,710 | 255,690 | 530,320 |
| temporal_features | 168 | 386 | 54 | 112 |
| baseline_station_features | 172,734 | 428,124 | 58,392 | 124,728 |

The JSON report contains null counts and percentages for every column and non-null feature coverage per split. Each station history lag and rolling window has a count and mask. Train window redundancy counts compare membership with the next shorter window on the same cutoff rows.

| Train window diagnostic | Value |
| --- | --- |
| window_1h_has_history | 1178918 |
| window_1h_mean_count | 2.6696301184645583 |
| window_3h_has_history | 1178918 |
| window_3h_mean_count | 5.9142425512206955 |
| window_3h_same_as_1h | 159649 |
| window_6h_has_history | 1178918 |
| window_6h_mean_count | 9.55328021117669 |
| window_6h_same_as_3h | 298378 |
| window_24h_has_history | 1178918 |
| window_24h_mean_count | 27.014923005671303 |
| window_24h_same_as_6h | 121453 |
| window_168h_has_history | 1178918 |
| window_168h_mean_count | 156.09091472010775 |
| window_168h_same_as_24h | 68885 |

Cutoff-local streams contain 1,182,876 arrival events and 1,182,824 baseline departure events. An absent row in the sparse completed-hour view represents zero observations and unavailable delay statistics.

| Eligible arrivals per station-hour | Station-hours |
| --- | --- |
| 0 | 2,643,576 |
| 1 | 528,663 |
| 2 | 140,451 |
| 3 | 52,694 |
| 4 | 22,824 |
| 5 | 10,859 |
| 6 | 5,313 |
| 7 | 2,630 |
| 8 | 1,173 |
| 9 | 548 |
| 10 | 268 |
| 11 | 120 |
| 12 | 41 |
| 13 | 25 |
| 14 | 11 |
| 15 | 1 |
| 16 | 3 |

## Targets, cohort reconciliation and sensitivity

Reported arrival and departure labels are valid on 1,282,325 and 1,282,325 visits. Zero departures have independent provenance. Both source values and the independent mask are carried separately. Scheduled dwell is available for supported timetable visits. No actual dwell label was generated.

| Split | Severe class | Eligible visit targets |
| --- | --- | --- |
| test | 0 | 129,368 |
| test | 1 | 16,510 |
| train | 0 | 502,686 |
| train | 1 | 76,509 |
| validation | 0 | 45,221 |
| validation | 1 | 4,741 |

Stations with empty target hours retain an unavailable target and a zero contributing count after the documented sparse join. Both target views use identical visit identities. Every published nonempty station target mean reconciled exactly to the stored sum and count of its membership list. Membership and interval joins are supervision-only.

| Basis | Split | Hour horizon | Full target grid | Available targets | Masked empty | Visit memberships |
| --- | --- | --- | --- | --- | --- | --- |
| actual | test | 1 | 530,320 | 98,669 | 431,651 | 145,878 |
| actual | test | 2 | 525,585 | 98,574 | 427,011 | 145,773 |
| actual | test | 3 | 520,850 | 98,390 | 422,460 | 145,574 |
| actual | train | 1 | 1,827,710 | 377,817 | 1,449,893 | 579,195 |
| actual | train | 2 | 1,822,975 | 377,789 | 1,445,186 | 579,164 |
| actual | train | 3 | 1,818,240 | 377,747 | 1,440,493 | 579,115 |
| actual | validation | 1 | 255,690 | 37,321 | 218,369 | 49,962 |
| actual | validation | 2 | 250,955 | 37,318 | 213,637 | 49,959 |
| actual | validation | 3 | 246,220 | 37,298 | 208,922 | 49,939 |
| scheduled | test | 1 | 530,320 | 98,827 | 431,493 | 145,878 |
| scheduled | test | 2 | 525,585 | 98,708 | 426,877 | 145,745 |
| scheduled | test | 3 | 520,850 | 98,493 | 422,357 | 145,509 |
| scheduled | train | 1 | 1,827,710 | 378,187 | 1,449,523 | 579,195 |
| scheduled | train | 2 | 1,822,975 | 378,151 | 1,444,824 | 579,151 |
| scheduled | train | 3 | 1,818,240 | 378,108 | 1,440,132 | 579,102 |
| scheduled | validation | 1 | 255,690 | 37,335 | 218,355 | 49,962 |
| scheduled | validation | 2 | 250,955 | 37,332 | 213,623 | 49,959 |
| scheduled | validation | 3 | 246,220 | 37,308 | 208,912 | 49,935 |

| Common cohort sensitivity | Value |
| --- | --- |
| common_eligible_visits | 775035 |
| visits_changing_hour | 227635 |
| actual_nonempty_hours | 513807 |
| scheduled_nonempty_hours | 514349 |
| shared_nonempty_hours | 419834 |
| nonempty_hour_union | 608322 |
| shared_hours_with_different_means | 143617 |
| shared_hours_mean_absolute_difference_minutes | 16.037835351260057 |

Purged 9 cutoff/horizon pairs (42,615 nominal station targets) whose windows would cross a split boundary. No supervised visit appears in multiple partitions. 5,163 candidate runs have evidence spanning partitions or the grid edge. The first-exclusion accounting records the incremental rows removed by the whole-run gate.

| Mutually exclusive visit outcome | Rows |
| --- | --- |
| actual_outside_supervised_grid | 18,752 |
| actual_scheduled_partition_disagreement | 1,667 |
| candidate_run_crosses_boundary | 102,688 |
| context_only | 243,935 |
| eligible | 775,035 |
| scheduled_outside_supervised_grid | 880 |
| task2_timing_screen | 139,368 |

| Overlapping visit condition | Rows |
| --- | --- |
| task2_timing_ineligible | 139,368 |
| actual_outside_supervised_grid_or_null | 356,743 |
| scheduled_outside_supervised_grid_or_null | 311,254 |
| different_or_unassessed_partition | 83,563 |
| run_crosses_split_all_source_rows | 151,460 |
| unmapped_station | 30 |

## Normalization and numeric access

Numerical z-scores use only training-eligible cutoff rows in the corresponding feature view. A zero-variance feature uses unit scale. Missing continuous values encode as zero after standardization with a missingness indicator. Category index 0 is reserved for unseen or missing values. Canonical targets retain their original units. Training moment summaries contain minima, maxima, population skewness and deterministic stride-sampled quantiles. The normalization file contains parameters for each allowlisted feature. The streaming access API applies the frozen parameters and rejects supervision tables. [Normalization parameters](../../data/preprocessed/rstgcn_v1/normalization_parameters.json)

## Deferred and unsupported

Operational occupancy, crowding, signal status, dispatch priority, verified date-specific service intensity and measured congestion are unavailable. Scheduled headway and passage intensity describe undated, conditional timetable templates. Historical graph availability remains unverified. The three released components and all 9,336 edge records are preserved. The five nonpositive edge distances are unavailable as numerical distances and retain connectivity. TMA remains unmapped.

Next-stop and multi-stop training are conditional on later choices about issue time, roster and censoring. Fixed time-ahead train predictions need a separate target matching rule. The station horizons apply to station-hour targets. Physical additional dwell and passenger ETD calibration remain later research decisions.

## Acceptance and reproducibility

Two independent materializations matched logical fingerprints, schema, counts, values, exact split membership and normalization. The staged checks used original label reconciliation, split isolation, sparse target cohort verification and a full normalized numeric read-back. Tests exercised future perturbation, future chronology, weighted rolling features, split edges, ID integrity, training-fit isolation and unknown categories.

Before materialization, `python -B -m pytest -q -p no:cacheprovider` returned exit code 0.

```text
..........................................                               [100%]
42 passed in 2.48s
```

After materialization, `python -B -m pytest -q -p no:cacheprovider` returned exit code 0.

```text
..........................................                               [100%]
42 passed in 5.73s
```

| Build | Wall seconds | Process peak RSS MiB |
| --- | --- | --- |
| 1 | 119.255 | 2719.16 |
| 2 | 137.553 | 2960.60 |

Per-stage runtimes and process high-water memory are recorded in JSON. The second peak includes the first materialization.

## Output inventory

| Parquet table | Rows | Bytes | Logical fingerprint |
| --- | --- | --- | --- |
| `train_features.parquet` | 1,178,918 | 136,561,754 | `6fd397859e6a94f86b85ee2c70abfa9fafba0a0a32d62277a9fef02073493ced` |
| `station_features.parquet` | 3,409,200 | 53,956,483 | `9ce6b2d5912410e33c339f55a2adc90df5cad0c88bd4e672e1dafea8d58865cd` |
| `temporal_features.parquet` | 720 | 9,057 | `e53223fd10e540bafd44ece3295b0de5e2f0116763453a2bc49f61048a47c9f5` |
| `spatial_features.parquet` | 4,735 | 44,726 | `90d7345a356b14161bdb78efebd1148d824f79c60560d1d552d044d7f2822edb` |
| `topology_features.parquet` | 9,336 | 114,456 | `deb9d9b316c4501a3fef1abcd0d79cda18250dc8c3319273cd138f36d60f1242` |
| `route_features.parquet` | 85,055 | 1,473,704 | `1ca3a4fd243f801471be2e919fb5f2cc14124f22affa1f6420462615ec96cbbe` |
| `timetable_slots.parquet` | 33,283 | 117,876 | `8752f14fd82ffba7d0ad03f5e9e3f8accf78529f84bda52497ac3c73c28b6caa` |
| `station_hour_observations.parquet` | 765,624 | 7,886,860 | `0df05672d5c602553246142b8e20e9338627965b91490e03f2860ecbac57f1b2` |
| `train_prediction_targets.parquet` | 1,282,325 | 38,749,633 | `3f5cf87ed0a93baf0469eabe911be7fd17fd046b95c6060fbea6076d57b8492d` |
| `station_prediction_targets.parquet` | 513,807 | 1,952,402 | `06b1ac06997edfbdfbfd15f408126ae259a30afbc2876417b6772f07de3eb251` |
| `station_targets_scheduled_sensitivity.parquet` | 514,349 | 1,935,463 | `cf9dc1fcf8940012083755a121ab121030380aa438f8dafcebecdc3e58349bef` |
| `station_target_intervals.parquet` | 1,647 | 19,948 | `e69e06b8d3775b5ab794e85a798db03e83c50a146334a5bf2b94351393361adc` |
| `hierarchical_target_membership.parquet` | 1,550,070 | 9,146,177 | `4aae40ca6bd431620606693172123413ab67db9c0c78529fce724c4c422638a7` |
| `baseline_station_features.parquet` | 784,962 | 8,001,810 | `76cc59821aad4b59bfcbf712333c58ebb46b0a7009633b75672a0399ddae392d` |

The feature, split and normalization manifests are alongside the Parquet tables. Target tables are sparse and join with `station_target_intervals.parquet` for cutoff, horizon and explicit interval boundaries. Cross the interval index with mapped stations to recover masked empty cells. Baseline empty rows use the station-hour index and conditional template headway from `timetable_slots.parquet`. [Feature manifest](../../data/preprocessed/rstgcn_v1/feature_manifest.json) · [Split manifest](../../data/preprocessed/rstgcn_v1/split_manifest.json)

Task 3 is ready for review at the feature engineering gate.

## Post-publication validation

An independent check matched all published Parquet hashes, row counts and schemas to the manifest, then confirmed the raw, intermediate, configuration and architecture hashes. It tested the frozen numeric input API, checked canonical model columns for NaN and infinity, and confirmed the training-row counts used for fitting. The read-back verified the inclusive severe threshold and the absence of assigned train sampling cutoffs.

The two core builds took 256.808 seconds in total. The production directory contains 260,491,479 bytes.

| JSON artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| feature_manifest.json | 145,623 | 84bd53decb1658f8030ec1d6edceb313ba31bbf96987ffd745f9aebbd90b6f9f |
| normalization_parameters.json | 368,079 | a6fb4215fcd36aadc2cd76c0dd1891304ed9e8c7753087966169fb961e283e1f |
| split_manifest.json | 7,428 | 2929404e73d6cafcd353c94df3013f9e64bae4d6171d141c3de3df675dc7ab3a |
