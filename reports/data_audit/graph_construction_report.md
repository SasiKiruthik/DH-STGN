# DH-STGN Task 4 production graph validation

The evaluated release uses a sparse static-plus-delta graph on official RSTGCN September 2024. The user approved expiration when the latest eligible observation exceeds six hours. A fresh eligible observation can reactivate a stale run. Eligible terminal evidence closes that candidate run. The approved architecture and all four prediction heads govern the release.

## Input integrity and static graph

The five raw files, four Task 2 Parquet files, 14 Task 3 Parquet files, both prior release manifests and the diagram were fingerprinted before and after production. The current repo commit is recorded in the preserved policy diagnostic.

| Static check | Result |
| --- | --- |
| TMA_observations_unmapped | 30 |
| component_sizes | [4727, 6, 2] |
| directed_connectivity_edges | 18672 |
| leading_zero_service_ids | 745 |
| literal_NAN_mapped | True |
| nonpositive_distance_connectivity_records | 5 |
| released_topology_records | 9336 |
| schedule_visit_occurrences | 85055 |
| station_nodes | 4735 |
| train_service_ids | 3892 |
| train_services_with_unknown_frozen_category | 399 |

Task 2 manifest SHA-256 is `3712334630466c544e438bbdfeb4c7d45f3d8f905cf9c1abc9c928eeb5d7b79d`. Task 3 manifest SHA-256 is `84bd53decb1658f8030ec1d6edceb313ba31bbf96987ffd745f9aebbd90b6f9f`. Diagram SHA-256 is `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`. [Training expiration review](./graph_expiration_diagnostic.md)

## Sparse dynamic graph and cutoff semantics

Every hourly replay uses persistent station indices, separate candidate run identities and only eligible observations strictly before cutoff. Event-driven requests reconstruct the graph from indexed deltas, with one cutoff per minute batch at candidate arrival minute +1. Terminal updates and affected-run counts remain audit metadata. The Task 3 station and temporal tables remain separate immutable dependencies.

Both station-edge orientations retain original topology row identity. The released five nonpositive distances retain connectivity and have null usable distance. Observed edges use the latest run-specific arrival and a separate reverse relation. Scheduled edges use upcoming static occurrences and retain overdue leads. Potential interactions are undirected pairs using shared upcoming stations within an inclusive 30-minute timetable window. Degree is at most 16 after symmetrization. Shared-segment timing and physical interference remain unverified.

| Split | Hourly cutoffs | Mean active trains | Max active trains | Max edges | Candidate pairs | Retained pairs | Dropped pairs | Isolated train exposures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context | 168 | 1086.13 | 1347 | 33270 | 195857 | 195833 | 24 | 52438 |
| test | 112 | 1201.96 | 1354 | 33558 | 154402 | 154386 | 16 | 35840 |
| train | 386 | 1213.92 | 1375 | 33716 | 531708 | 531651 | 57 | 126524 |
| validation | 54 | 1192.76 | 1322 | 32882 | 72481 | 72473 | 8 | 17510 |

| Split | Released station edges | Observed | Scheduled | Reverse observed | Reverse scheduled | Potential interaction |
| --- | --- | --- | --- | --- | --- | --- |
| context | 3136896 | 182470 | 512985 | 182470 | 512985 | 391666 |
| test | 2091264 | 134620 | 377128 | 134620 | 377128 | 308772 |
| train | 7207392 | 468573 | 1314318 | 468573 | 1314318 | 1063302 |
| validation | 1008288 | 64409 | 180402 | 64409 | 180402 | 144946 |

| Split | Event cutoffs | Mean active runs | Max active runs |
| --- | --- | --- | --- |
| context | 9969 | 1103.61 | 1356 |
| test | 6720 | 1203.43 | 1367 |
| train | 23160 | 1215.50 | 1389 |
| validation | 3240 | 1194.37 | 1335 |

Degree histograms and graph size quantiles are in the JSON report. Event interaction adjacency is reconstructed on demand. Event-wide active counts are indexed without materializing national event snapshots. [Node, edge and history specification](./graph_specification.md)

## Forecast issuance and original targets

Hourly and updated-run passenger queries are issued for the next supported one, two or three static visit occurrences. They are persisted before supervision is joined. Context is history-only. The outcome join checks the exact occurrence, Task 3 whole-run quarantine, same split and strictly positive realized lead. Target availability and realized lead are kept in separate supervision files. Reported departure validity and independent provenance remain distinct.

| Family | Queries | Supervised queries | Unique supervised visits |
| --- | --- | --- | --- |
| hourly_joint | 1,871,848 | 1,444,685 | 659,039 |
| event_driven | 2,513,012 | 2,015,574 | 735,193 |

| Family | Split | Step | Queries | Supervised | Severe | Overdue scheduled | Median realized minutes | P95 realized minutes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly_joint | test | 1 | 134620 | 91123 | 14728 | 51752 | 26.0 | 140.0 |
| hourly_joint | test | 2 | 124801 | 90213 | 14749 | 19744 | 73.0 | 275.0 |
| hourly_joint | test | 3 | 117707 | 85287 | 14315 | 10217 | 120.0 | 403.0 |
| hourly_joint | train | 1 | 468573 | 373179 | 70145 | 180390 | 27.0 | 149.0 |
| hourly_joint | train | 2 | 435126 | 371098 | 70375 | 73734 | 76.0 | 294.0 |
| hourly_joint | train | 3 | 410619 | 351686 | 68123 | 40039 | 125.0 | 429.0 |
| hourly_joint | validation | 1 | 64409 | 28332 | 3889 | 24069 | 24.0 | 134.0 |
| hourly_joint | validation | 2 | 59720 | 27773 | 3854 | 9608 | 66.0 | 264.0 |
| hourly_joint | validation | 3 | 56273 | 25994 | 3686 | 5077 | 109.0 | 383.0 |
| event_driven | test | 1 | 178545 | 133544 | 16179 | 48459 | 30.0 | 118.0 |
| event_driven | test | 2 | 170069 | 126008 | 15882 | 23774 | 65.0 | 215.0 |
| event_driven | test | 3 | 161654 | 119372 | 15497 | 13826 | 99.0 | 308.0 |
| event_driven | train | 1 | 616241 | 530721 | 74651 | 167932 | 31.0 | 123.0 |
| event_driven | train | 2 | 587128 | 501636 | 73251 | 86297 | 66.0 | 225.0 |
| event_driven | train | 3 | 558014 | 476157 | 71434 | 52293 | 102.0 | 324.0 |
| event_driven | validation | 1 | 84530 | 45465 | 4614 | 22242 | 28.0 | 108.0 |
| event_driven | validation | 2 | 80464 | 42604 | 4522 | 11032 | 59.0 | 196.0 |
| event_driven | validation | 3 | 76367 | 40067 | 4396 | 6548 | 91.0 | 276.0 |

| Family | Mutually exclusive outcome | Queries |
| --- | --- | --- |
| hourly_joint | already_observed | 19726 |
| hourly_joint | eligible | 1444685 |
| hourly_joint | no_eligible_exact_visit | 389220 |
| hourly_joint | target_at_or_before_issue | 18217 |
| event_driven | already_observed | 37410 |
| event_driven | eligible | 2015574 |
| event_driven | no_eligible_exact_visit | 459858 |
| event_driven | target_at_or_before_issue | 170 |

Repeated query histograms and disjoint outcomes are recorded separately from the overlapping scheduled-overdue condition. The underlying visit labels are identical to Task 3. The project retains all four heads and zero independently observed departure labels.

## Station hierarchy and probabilistic scope

The actual-hour view reconciles 1,540,923 original supervised station-horizon targets. The sparse interval join preserves the scheduled-hour sensitivity on the same Task 3 cohort. Station cells without observations have a null target and a false availability mask. Alignment counts exact source visit membership at the same cutoff and interval. Partial alignment retains the original full station target and a distinct matched-subset diagnostic. Direct consistency requires the full-cohort mask.

| View | Station targets | Full | Partial | None | Matched visits | All visits | Mean group coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| actual | 1540923 | 649804 | 188225 | 702894 | 1217286 | 2324559 | 48.54% |
| scheduled | 1542449 | 499171 | 203553 | 839725 | 998638 | 2324436 | 39.09% |

Membership and target fields stay outside graph input loading. Probabilistic aggregation and the partial-cohort loss design remain Learning-phase decisions.

## Normalization, temporal loader and leakage tests

Frozen Task 3 station, temporal and service-history definitions reuse their original parameters. New run-state fields are fitted once per distinct state exposed in training. Age and dynamic relations are fitted on training-hour exposures, with repeated exposures counted explicitly. Static edge parameters use each released record once. Validation and test values do not enter fits. The schema lists numeric, categorical, binary, and derived missingness columns.

Recent, daily, weekly and event histories carry separate cutoffs, true time offsets and run-presence masks. The loader validated empty relations, index bounds, finite encoded values, query masking, and independent supervision access. PyTorch and PyTorch Geometric were absent in the local environment. The graph loader uses NumPy and existing Arrow/Polars tools.

| Public loader check | Seconds |
| --- | --- |
| elapsed_seconds | 3.747 |
| empty_and_first_hour_seconds | 1.886 |
| event_snapshot_seconds | 0.029 |
| four_snapshot_history_seconds | 0.726 |

| Materialization | Elapsed seconds | Process peak RSS (MiB) |
| --- | --- | --- |
| 1 | 31.055 | 3337.59 |
| 2 | 32.089 | 4530.34 |

Total measured production time was 77.198 s. Peak process RSS was 4530.34 MiB. The two full staged runs matched logical Parquet fingerprints, order, data types, supervision masks, split and normalization. Per-stage runtimes and table schemas are recorded in JSON.

Before materialization test gate

```text
.......................................................                  [100%]
55 passed in 6.91s
```

After materialization test gate

```text
.......................................................                  [100%]
55 passed in 7.54s
```

## Output inventory

| Path | Rows | Bytes | Logical SHA-256 |
| --- | --- | --- | --- |
| dynamic/event_cutoff_index.parquet | 43089 | 347861 | 62e53735308434cdb499f9b67c50720d166494eaf56b2afdafc8b16f43e577f2 |
| dynamic/station_feature_index.parquet | 720 | 4819 | 560868b2e0de8f7e363e140fb969d45d4bb72cecd8b9f11078fb7a0d944a69e3 |
| dynamic/terminal_updates.parquet | 54314 | 417409 | 32e156fe2b46394660543565f2e0569bf8482e25426820dcb1c837e7a7eda93a |
| dynamic/train_node_updates.parquet | 1124176 | 33904419 | f151311268b09b044c17f97842c2e908c04a857af73ba230f50ea11c506a766f |
| graph_snapshot_index.parquet | 720 | 27849 | 08340aeb40fb8d8b991afe9cef383a427669a11f1f47da451211dac8b86d4b35 |
| static/station_edges.parquet | 18672 | 277744 | 51689d13e43969858dc5f369c8054760e9d6d1a20c82af6170b44a14ed53fa2f |
| static/station_nodes.parquet | 4735 | 31008 | 90d7345a356b14161bdb78efebd1148d824f79c60560d1d552d044d7f2822edb |
| static/train_route_templates.parquet | 85055 | 1951288 | ee0aec4cf2e1164baee55483e1e5bdecbb65a2b55f9b8df0acffabb15af5526b |
| static/train_run_index.parquet | 57485 | 287428 | d1c6e7f54e563fba1f6c7a5e2f408f52bc1e9544f200c4272db1ba0d057daeb3 |
| static/train_service_index.parquet | 3892 | 22582 | 5b24b0be7ae19a552a5cc300ff311fa12c5ba974c1f07a0da19adf8a38086402 |
| supervision/event_driven_train_queries.parquet | 2513012 | 61746759 | 0729e78022c369234ba41f2aec5c1c971958e136c14b4d5fd586d8112278d633 |
| supervision/event_driven_train_supervision.parquet | 2513012 | 31813468 | f612029030b548a02226da10565509f8e5882f9a7fbce77f22875ecd358cbd11 |
| supervision/hierarchical_alignment.parquet | 3083372 | 18647000 | c8ca8991bc0658570251f3c46d9bfd3b53c8a367b0ecdb5b16aec1804922d004 |
| supervision/hierarchical_matches.parquet | 2215924 | 19849915 | 9a89d593700d3e59cff4cb5ebd11adc813296f9e6a4ac5e5ff39d2c5644c9389 |
| supervision/hourly_joint_train_queries.parquet | 1871848 | 41124396 | a747c8dc99794857ec56861bca28bcfbfbcef849d4db1d4c1149378f7f8dffe9 |
| supervision/hourly_joint_train_supervision.parquet | 1871848 | 22863007 | 8db6616d80c776538679676cc103fc7b021ae0c1ee2a28968e9d2fb16e45eff8 |
| supervision/station_forecast_index.parquet | 1647 | 20194 | e69e06b8d3775b5ab794e85a798db03e83c50a146334a5bf2b94351393361adc |

Graph manifest, schema and fitted parameters are published alongside the tables. [Graph manifest](../../data/graphs/rstgcn_v1/graph_manifest.json) · [Graph schema](../../data/graphs/rstgcn_v1/graph_schema.json) · [Graph normalization](../../data/graphs/rstgcn_v1/graph_normalization_parameters.json)

## Scientific limitations and next review

Source date keys and candidate event availability are retrospective assumptions. Verified issue times, operating rosters and independent departure events remain unavailable. Strict historical forecasting eligibility is zero. Six-hour expiry is an engineering staleness policy. Potential interactions carry no verified physical conflict or causal interpretation. Model self-loops, sampling weights, temporal neural sequence lengths and all architecture implementation remain deferred. Task 4 is ready for review before Task 5.

## Independent post-publication checks

Verified published artifact sizes, hashes, schemas and counts against the release manifest, and reverified the pinned inputs. Snapshot arrays matched when reads of hierarchy, labels and target membership were blocked. Temporal history also loaded with that guard. The numeric node view has 96 train and 101 station columns. Categorical indices and validity masks are returned separately. All 17 Parquet and three JSON files total 233,408,642 bytes.

| JSON artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| graph_manifest.json | 42,388 | 459ae3bc25df5af71b92cc6acc5c4fe2a732ed6963b779568a7b9c572f5dbd63 |
| graph_normalization_parameters.json | 15,382 | d7d14a1e14dd0588827ae0d56076e8d26453dc6324beac53069357be7612ef8a |
| graph_schema.json | 13,726 | 4d78c3f7369d33bd6cadf551c14758c0121d5a99f6a36d9d2b3ea0e0547d3df0 |
