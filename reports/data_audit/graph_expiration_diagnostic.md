# DH-STGN Task 4 graph construction review

The static graph and training-only expiration sensitivity were validated. Production graph publication is pending approval of the stale-run policy. The release lacks a verified observation roster, cancellation records and physical completion times. These diagnostics quantify graph exposure and coverage of eligible retrospective labels.

## Input integrity and static graph

Verified all five raw files, four Task 2 Parquet files, 14 Task 3 Parquet files, both prior release manifests and the architecture before and after the diagnostic. Git baseline `e9d39e01e375629b1c72766e8aee1da9e735f0fe`.

| Static check | Result |
| --- | --- |
| station_nodes | 4735 |
| released_topology_records | 9336 |
| directed_connectivity_edges | 18672 |
| component_sizes | [4727, 6, 2] |
| nonpositive_distance_connectivity_records | 5 |
| train_service_ids | 3892 |
| leading_zero_service_ids | 745 |
| train_services_with_unknown_frozen_category | 399 |
| schedule_visit_occurrences | 85055 |
| literal_NAN_mapped | True |
| TMA_observations_unmapped | 30 |

PyTorch and PyTorch Geometric availability is reported in JSON. Framework-independent validation uses Polars, NumPy, PyArrow and SciPy. [Graph design and field availability](./graph_specification.md)

## Training-only roster replay

Replayed 386 hourly cutoffs and 23,160 distinct event-driven cutoffs. 31,671 candidate runs had eligible training events. 1,680 of these runs had no eligible terminal evidence before the training boundary. This count includes right-censored runs.

Context initialized the state stream. Training outcomes were joined only after defining the next three scheduled occurrence queries. The event-driven coverage column issues queries for the updated runs. Its active counts include all causally active runs. Fixed caps compare observation age inclusively. The schedule-aware policy clips its expiration to 2–12 hours after the last eligible observation and includes a 60-minute grace after the next candidate scheduled stop. If that stop lacks a candidate time, it uses the two-hour cap.

| Policy | Mean hourly active | P95 hourly active | Max hourly active | Mean event-cutoff active | Mean hourly age >2 h | Expired state intervals | Observed reactivations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| terminal_only | 1,557.0 | 1,827.0 | 1,879 | 1,559.2 | 446.9 | 0 | 0 |
| age_120m | 1,110.2 | 1,239.8 | 1,284 | 1,111.8 | 0.0 | 36,388 | 32,675 |
| age_240m | 1,195.0 | 1,323.8 | 1,357 | 1,196.5 | 84.8 | 6,229 | 4,936 |
| age_360m | 1,213.9 | 1,340.5 | 1,375 | 1,215.5 | 103.8 | 1,924 | 1,185 |
| age_480m | 1,220.3 | 1,346.5 | 1,380 | 1,221.9 | 110.1 | 817 | 324 |
| age_720m | 1,226.5 | 1,354.8 | 1,391 | 1,228.1 | 116.4 | 472 | 60 |
| age_1440m | 1,239.9 | 1,368.8 | 1,402 | 1,241.5 | 129.8 | 416 | 20 |
| next_schedule_with_bounded_grace | 1,177.3 | 1,304.8 | 1,347 | 1,178.7 | 67.1 | 14,877 | 13,396 |

| Policy | Hourly queries | Hourly supervised queries | Unique hourly visits | Unique hourly coverage vs terminal-only | Event-driven supervised queries |
| --- | --- | --- | --- | --- | --- |
| terminal_only | 1,466,610 | 1,100,443 | 494,179 | 100.000% | 1,508,514 |
| age_120m | 1,206,662 | 1,014,339 | 494,179 | 100.000% | 1,508,514 |
| age_240m | 1,296,403 | 1,083,378 | 494,179 | 100.000% | 1,508,514 |
| age_360m | 1,314,318 | 1,095,963 | 494,179 | 100.000% | 1,508,514 |
| age_480m | 1,319,503 | 1,098,795 | 494,179 | 100.000% | 1,508,514 |
| age_720m | 1,323,486 | 1,099,964 | 494,179 | 100.000% | 1,508,514 |
| age_1440m | 1,330,055 | 1,100,433 | 494,179 | 100.000% | 1,508,514 |
| next_schedule_with_bounded_grace | 1,276,556 | 1,071,600 | 494,179 | 100.000% | 1,508,514 |

These are training replay opportunities and observed-label coverage checks. Repeated predictions of a visit count separately as queries. The missing-label count and station-step breakouts are available in JSON. The terminal-only policy is a reference for comparing roster exposure. No completion, cancellation or physical activity class was inferred from observation age. The grace and cap values are diagnostic candidates.

## Publication gate

The diagnostic was reproduced in two independent replays. The graph roster configuration retains a null production expiration value. Full relation builds, feature fitting, validation and test sample generation, hierarchical alignment and production loader checks remain pending this policy decision.

All 42 existing tests passed before implementation. The extended suite passed all 47 tests, including immutable inputs and topology, leading-zero service identity, causal run activation, simultaneous terminal evidence, future perturbation, repeated scheduled occurrences and expiration boundaries. The prospective station-horizon inventory still contains 1,540,923 available primary actual-hour targets. No production graph directory was created. Git ignores `data/graphs/`.

The proposed six-hour observation-age cap retains 99.59% of terminal-only supervised hourly queries and all 494,179 unique hourly target visits. Mean hourly active nodes fall by 22.04%. The four-hour cap retains 98.45% of supervised queries and lowers the hourly mean by another 19 nodes. The two-hour cap retains 92.18%. All three caps preserve the same unique observed target visits and event-driven supervised query count in this replay. They change the number of earlier forecasts of a target and the active roster used for interactions. The source does not identify how many of the runs lost from the roster were still physically active. That tradeoff needs approval.

If approved, a six-hour rule would use `cutoff − latest eligible arrival minute > 360` as expiration evidence. Runs may reactivate on a fresh eligible observation unless terminal evidence has closed them. This proposal does not treat expiry as evidence of completion or cancellation.

The replays took 14.623 s and 14.595 s. Elapsed diagnostic and integrity time was 31.961 s. Peak process RSS was 2,175.21 MiB. The largest terminal-only training event roster had 1,886 active runs. The bound of 18,672 static plus 24 directed dynamic edges per active run gives at most 63,936 directed edges at that roster size. At two 64-bit endpoints and 12 float32 attribute slots per edge, that corresponds to about 3.90 MiB for edge endpoints and attributes before masks and indexing overhead. This is a storage estimate. Production snapshot and loader measurements remain pending.
