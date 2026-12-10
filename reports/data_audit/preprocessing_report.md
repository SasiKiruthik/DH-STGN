# DH-STGN Task 2 production preprocessing validation

Canonical reconciliation matched **1,282,325 of 1,282,325** observations in release order. The comparison checked the source row ID, train and station identifiers, date key, all four clock strings, both original label strings and both exact numeric labels. Two independently built and reconciled stages produced identical logical outputs.

## Source and architecture integrity

RSTGCN September 2024 is the sole dataset. The local sources matched official commit `160da04cd3b5dd72588b6cc72b08e84e0b7210b4` by content, schema, size and SHA-256. The pinned archive SHA-256 is `f8a6fe9e70972acb8ad98bbe5b7eb594c5b6b3475e21efd6d3b9e19049bdaf91`. The official README and the earlier archive and nested-member verification remain in the workspace. The audit found no separate dataset license file. Redistribution and commercial-use permission remain unestablished. [Source manifest](../../configs/source_manifest.json) · [Verified release evidence](./FINAL_DATASET_AUDIT.md)

| Local raw file | Canonical role | Bytes | SHA-256 before | SHA-256 after |
| --- | --- | --- | --- | --- |
| `stations_zones_mapping.json` | observations | 84,928,205 | `732308d17b3006856536061fdbe762026ca9d84489fa6b882d68d6cd4936e492` | `732308d17b3006856536061fdbe762026ca9d84489fa6b882d68d6cd4936e492` |
| `README.md` | readme | 9,989 | `36b3ceb0b48f9d890a39cd5eafd197eb6d4db5535d413afbc594ee7918a5005b` | `36b3ceb0b48f9d890a39cd5eafd197eb6d4db5535d413afbc594ee7918a5005b` |
| `IRN_edges.csv` | schedule | 5,353,376 | `127b933ca1baa1c23f595f6bb71f310634199be88c67a139a88f27912f702cb2` | `127b933ca1baa1c23f595f6bb71f310634199be88c67a139a88f27912f702cb2` |
| `train_delays_Sep2024.json` | station_zones | 66,202 | `b0864d086db014359f6253aaa19b010b0c33767c56e0bc56730e27a7374aa382` | `b0864d086db014359f6253aaa19b010b0c33767c56e0bc56730e27a7374aa382` |
| `train_routes_delays_Sep2024.csv` | topology | 135,055 | `8d9f04bff1b935bfb9b30aa37af630471b74dd1739a01310e3f298b68ca80482` | `8d9f04bff1b935bfb9b30aa37af630471b74dd1739a01310e3f298b68ca80482` |

The architecture diagram SHA-256 was `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112` before and after both runs. The approved architecture, four prediction heads, research deliverables and both panels remain in force. [Architecture](../../ARCHITECTURE.md)

## Approved cleanup

The authorized execution verified and removed **17 files** (22,279,370 bytes). It checked the consolidated audit evidence and retained Python dependencies before deletion. The paths remained absent when work resumed. [Cleanup receipt](./TASK_2_CLEANUP_RECEIPT.json) · [Consolidated findings](./FINAL_DATASET_AUDIT.md)

| Deleted path | Bytes | Verified pre-deletion SHA-256 |
| --- | --- | --- |
| `reports/data_audit/backup_dataset_feasibility.json` | 47,879 | `38805e82ea51330b9b44cf583d843560bad1db83a848a7642bf64083caa77f19` |
| `reports/data_audit/backup_dataset_feasibility.md` | 12,677 | `5c35bf064ae594d7b8bf78caef61b75c5359095ef622547e3056908485e80bf9` |
| `reports/data_audit/departure_method_comparison.csv` | 2,239 | `2980328801926f3da5c31e1047444f0fb32e9faabadeca95cafe4e028633d38f` |
| `reports/data_audit/departure_recovery_pilot.parquet` | 125,125 | `8f4d0352988a7e330feddb9f5747d1cd74e892ad7658b29d2b4e77d2b31cc023` |
| `reports/data_audit/departure_sensitivity_analysis.csv` | 5,016 | `2a83f09c816e10888cce797fb95319faedda94c00143e68e3b2bb9a17b188e19` |
| `reports/data_audit/experimental_departure_reconstruction.parquet` | 20,692,612 | `881666b69f046b05ebc30daa2c9a3076a8d4d9d92a461995c21d7fbc302f6871` |
| `reports/data_audit/historical_departure_recovery.json` | 352,504 | `bf719145c827b1654e3b952da1dbd13e8b1abfe5539fd8dcc9869d88f20cd303` |
| `reports/data_audit/historical_departure_recovery.md` | 20,527 | `87619d43c90a35e951801ae22fe3f3cc62a5c262fec0185113c94a845d20e63f` |
| `reports/data_audit/manual_departure_validation_10.csv` | 11,689 | `1ee15e99130b1b84caee3e2c327819b45d59d271a2e4893431d9ee58727871b3` |
| `reports/data_audit/manual_departure_validation_10.md` | 3,244 | `05ec22ee24785c576f5fc04b8e58fe9eb2b20068d1b7e71893c1e8a55653aa49` |
| `reports/data_audit/physics_departure_reconstruction.json` | 851,070 | `ea997a2c84452b81993ce6881d46d310995e812a533c8a48cf875ebb3a16c3bd` |
| `reports/data_audit/physics_departure_reconstruction.md` | 25,946 | `6deac74336b0ed0880d1115f7bf0b2459ed37301bf5a7d953b1d22e96c37f580` |
| `scripts/departure_recovery_source.py` | 12,939 | `0e392b108bcfad6c055d1d5e854dacf4b242d79064d2bd09bc8030d47f8336d9` |
| `scripts/historical_departure_recovery.py` | 36,180 | `40d9605e345d823c1705f3ee852c9178917845e5b6789d8689b764428d7cdc2a` |
| `scripts/physics_constrained_departure_reconstruction.py` | 62,407 | `3b164935cd34202ebf15c5726fc916e05a8d7e24af531ea6858a2409bcc4f006` |
| `tests/test_departure_reconstruction.py` | 9,672 | `f98fb85f29a70174d76ef8fcf61181679f73cf86768b238b9124ead397e5309e` |
| `tests/test_departure_recovery_pilot.py` | 7,644 | `b01973be4acfc5fcd3fe4671fe7894c341410538f9fb0199ca7cefe8aeaed99a` |

## Production artifacts and reproducibility

The four typed tables and their manifest are in `data/interim/rstgcn_v1/`. Publication followed both complete read-backs and the deterministic comparison. Logical fingerprints cover the ordered Arrow schemas and every deserialized value. The runtime and compressed-file metadata are recorded separately.

| Artifact | Raw rows | Derived rows | Mismatches | Bytes | Logical SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `railway_topology.parquet` | 9,336 | 9,336 | 0 | 117,149 | `2406426ed10a5af8381b1867f1729cab4e480471febf91e66c15b87b94307681` |
| `station_metadata.parquet` | 4,735 | 4,735 | 0 | 44,777 | `203dfa6b12c9f5b261df565945ffa4c0d30c40cc3ffe1136d2276b799bd7fdfd` |
| `train_observations.parquet` | 1,282,325 | 1,282,325 | 0 | 59,863,369 | `cd632979e05b7d2a287199a71c0aaa10419261b9a3b4ff190b596b0231c2c66a` |
| `train_schedules.parquet` | 85,055 | 85,055 | 0 | 1,924,599 | `ac348c51a45bd0674981b8b5adecd990dd9ff387be45dfea4956eb209e4a3faf` |

`preprocessing_manifest.json` is 188,514 bytes. Both stages matched in schema, counts, original labels, route alignment, candidate times, masks and topology. Peak RSS is the preprocessing process high-water mark at completion of each run. The second measurement includes the first run.

| Materialization | Wall time | Peak process RSS |
| --- | --- | --- |
| 1 | 126.692 s | 658.47 MiB |
| 2 | 115.419 s | 698.05 MiB |

## Source coverage and labels

The release contains 3,892 train identifiers in 57,485 train/date groups across 2024-09-01 through 2024-09-30. There are 745 leading-zero identifiers across 128,922 observations. Literal `NAN` appears in 246 observations. The unmapped observation counts are `TMA` (30).

| Released label | Valid | Min (min) | Max (min) | Zero | Negative | At least 24 h | Null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arrival | 1,282,325 | 0 | 4336 | 458,792 | 0 | 185 | 0 |
| Departure | 1,282,325 | 0 | 4336 | 458,792 | 0 | 185 | 0 |

Both release labels are equal in all 1,282,325 rows. The independent departure provenance mask is false throughout. Minute-by-minute label histograms are in the JSON report. Clock subtraction and clock-label residuals are audit diagnostics.

## Route, timestamp and chronology

Unique clock matching and valid ordered alignment are distinct. 1,260,730 (98.3160%) observations pass the ordered alignment mask. Schedule file order, original serial, supported serial rank and repeated station occurrence remain separate.

| Static visit match | Rows (% of observations) |
| --- | --- |
| ambiguous_visit | 1,070 (0.0834%) |
| clock_mismatch | 19,663 (1.5334%) |
| matched | 1,261,530 (98.3783%) |
| station_absent_from_train | 62 (0.0048%) |

Dated schedule offsets use the earliest nondecreasing schedule clock sequence in recorded order. Candidate dated timestamps require valid ordered alignment and agreement with the static schedule offsets. The train/date key is an assumed origin day in local wall time. Actual candidates use the original signed delay only when the reported clock agrees modulo one day and the label is shorter than one day. The 59,262 zero-plus-one-minute clock discrepancies per label and the 185 labels at least 24 hours remain in the canonical table. All verified event and observation availability timestamps are null.

Of 1,224,840 consecutive source-row pairs within a train/date group, 1,108,885 support a production candidate cross-stop gap. These include 28,542 negative gaps (2.5739% of tested pairs). Negative gaps retain their sign. The chronology mask flags both rows affected by a tested inversion or a zero-minute gap on a positive-distance adjacent route segment. Unassessed chronology remains null. Candidate ranges and all rollover and discrepancy counts are recorded below or in the JSON report.

## Retrospective eligibility and forecasting availability

| Assessment | Eligible rows (% of observations) |
| --- | --- |
| Reported arrival label | 1,282,295 (99.9977%) |
| Reported departure label | 1,282,295 (99.9977%) |
| Candidate arrival timing | 1,142,957 (89.1316%) |
| Independent departure provenance | 0 (0.0000%) |
| Strict historical forecasting | 0 (0.0000%) |

Each row has one first timing exclusion or is eligible. Overlapping checks count each condition independently and may count the same row several times.

| Mutually exclusive first outcome | Rows (% of observations) |
| --- | --- |
| ambiguous_visit | 1,070 (0.0834%) |
| arrival_clock_label_disagrees | 58,431 (4.5566%) |
| candidate_chronology_conflict | 59,155 (4.6131%) |
| clock_mismatch | 19,663 (1.5334%) |
| eligible | 1,142,957 (89.1316%) |
| route_order_or_visit_reuse | 800 (0.0624%) |
| station_absent_from_train | 32 (0.0025%) |
| unmapped_station | 30 (0.0023%) |
| unsupported_schedule_time | 2 (0.0002%) |
| unverified_whole_arrival_delay_days | 185 (0.0144%) |

| Overlapping timing exclusion check | Rows (% of observations) |
| --- | --- |
| arrival_clock_label_disagrees | 59,262 (4.6214%) |
| candidate_chronology_conflict | 59,155 (4.6131%) |
| chronology_unassessed | 80,213 (6.2553%) |
| exact_duplicate | 0 (0.0000%) |
| invalid_record_width | 0 (0.0000%) |
| invalid_reported_arrival_label | 0 (0.0000%) |
| invalid_source_date_key | 0 (0.0000%) |
| invalid_station_identifier | 0 (0.0000%) |
| invalid_train_identifier | 0 (0.0000%) |
| nonunique_or_unmatched_visit | 20,795 (1.6217%) |
| route_alignment_invalid | 21,595 (1.6841%) |
| unmapped_station | 30 (0.0023%) |
| unsupported_actual_arrival_time | 80,213 (6.2553%) |
| unsupported_schedule_time | 21,597 (1.6842%) |
| unverified_whole_arrival_delay_days | 185 (0.0144%) |

## Station and released topology validation

All 4,735 station mappings and 17 zones reconcile to the verified map. All 9,336 released edge records reconcile in original order, including endpoints, distances and `ntrains`. Every pair and passage count matches independently counted adjacent schedule visits in source order. Connectivity includes four zero-distance records and one negative-distance record. The undirected component sizes are 4,727, 6, 2. TMA remains an unmapped observation station. No connections were added.

| Zone | Mapped stations |
| --- | --- |
| CR | 272 |
| ECOR | 264 |
| ECR | 354 |
| ER | 236 |
| KRCL | 72 |
| NCR | 240 |
| NE | 218 |
| NFR | 286 |
| NR | 449 |
| NWR | 334 |
| SCR | 499 |
| SECR | 113 |
| SER | 205 |
| SR | 316 |
| SWR | 237 |
| WCR | 216 |
| WR | 424 |

## Acceptance tests and retained artifacts

`python -B -m pytest -q -p no:cacheprovider` exited with code 0.

```text
............................                                             [100%]
28 passed in 1.43s
```

Retained materials include all five raw files, official README and archive evidence, the architecture diagram, project documentation, the experimental and preprocessing protocols, both essential audit scripts, their tests and the existing virtual environment. The project also includes the pinned source manifest, run configuration, preprocessing modules, CLI and focused acceptance tests. [Progress and commands](../../PROGRESS.md)

## Remaining research decisions

Absolute event dates, timetable issue times and observation availability remain unverified. The tables have an empty forecasting input contract and strict historical eligibility is zero. Candidate chronology is conditional on the stated schedule and clock assumptions. Station aggregation, forecast horizons, severe thresholds, temporal splits, topology availability and model configuration remain pending review. [Retained experimental protocol](./experimental_protocol.md)

## Complete field and quality definitions

Every field has a single role and carries `forecast_input=false`. Counts and percentages in each mask table are relative to that table's row count. Raw malformed field arrays, missing flags and per-column null counts are available in the production manifest and JSON report.

### `railway_topology`

| Column | Arrow type | Nullable | Role | Definition |
| --- | --- | --- | --- | --- |
| `source_row_number` | `int64` | No | identifier | One-based logical source topology row after header. |
| `from_station_code` | `string` | Yes | identifier | Released first endpoint. Field order conveys no verified direction. |
| `to_station_code` | `string` | Yes | identifier | Released second endpoint. Field order conveys no verified direction. |
| `distance_raw` | `string` | Yes | static metadata | Original edge distance token. |
| `distance_km` | `int32` | Yes | static metadata | Released edge distance in kilometres, including nonpositive values. |
| `ntrains_raw` | `string` | Yes | static metadata | Original ntrains token. |
| `ntrains` | `int32` | Yes | static metadata | Released schedule passage count, including repeated passages. |
| `record_width_valid` | `bool` | No | quality or eligibility mask | Topology record has the expected four fields. |
| `valid_station_identifiers` | `bool` | No | quality or eligibility mask | Both endpoint identifiers pass the station syntax check. |
| `mapped_endpoints` | `bool` | No | quality or eligibility mask | Both endpoints occur in the released station map. |
| `valid_topology_distance` | `bool` | No | quality or eligibility mask | The parsed distance is positive. |
| `valid_reported_passage_count` | `bool` | No | quality or eligibility mask | The parsed ntrains value is nonnegative. |
| `undirected_duplicate_edge` | `bool` | No | quality or eligibility mask | This unordered endpoint pair occurs more than once in the release. |
| `self_edge` | `bool` | No | quality or eligibility mask | Both released endpoints designate the same station. |
| `released_connectivity_eligible` | `bool` | No | quality or eligibility mask | The edge has two mapped, valid, distinct endpoints independently of distance. |
| `schedule_file_order_passages` | `int32` | Yes | audit only diagnostic | Independent count of adjacent unordered stop pairs in schedule file order. |
| `ntrains_matches_schedule_passages` | `bool` | No | quality or eligibility mask | The true release count equals the independently counted schedule passages. |
| `released_component_id` | `string` | Yes | audit only diagnostic | Component ID using released connectivity regardless of distance. |
| `raw_csv_fields_if_bad_width` | `list<element: string>` | Yes | audit only diagnostic | Exact fields when record width is invalid. |

| Mask | True | False | Null |
| --- | --- | --- | --- |
| `mapped_endpoints` | 9,336 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `ntrains_matches_schedule_passages` | 9,336 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `record_width_valid` | 9,336 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `released_connectivity_eligible` | 9,336 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `self_edge` | 0 (0.0000%) | 9,336 (100.0000%) | 0 (0.0000%) |
| `undirected_duplicate_edge` | 0 (0.0000%) | 9,336 (100.0000%) | 0 (0.0000%) |
| `valid_reported_passage_count` | 9,336 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_station_identifiers` | 9,336 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_topology_distance` | 9,331 (99.9464%) | 5 (0.0536%) | 0 (0.0000%) |

### `station_metadata`

| Column | Arrow type | Nullable | Role | Definition |
| --- | --- | --- | --- | --- |
| `source_entry_number` | `int32` | No | identifier | One-based insertion order in the verified source station map. |
| `station_code` | `string` | No | identifier | Original mapped station code. |
| `station_zone` | `string` | No | static metadata | Original station-to-zone mapping. |
| `valid_station_identifier` | `bool` | No | quality or eligibility mask | Identifier contains uppercase ASCII letters or digits. |
| `valid_zone_token` | `bool` | No | quality or eligibility mask | Zone code contains uppercase ASCII letters. |
| `released_component_id` | `string` | No | audit only diagnostic | Lexically first mapped station of the released undirected component. |
| `released_component_size` | `int32` | No | audit only diagnostic | Number of mapped stations in the component. |

| Mask | True | False | Null |
| --- | --- | --- | --- |
| `valid_station_identifier` | 4,735 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_zone_token` | 4,735 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |

### `train_observations`

| Column | Arrow type | Nullable | Role | Definition |
| --- | --- | --- | --- | --- |
| `source_row_id` | `string` | No | identifier | Release ID, observations SHA-256 and one-based logical data row. |
| `source_row_number` | `int64` | No | identifier | One-based CSV record ordinal after the observation header. |
| `train_number` | `string` | Yes | identifier | Original train identifier including any leading zeros. |
| `date_key_raw` | `string` | Yes | identifier | Original date key for grouping the release records. |
| `station_code` | `string` | Yes | identifier | Original station identifier including literal NAN. |
| `date_key` | `date32[day]` | Yes | identifier | Parsed source key. It does not verify any event date. |
| `run_source_position` | `int32` | No | identifier | One-based observation file position within the train/date group. |
| `observed_station_occurrence` | `int32` | Yes | audit only diagnostic | Occurrence of the station code in observed group file order. |
| `station_zone` | `string` | Yes | static metadata | Zone in the released mapping, null if absent. |
| `raw_csv_fields_if_bad_width` | `list<element: string>` | Yes | audit only diagnostic | Exact parsed CSV field array for a recoverable record width violation. |
| `route_alignment_status` | `string` | No | audit only diagnostic | Train, station and scheduled clock alignment outcome. |
| `schedule_station_candidate_count` | `int32` | No | audit only diagnostic | Number of static visits for this train and station. |
| `schedule_clock_candidate_rows` | `list<element: int64>` | No | audit only diagnostic | Static schedule source row IDs matching both scheduled clocks. |
| `matched_schedule_source_row` | `int64` | Yes | audit only diagnostic | Unique static schedule source row if the clocks match. |
| `matched_schedule_route_file_order` | `int32` | Yes | audit only diagnostic | Matched position in the released train schedule file order. |
| `matched_schedule_route_serial` | `int32` | Yes | audit only diagnostic | Matched released serial value, even when the route order conflicts. |
| `matched_schedule_route_serial_order` | `int32` | Yes | audit only diagnostic | Matched rank by serial where all serials are unique and positive. |
| `matched_schedule_station_occurrence` | `int32` | Yes | audit only diagnostic | Matched station occurrence in reliably ordered schedule. |
| `dated_scheduled_arrival_offset_minutes` | `int32` | Yes | candidate temporal information | Minimum nondecreasing schedule offset from raw group clocks. |
| `dated_scheduled_departure_offset_minutes` | `int32` | Yes | candidate temporal information | Dated candidate departure offset from raw group clocks. |
| `static_scheduled_arrival_offset_minutes` | `int32` | Yes | candidate temporal information | Candidate offset from the matched static route. |
| `static_scheduled_departure_offset_minutes` | `int32` | Yes | candidate temporal information | Candidate offset from the matched static route. |
| `schedule_bases_agree` | `bool` | Yes | quality or eligibility mask | Static and dated offsets agree for both clocks. Null when not both testable. |
| `scheduled_arrival_clock_raw` | `string` | Yes | schedule information | Exact source scheduled arrival clock text. |
| `scheduled_arrival_clock_minute` | `int16` | Yes | schedule information | Parsed minute of day in the interval 0 through 1439. |
| `scheduled_arrival_clock_missing` | `bool` | No | quality or eligibility mask | Clock token absent or blank. |
| `scheduled_arrival_clock_malformed` | `bool` | No | quality or eligibility mask | Present clock token does not match the pinned clock grammar. |
| `candidate_scheduled_arrival` | `timestamp[ms]` | Yes | candidate temporal information | Assumed local wall time. Calendar day, timezone and publication time remain unverified. |
| `reported_actual_arrival_clock_raw` | `string` | Yes | retrospective observation | Exact source reported actual arrival clock text. |
| `reported_actual_arrival_clock_minute` | `int16` | Yes | retrospective observation | Parsed minute of day in the interval 0 through 1439. |
| `reported_actual_arrival_clock_missing` | `bool` | No | quality or eligibility mask | Clock token absent or blank. |
| `reported_actual_arrival_clock_malformed` | `bool` | No | quality or eligibility mask | Present clock token does not match the pinned clock grammar. |
| `candidate_reported_actual_arrival` | `timestamp[ms]` | Yes | candidate temporal information | Assumed local wall time. Calendar day, timezone and publication time remain unverified. |
| `scheduled_departure_clock_raw` | `string` | Yes | schedule information | Exact source scheduled departure clock text. |
| `scheduled_departure_clock_minute` | `int16` | Yes | schedule information | Parsed minute of day in the interval 0 through 1439. |
| `scheduled_departure_clock_missing` | `bool` | No | quality or eligibility mask | Clock token absent or blank. |
| `scheduled_departure_clock_malformed` | `bool` | No | quality or eligibility mask | Present clock token does not match the pinned clock grammar. |
| `candidate_scheduled_departure` | `timestamp[ms]` | Yes | candidate temporal information | Assumed local wall time. Calendar day, timezone and publication time remain unverified. |
| `reported_actual_departure_clock_raw` | `string` | Yes | retrospective observation | Exact source reported actual departure clock text. |
| `reported_actual_departure_clock_minute` | `int16` | Yes | retrospective observation | Parsed minute of day in the interval 0 through 1439. |
| `reported_actual_departure_clock_missing` | `bool` | No | quality or eligibility mask | Clock token absent or blank. |
| `reported_actual_departure_clock_malformed` | `bool` | No | quality or eligibility mask | Present clock token does not match the pinned clock grammar. |
| `candidate_reported_actual_departure` | `timestamp[ms]` | Yes | candidate temporal information | Assumed local wall time. Calendar day, timezone and publication time remain unverified. |
| `arrival_delay_raw` | `string` | Yes | supervision target | Exact released arrival delay text. |
| `arrival_delay_minutes` | `int32` | Yes | supervision target | The original reported arrival label parsed as exact signed integral minutes. |
| `valid_reported_arrival_label` | `bool` | No | quality or eligibility mask | The released label parses as signed integral minutes. |
| `arrival_label_missing` | `bool` | No | quality or eligibility mask | Delay token absent or blank. |
| `arrival_label_malformed` | `bool` | No | quality or eligibility mask | Present delay token fails exact signed integral-minute parsing. |
| `arrival_clock_difference_minutes` | `int16` | Yes | audit only diagnostic | Actual clock minus scheduled clock without a day adjustment. |
| `arrival_clock_difference_modulo_day_minutes` | `int16` | Yes | audit only diagnostic | Clock difference reduced modulo 1,440 only. |
| `arrival_clock_label_residual_modulo_day_minutes` | `int16` | Yes | audit only diagnostic | Clock difference minus original label modulo 1,440. |
| `arrival_clock_label_disagrees` | `bool` | No | quality or eligibility mask | Tested modulo-day residual is nonzero. |
| `arrival_zero_label_clock_plus_one` | `bool` | No | quality or eligibility mask | Reported zero and tested one-minute residual. |
| `arrival_whole_delay_days_unverified` | `bool` | No | quality or eligibility mask | Absolute numeric label is at least one day and elapsed days are unverified. |
| `valid_candidate_arrival_timestamp` | `bool` | No | quality or eligibility mask | An actual clock has an exact clock-label match and supported candidate placement. |
| `verified_actual_arrival_timestamp` | `timestamp[ms, tz=UTC]` | Yes | retrospective observation | Verified independent event time. Unavailable for this release. |
| `arrival_observation_available_at` | `timestamp[ms, tz=UTC]` | Yes | retrospective observation | Verified publication or ingestion time. Unavailable for this release. |
| `departure_delay_raw` | `string` | Yes | supervision target | Exact released departure delay text. |
| `departure_delay_minutes` | `int32` | Yes | supervision target | The original reported departure label parsed as exact signed integral minutes. |
| `valid_reported_departure_label` | `bool` | No | quality or eligibility mask | The released label parses as signed integral minutes. |
| `departure_label_missing` | `bool` | No | quality or eligibility mask | Delay token absent or blank. |
| `departure_label_malformed` | `bool` | No | quality or eligibility mask | Present delay token fails exact signed integral-minute parsing. |
| `departure_clock_difference_minutes` | `int16` | Yes | audit only diagnostic | Actual clock minus scheduled clock without a day adjustment. |
| `departure_clock_difference_modulo_day_minutes` | `int16` | Yes | audit only diagnostic | Clock difference reduced modulo 1,440 only. |
| `departure_clock_label_residual_modulo_day_minutes` | `int16` | Yes | audit only diagnostic | Clock difference minus original label modulo 1,440. |
| `departure_clock_label_disagrees` | `bool` | No | quality or eligibility mask | Tested modulo-day residual is nonzero. |
| `departure_zero_label_clock_plus_one` | `bool` | No | quality or eligibility mask | Reported zero and tested one-minute residual. |
| `departure_whole_delay_days_unverified` | `bool` | No | quality or eligibility mask | Absolute numeric label is at least one day and elapsed days are unverified. |
| `valid_candidate_departure_timestamp` | `bool` | No | quality or eligibility mask | An actual clock has an exact clock-label match and supported candidate placement. |
| `verified_actual_departure_timestamp` | `timestamp[ms, tz=UTC]` | Yes | retrospective observation | Verified independent event time. Unavailable for this release. |
| `departure_observation_available_at` | `timestamp[ms, tz=UTC]` | Yes | retrospective observation | Verified publication or ingestion time. Unavailable for this release. |
| `valid_train_identifier` | `bool` | No | quality or eligibility mask | Identifier contains exactly five ASCII digits. |
| `valid_station_identifier` | `bool` | No | quality or eligibility mask | Identifier contains uppercase ASCII letters or digits. |
| `train_identifier_missing` | `bool` | No | quality or eligibility mask | Train identifier absent or blank. |
| `station_identifier_missing` | `bool` | No | quality or eligibility mask | Station identifier absent or blank. |
| `date_key_missing` | `bool` | No | quality or eligibility mask | Source date key absent or blank. |
| `date_key_malformed` | `bool` | No | quality or eligibility mask | Present source date key fails exact ISO date parsing. |
| `station_mapped` | `bool` | No | quality or eligibility mask | Observation station exists in the released zone mapping. |
| `record_width_valid` | `bool` | No | quality or eligibility mask | CSV record has the expected number of fields. |
| `exact_duplicate_record` | `bool` | No | quality or eligibility mask | All rows in each exact duplicate set, including the first. |
| `duplicate_excess_record` | `bool` | No | quality or eligibility mask | An exact duplicate beyond the first row in file order. |
| `repeated_station_in_observed_group` | `bool` | No | quality or eligibility mask | Station code occurs more than once in the observed train/date group. |
| `repeated_station_in_static_route` | `bool` | No | quality or eligibility mask | Station code has more than one candidate visit in the static schedule. |
| `repeated_station_visit_distinct` | `bool` | No | quality or eligibility mask | Repeated observed station visits assigned different reliable schedule rows. |
| `schedule_visit_reused` | `bool` | No | quality or eligibility mask | Unique clock matching assigned one static visit to multiple observed rows. |
| `matched_route_order_conflict` | `bool` | No | quality or eligibility mask | The uniquely matched static route has inconsistent serial/file order. |
| `incoming_route_order_conflict` | `bool` | No | quality or eligibility mask | Comparable consecutive schedule serials are nonincreasing. |
| `valid_route_alignment` | `bool` | No | quality or eligibility mask | Unique and unreused visit on a reliable route with no neighboring order conflict. |
| `matched_static_schedule_constant_clock` | `bool` | No | quality or eligibility mask | Matched route uses one common clock across a multistop timetable. |
| `date_key_semantics_unverified` | `bool` | No | quality or eligibility mask | The source has no independently verified event-date interpretation. |
| `candidate_timezone_unverified` | `bool` | No | quality or eligibility mask | The source does not verify the assumed local-time basis. |
| `candidate_event_day_ambiguous` | `bool` | No | quality or eligibility mask | The origin date interpretation and actual absolute event day are unverified. |
| `candidate_midnight_rollover` | `bool` | No | quality or eligibility mask | Dated scheduled clocks enter a later day at this observation. |
| `candidate_multiday_run` | `bool` | No | quality or eligibility mask | Dated scheduled departure reaches day two or later in this run. |
| `valid_candidate_schedule_timestamps` | `bool` | No | quality or eligibility mask | Date key is parseable and the two valid aligned schedule bases agree. |
| `valid_candidate_timestamps` | `bool` | No | quality or eligibility mask | Both candidate actual timestamps and their schedule times are present. |
| `previous_source_row_for_candidate_gap` | `int64` | Yes | audit only diagnostic | Preceding original observation row used for the candidate gap. |
| `candidate_cross_stop_gap_minutes` | `int32` | Yes | audit only diagnostic | Current candidate arrival minus preceding candidate departure. |
| `candidate_cross_stop_inversion` | `bool` | No | quality or eligibility mask | An assessed incoming candidate gap is negative. |
| `positive_to_zero_candidate_inversion` | `bool` | No | quality or eligibility mask | Inversion after a positive reported departure and before a zero arrival label. |
| `candidate_zero_time_positive_distance` | `bool` | No | quality or eligibility mask | An assessed zero gap on a positive-distance adjacent static route segment. |
| `candidate_within_stop_inversion` | `bool` | No | quality or eligibility mask | Candidate departure precedes candidate arrival at this row. |
| `candidate_chronology_consistent` | `bool` | Yes | quality or eligibility mask | No inversion or zero-minute positive-distance conflict in assessed neighboring pairs or own visit. Null when unassessed. |
| `independent_departure_provenance` | `bool` | No | quality or eligibility mask | Independent attribution for the departure event. False for this release. |
| `observation_availability_verified` | `bool` | No | quality or eligibility mask | Evidence of time of observation availability. False for this release. |
| `retrospective_reported_arrival_eligible` | `bool` | No | quality or eligibility mask | Well-identified mapped row with a reported arrival label and no exact duplicate. |
| `retrospective_reported_departure_eligible` | `bool` | No | quality or eligibility mask | Well-identified mapped row with a reported departure label and no exact duplicate. |
| `retrospective_arrival_timing_eligible` | `bool` | No | quality or eligibility mask | Reported-arrival mask plus aligned candidate arrival and assessed consistent chronology. |
| `strict_historical_forecasting_eligible` | `bool` | No | quality or eligibility mask | Verified forecast-time availability. False for this release. |
| `retrospective_timing_first_exclusion` | `string` | No | audit only diagnostic | Mutually exclusive first reason or eligible for retrospective arrival timing. |

| Mask | True | False | Null |
| --- | --- | --- | --- |
| `arrival_clock_label_disagrees` | 59,262 (4.6214%) | 1,223,063 (95.3786%) | 0 (0.0000%) |
| `arrival_label_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `arrival_label_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `arrival_whole_delay_days_unverified` | 185 (0.0144%) | 1,282,140 (99.9856%) | 0 (0.0000%) |
| `arrival_zero_label_clock_plus_one` | 59,262 (4.6214%) | 1,223,063 (95.3786%) | 0 (0.0000%) |
| `candidate_chronology_consistent` | 1,142,957 (89.1316%) | 59,155 (4.6131%) | 80,213 (6.2553%) |
| `candidate_cross_stop_inversion` | 28,542 (2.2258%) | 1,253,783 (97.7742%) | 0 (0.0000%) |
| `candidate_event_day_ambiguous` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `candidate_midnight_rollover` | 39,444 (3.0760%) | 1,242,881 (96.9240%) | 0 (0.0000%) |
| `candidate_multiday_run` | 227,334 (17.7283%) | 1,054,991 (82.2717%) | 0 (0.0000%) |
| `candidate_timezone_unverified` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `candidate_within_stop_inversion` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `candidate_zero_time_positive_distance` | 1,064 (0.0830%) | 1,281,261 (99.9170%) | 0 (0.0000%) |
| `date_key_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `date_key_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `date_key_semantics_unverified` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `departure_clock_label_disagrees` | 59,262 (4.6214%) | 1,223,063 (95.3786%) | 0 (0.0000%) |
| `departure_label_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `departure_label_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `departure_whole_delay_days_unverified` | 185 (0.0144%) | 1,282,140 (99.9856%) | 0 (0.0000%) |
| `departure_zero_label_clock_plus_one` | 59,262 (4.6214%) | 1,223,063 (95.3786%) | 0 (0.0000%) |
| `duplicate_excess_record` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `exact_duplicate_record` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `incoming_route_order_conflict` | 20 (0.0016%) | 1,282,305 (99.9984%) | 0 (0.0000%) |
| `independent_departure_provenance` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `matched_route_order_conflict` | 800 (0.0624%) | 1,281,525 (99.9376%) | 0 (0.0000%) |
| `matched_static_schedule_constant_clock` | 2 (0.0002%) | 1,282,323 (99.9998%) | 0 (0.0000%) |
| `observation_availability_verified` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `positive_to_zero_candidate_inversion` | 28,022 (2.1852%) | 1,254,303 (97.8148%) | 0 (0.0000%) |
| `record_width_valid` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `repeated_station_in_observed_group` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `repeated_station_in_static_route` | 1,070 (0.0834%) | 1,281,255 (99.9166%) | 0 (0.0000%) |
| `repeated_station_visit_distinct` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `reported_actual_arrival_clock_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `reported_actual_arrival_clock_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `reported_actual_departure_clock_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `reported_actual_departure_clock_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `retrospective_arrival_timing_eligible` | 1,142,957 (89.1316%) | 139,368 (10.8684%) | 0 (0.0000%) |
| `retrospective_reported_arrival_eligible` | 1,282,295 (99.9977%) | 30 (0.0023%) | 0 (0.0000%) |
| `retrospective_reported_departure_eligible` | 1,282,295 (99.9977%) | 30 (0.0023%) | 0 (0.0000%) |
| `schedule_bases_agree` | 1,260,728 (98.3158%) | 0 (0.0000%) | 21,597 (1.6842%) |
| `schedule_visit_reused` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `scheduled_arrival_clock_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `scheduled_arrival_clock_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `scheduled_departure_clock_malformed` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `scheduled_departure_clock_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `station_identifier_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `station_mapped` | 1,282,295 (99.9977%) | 30 (0.0023%) | 0 (0.0000%) |
| `strict_historical_forecasting_eligible` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `train_identifier_missing` | 0 (0.0000%) | 1,282,325 (100.0000%) | 0 (0.0000%) |
| `valid_candidate_arrival_timestamp` | 1,202,112 (93.7447%) | 80,213 (6.2553%) | 0 (0.0000%) |
| `valid_candidate_departure_timestamp` | 1,202,112 (93.7447%) | 80,213 (6.2553%) | 0 (0.0000%) |
| `valid_candidate_schedule_timestamps` | 1,260,728 (98.3158%) | 21,597 (1.6842%) | 0 (0.0000%) |
| `valid_candidate_timestamps` | 1,202,112 (93.7447%) | 80,213 (6.2553%) | 0 (0.0000%) |
| `valid_reported_arrival_label` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_reported_departure_label` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_route_alignment` | 1,260,730 (98.3160%) | 21,595 (1.6841%) | 0 (0.0000%) |
| `valid_station_identifier` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_train_identifier` | 1,282,325 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |

### `train_schedules`

| Column | Arrow type | Nullable | Role | Definition |
| --- | --- | --- | --- | --- |
| `source_row_number` | `int64` | No | identifier | One-based logical static schedule row after header. |
| `train_number` | `string` | Yes | identifier | Original train identifier. |
| `train_name` | `string` | Yes | static metadata | Original train name. |
| `station_code` | `string` | Yes | identifier | Original station code. |
| `station_name` | `string` | Yes | static metadata | Original station name. |
| `route_serial_raw` | `string` | Yes | schedule information | Original route serial token. |
| `route_serial` | `int32` | Yes | schedule information | Integer interpretation of original serial. |
| `route_file_order` | `int32` | No | schedule information | One-based order within the train in the source schedule. |
| `route_serial_order` | `int32` | Yes | schedule information | Rank by positive unique original serial when the route supports it. |
| `station_occurrence_in_file_order` | `int32` | Yes | schedule information | Station occurrence on the train in schedule file order. |
| `station_occurrence_by_route_serial` | `int32` | Yes | schedule information | Station occurrence on the train by unique route serial rank. |
| `distance_from_origin_raw` | `string` | Yes | schedule information | Original cumulative distance token. |
| `distance_from_origin_km` | `int32` | Yes | schedule information | Parsed cumulative distance in released kilometres. |
| `scheduled_arrival_clock_raw` | `string` | Yes | schedule information | Original static scheduled arrival clock text. |
| `scheduled_departure_clock_raw` | `string` | Yes | schedule information | Original static scheduled departure clock text. |
| `scheduled_arrival_clock_minute` | `int16` | Yes | schedule information | Static arrival clock minute of day. |
| `scheduled_departure_clock_minute` | `int16` | Yes | schedule information | Static departure clock minute of day. |
| `candidate_arrival_offset_minutes` | `int32` | Yes | candidate temporal information | Minimum nondecreasing arrival offset on a reliable static route. |
| `candidate_departure_offset_minutes` | `int32` | Yes | candidate temporal information | Minimum nondecreasing departure offset on a reliable static route. |
| `record_width_valid` | `bool` | No | quality or eligibility mask | Schedule record has the expected eight fields. |
| `valid_train_identifier` | `bool` | No | quality or eligibility mask | Identifier contains exactly five ASCII digits. |
| `valid_station_identifier` | `bool` | No | quality or eligibility mask | Identifier contains uppercase ASCII letters or digits. |
| `station_mapped` | `bool` | No | quality or eligibility mask | Schedule station occurs in the released zone mapping. |
| `duplicate_route_serial` | `bool` | No | quality or eligibility mask | Positive route serial occurs more than once on the train. |
| `route_order_conflict` | `bool` | No | quality or eligibility mask | Route file order is not the contiguous released serial sequence from one. |
| `constant_clock_multistop_route` | `bool` | No | quality or eligibility mask | A multistop route has one constant scheduled clock. |
| `repeated_station_in_route` | `bool` | No | quality or eligibility mask | Station appears more than once on the scheduled train. |
| `raw_csv_fields_if_bad_width` | `list<element: string>` | Yes | audit only diagnostic | Exact fields when record width is invalid. |

| Mask | True | False | Null |
| --- | --- | --- | --- |
| `constant_clock_multistop_route` | 6,163 (7.2459%) | 78,892 (92.7541%) | 0 (0.0000%) |
| `duplicate_route_serial` | 2 (0.0024%) | 85,053 (99.9976%) | 0 (0.0000%) |
| `record_width_valid` | 85,055 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `repeated_station_in_route` | 84 (0.0988%) | 84,971 (99.9012%) | 0 (0.0000%) |
| `route_order_conflict` | 40 (0.0470%) | 85,015 (99.9530%) | 0 (0.0000%) |
| `station_mapped` | 85,055 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_station_identifier` | 85,055 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| `valid_train_identifier` | 85,055 (100.0000%) | 0 (0.0000%) | 0 (0.0000%) |
