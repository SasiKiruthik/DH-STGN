# DH-STGN RSTGCN dataset audit

10 December 2026 · Data & Preparation Layer · Preprocessing approval pending

The local release contains **1,282,325 train–date–station observations**, **57,485 train/date groups**, **3,892 train numbers**, and **4,735 stations across 17 zone codes** in the schedule, topology, and zone mapping. The observations include one additional station code. The reported arrival delays support an arrival prediction study, with unresolved time alignment and source provenance. **Independent departure-delay supervision is unsupported**. Every recorded departure delay equals its paired arrival delay, and every arrival/departure clock pair preserves the scheduled dwell modulo one day.

## Scope and reproducibility

I read the project instructions, context, architecture transcription, development plan, progress log, raw README, and the authoritative architecture diagram. The audit uses the five files under `data/raw/`. It scanned every CSV record with Python's strict UTF-8 CSV reader, hashed each file with streaming SHA-256, and parsed the 66 KB JSON with duplicate-key detection. The largest CSV was processed one contiguous train/date group at a time, retaining route indices, key sets, and aggregate counts. Representative rows are bounded samples. Audit counts and comparisons are full-file results. [Audit script](../../scripts/audit_dataset.py) · [Machine-readable results and hashes](./summary.json)

The existing 64-bit `.venv` uses Python **3.12.2** and pip **26.3**. All 11 packages listed in `requirements.txt` were installed, and `python -m pip check` returned `No broken requirements found.` The audit uses the Python standard library. The final scan took about 52 seconds on this environment. Git status could not be determined because `git status --short --branch` reported `fatal: not a git repository (or any of the parent directories): .git`.

## Files and schemas

Four files disagree with their names and the README's filename assignments. The contents account for the route table, observations, topology, and zone mapping. The nested train → date → station delay JSON described by the README is absent from the supplied files. Its six-element arrays, string-formatted delay values, and empty train/date dictionaries therefore cannot be checked locally. [Raw dataset README](../../data/raw/README.md)

| Local file | Bytes | Verified content | Records |
|---|---:|---|---:|
| `README.md` | 9,989 | UTF-8 Markdown documentation | — |
| `IRN_edges.csv` | 5,353,376 | UTF-8 CSV of scheduled stops | 85,055 |
| `stations_zones_mapping.json` | 84,928,205 | UTF-8 CSV of date-keyed delay observations | 1,282,325 |
| `train_delays_Sep2024.json` | 66,202 | UTF-8 JSON object of station-to-zone strings | 4,735 |
| `train_routes_delays_Sep2024.csv` | 135,055 | UTF-8 CSV of topology edges | 9,336 |

| Content | Fields and observed types | Representative record |
|---|---|---|
| Schedule | `stnSerialNumber`, `distance` are integers. `trainNumber`, `trainName`, `station_code`, `station_name` are strings. `arrivalTime`, `departureTime` are 12-hour clocks. | `2,12303,Poorva Express,BWN,Bardhaman,95,09:05 AM,09:08 AM` |
| Observations | `train`, `station` are string identifiers. `date` is an ISO calendar date. `sch_arr`, `act_arr`, `sch_dep`, `act_dep` are 12-hour clocks. `arr_delay`, `dep_delay` are decimal-formatted numbers with integral minute values. | `12303,2024-09-02,BWN,09:05 AM,09:20 AM,15.0,09:08 AM,09:23 AM,15.0` |
| Station zones | `station_code → zone_code`, both strings. | `"AADR": "NR"` |
| Topology | `from`, `to` are station-code strings. `distance`, `ntrains` are integers. | `AADR,UHL,28,10` |

The project context's paper figures of 3,892 trains, 4,735 stations, and 17 zones agree with the local schedule and mapped network. Both train tables contain the same 3,892 numbers. **745 train numbers begin with zero**, including `00961`. The zone codes and counts are `CR` 272, `ECOR` 264, `ECR` 354, `ER` 236, `KRCL` 72, `NCR` 240, `NE` 218, `NFR` 286, `NR` 449, `NWR` 334, `SCR` 499, `SECR` 113, `SER` 205, `SR` 316, `SWR` 237, `WCR` 216, and `WR` 424. [Project context](../../PROJECT_CONTEXT.md)

## Coverage and data quality

- **Observed groups.** The `date` key covers every day from `2024-09-01` through `2024-09-30`. Daily totals span 40,571–44,604 observations and 1,803–2,006 train/date groups. Each train number appears on 1–30 dates. Each group contains 2–119 rows. `(train, date)` is a candidate run identifier for this release. The file does not establish the identity of runs missing from the observations, or whether more than one service can share that key.
- **Missingness.** All CSV rows had their expected width. The seven blank fields are all schedule `station_name` values. All observed identifiers, clocks, dates, and delays are populated and parseable. One syntactically valid station code, `TMA`, is absent from the schedule, topology, and zone mapping. It affects 30 rows, all for train `13212`. Missing visits and unmatched identifiers require separate treatment from missing values in a supplied row. The release has no independent service calendar or cancellation flag.
- **Station and train identifiers.** Train codes are five digits and station codes are uppercase alphanumeric in all scanned rows. Thirty station codes have more than one schedule display name. Preserve the raw station code for joins and the leading zeros in train numbers. The literal `NAN` maps to `KRCL` and appears in 16 schedule rows, 246 observation rows, and three topology edges. Generic missing-token detection can silently erase this station code. [Token counts and spellings](./summary.json)
- **Duplicates and route order.** The scans found zero exact duplicate CSV rows, zero duplicate JSON station keys, zero repeated `(train, date, station)` observation keys, and zero duplicate unordered topology pairs. The schedule has **42 repeated `(trainNumber, station_code)` keys**. Train `17030` visits `HG` at positions 18 and 20. Train `16546` repeats stations with the same scheduled clocks, which makes 1,070 observation rows ambiguous even with the clock pair. Train `16545` has a duplicate serial `29` for `CHKE` and `GNR` and appears out of order in the source. Twenty observation groups have non-increasing route serials among their uniquely matched rows. These patterns call for visit-level validation before choosing an event key.
- **Distance and schedule anomalies.** The route distance field spans 0–4,162 and contains two negative and six zero consecutive differences. One reset occurs on `16546`, where `YPR` at 624 precedes `SNNR` at 0. Topology distances span −624 to 3,433, with one negative and four zero values. The README does not specify a distance unit. **343 routes** use the same clock value for all scheduled arrivals and departures. For `22968`, all 21 static stops show `04:05 AM`, while a dated observation shows `PRYJ` at `06:50 PM`. A valid clock string alone gives limited evidence of a usable timetable.
- **Delay values.** Both delay columns span **0–4,336 minutes**, with mean 32.90, median 8, and 90th/95th/99th percentiles of 78/149/413 minutes. There are **458,792 reported zeros** (35.78%), no negative values, no fractional values, and **185 rows at or above 24 hours**. The largest value, for `13484` at `BNDP` on `2024-09-22`, is compatible with the clock difference modulo 24 hours. The clocks cannot confirm the three extra days implied by that value. Keep extreme reported values available for validation.
- **Clock agreement.** For each delay column, 1,223,063 rows agree with `actual clock − scheduled clock` modulo 1,440 minutes. The remaining **59,262 rows** (4.62%) all report `0.0` while the actual clock is one minute later modulo midnight. The other 399,530 reported zeros have matching clocks. The pattern is consistent with a one-minute tolerance or a source convention whose rationale is unavailable. Signed early-running delays cannot be verified.

## Joins and timestamp reconstruction

The schedule, zone mapping, and topology endpoint sets are identical at **4,735 station codes**. The observation table contains all those codes plus `TMA`. Using `(train, station)`, 62 observations lack a scheduled visit candidate (`TMA` 30, `KSG` 26, `KWP` 3, `OGL` 3). Requiring one matching scheduled arrival/departure clock pair yields **1,261,530 rows (98.38%)**. A further 20,733 rows have no unique matching clock pair, including the 1,070 ambiguous matches on repeated visits. In **56,319 of 57,485 groups** (97.97%), the matched observations cover every scheduled serial. That coverage check is separate from event order and timestamp validation.

The 9,336 edge pairs each occur once in the topology file. **9,336 of 9,339** distinct unordered consecutive schedule pairs are present. The missing pairs are `BAHI–BOMN`, `CHKE–GNR`, and `CHKE–TNGL`. By route occurrence, **81,160 of 81,163** pairs join unordered and **40,538** join in stored order. **1,224,750 of 1,224,840** file-order consecutive observation pairs join unordered. Unmatched pairs can reflect skipped, changed, or misordered stops. The undirected topology has components of 4,727, 6, and 2 stations. Every supplied edge distance matches at least one corresponding route-distance difference. `ntrains` matches the number of distinct scheduled trains on 9,296 of 9,336 pairs. The recorded direction, weight provenance, and exact meaning of the 40 differences need confirmation before use.

The four observation clocks use `hh:mm AM/PM`, with minute precision and no explicit time zone, day offset, or full event datetime. **33,106 groups** have a scheduled clock decrease between consecutive file-order stops. For `12303` keyed `2024-09-02`, `PRYJ` departs at `09:45 PM` and `CNB` is scheduled at `12:02 AM`. Under the origin-date assumption, `CNB` is scheduled on `2024-09-03`. Its recorded arrival is `12:28 AM`, 26 minutes later. This supports a rollover check, while absolute dates still depend on the meaning of `date` and route validity.

For an audit-only check, I advanced a day at each backward scheduled clock in serial order, treating `date` as the local origin day for matched rows. This places the last scheduled departure in day-offset buckets `0` (1,344 routes), `1` (1,959), `2` (544), and `3` (45). **1,190 routes** then span at least 24 hours from first departure to last arrival and **145** span at least 48 hours. One example is `15656` from `SVDK` to `KYQ`, with a candidate elapsed time of 3,270 minutes. These are minimum nondecreasing clock interpretations. Corrupt orders, repeated route patterns, same-clock stops, and unrecorded whole-day gaps can change them.

Of the uniquely matched rows, 530,866 would have scheduled arrivals after their source date. For 1,203,076 rows the candidate actual arrival computed by adding the logged delay also matches the observed arrival clock modulo a day. The candidate dates extend through `2024-10-03`, with 19,278 candidate arrivals in October. **28,606 candidate arrivals in 15,492 groups** fall before the preceding row's candidate departure when both timestamps are available. For example, train `12303` on `2024-09-03` reports successive clocks consistent with a `BARH` arrival at `02:46 PM` following `MKA` departure at `06:12 PM`. These inversions limit both as-of-time feature use and historical replay. They do not establish which field is incorrect. Event day, time zone, and arrival/departure clock provenance remain open. No timestamps were written to derived data.

## Prediction head feasibility

| Approved head | Data evidence | Feasibility |
|---|---|---|
| Train Arrival Delay | 1,282,325 populated arrival fields, with 1,223,063 clock-congruent rows and a uniform one-minute difference for the rest. There are 56,369 uniquely aligned terminal rows. | Supported for forecasting the reported stop-arrival label, subject to event validity, prediction cutoff, target horizon, and a choice of stop-level or terminal evaluation. Independent actual-time provenance is still needed for operational claims. |
| Station Delay | A station-hour count check using candidate scheduled arrival times includes 1,261,530 rows in 802,762 nonempty windows across 4,602 stations. Of these, 547,194 windows (68.16%) contain one row, 255,568 contain two or more, and the maximum is 17. | Supported as a derived aggregate. Define scheduled versus observed arrival windows, eligibility, and the compatible train events before training or comparing to RSTGCN. Keep no-arrival windows masked, carry counts, and align the station and train labels for hierarchical consistency. |
| Departure Delay | `dep_delay` equals `arr_delay` as text and number on all 1,282,325 rows. Scheduled and actual dwell agree modulo a day on every row, even though actual arrival and departure clocks differ in 1,167,398 rows. The same one-minute discrepancy affects both heads. | **Independent supervision is unsupported by this release.** The fields are consistent with a shared shift of the schedule. Their origin is unverified. Deriving departure delay from these clocks reproduces the same signal, so the release cannot support a claim that a model learned independent departure or dwell behavior. |
| Severe Delay Probability | A threshold on verified-eligible reported arrival delays can define a binary event. The table below shows its sensitivity across illustrative cutoffs on all rows. | Supported conditionally on an approved threshold, horizon, label eligibility rule, chronological calibration, and enough positive observations in each evaluation slice. The probability is a model output. |

| Illustrative inclusive cutoffs, minutes | Positive rows | Share |
|---:|---:|---:|
| 15 | 499,273 | 38.94% |
| 30 | 310,791 | 24.24% |
| 60 | 166,339 | 12.97% |
| 120 | 82,981 | 6.47% |
| 360 | 16,888 | 1.32% |
| 1,440 | 185 | 0.014% |

## Features, as-of-time risks, and graph feasibility

| Feature family | Available or derivable | Availability requirements |
|---|---|---|
| Temporal | Service-date key, scheduled clocks, weekday/hour, route-relative day, and candidate lagged arrival delays. | Resolve service date semantics and actual event time availability. Use only lags known at cutoff. September alone cannot establish seasonal patterns. |
| Spatial | Station/zone codes, route stop order, cumulative route distance, static adjacency, edge distance, `ntrains`, and topology degree. | Validate schedule exceptions, distance units, and as-of provenance of the supplied topology and counts. Geographic coordinates and track geometry are absent. |
| Operational | Train number/name, candidate stop position, scheduled dwell, timetable-based headway or frequency where a service calendar is established, and earlier reported delay. | The release is retrospective. Its completed runs cannot serve as a prospective run roster. Actual dwell and departure delay offer no independent variation here. Platform, train priority, dispatch, track occupancy, passenger demand, and incident fields are absent. |

Station–station edges and scheduled train–station visit relations provide enough structure for a sparse heterogeneous graph prototype. Reverse visit edges are an available design choice after approval. The temporal part depends on an as-of schedule or on events established as observed by cutoff. The data cannot verify live train position, train conflicts, or track occupancy. Use route order to represent train travel where valid. The order of the stored topology endpoints provides no reliable network-wide travel direction. The topology appears route-derived and has no version or effective date. Confirm whether it was known before the evaluation period, or restrict graph construction and aggregate weights to schedule or training information available at the cutoff. `ntrains` is a static edge attribute with undefined observation timing.

For train features, exclude target-stop actual clocks, realized delays, future stops' observations, retrospective delay summaries, and future-derived graph edges. For station features, avoid including the focal arrival or future arrivals in rolling aggregates. Split chronologically on validated event availability and label windows, with explicit boundary handling for multi-day journeys and forecast horizons. Fit preprocessing statistics and calibration on the appropriate historical partitions. Keep validation/test labels out of feature engineering, graph weights, and threshold selection. When publishing any eventual metrics, describe this release's sampling and the exact target/horizon for each baseline comparison.

## Application limits

| Intended function | What this release supports | What needs further evidence |
|---|---|---|
| Passenger forecasts and connection assessment | Retrospective arrival-delay research and illustrative arrival estimates once event validity and horizons are settled. | Timely schedules, a reliable service calendar, independent departure observations, transfer requirements, real-time feeds, and demand or availability data for personalized alternatives. |
| Historical train animation | Schematic station-to-station playback for runs that pass timestamp and order checks. Transitions between stops would be inferred. | GPS or track geometry for geographic movement, observed intermediate locations, and reliable timestamps for contradictory sections. |
| Disruption simulation and optimization | Illustrative what-if scenarios on the route and topology abstraction using assumptions documented separately. | Disruption causes and starts/ends, dispatch decisions, track/platform capacity, operational priorities and safety constraints, and intervention outcomes. The release cannot validate realistic counterfactual effects. |

## Decision requested before preprocessing

First confirm from the dataset provider or an authorized copy of the documented nested data how the date keys, one-minute zero convention, and departure fields were produced. The next approval can choose either to investigate those source questions within the existing dataset or to proceed with a scoped preprocessing plan for arrival, station aggregate, and severe-delay feasibility while recording independently observed departure labels as a blocker. Decide the canonical run/visit key, timezone and event-date rules, station aggregation window, prediction horizons, split boundaries, and severe-delay threshold based on the evidence. Any change to head supervision needs explicit project approval.
