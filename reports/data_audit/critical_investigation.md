# DH-STGN Task 1B · Critical RSTGCN dataset investigation

10 December 2026 · Read-only Data & Preparation audit · Preprocessing approval pending

The official RSTGCN archive contains the nested delay JSON missing locally. Hashes match each of the four local data files to a correctly named official archive member. The local CSV has identical arrival and departure delays on all 1,282,325 rows. Switching from the static timetable to dated schedule clocks leaves 28,586 of the 28,606 original candidate time inversions present on the same pairs. The three apparent schedule-to-topology edge omissions arise from sorting a route whose serial numbers disagree with its file order.

The investigation scanned the local observations in train/date groups. It kept only audit summaries and compact arrays for station-window statistics. The upstream ZIP was inspected in memory. Full counts, examples, source metadata, and before/after hashes are in the machine-readable report. [Investigation script](../../scripts/investigate_dataset.py) · [Machine-readable evidence](./critical_investigation.json) · [Task 1 audit](./dataset_audit.md)

## 1. Official release and local provenance

The public `main` inventory at pinned commit `160da04cd3b5dd72588b6cc72b08e84e0b7210b4` contains a 24,041,934-byte ZIP and a 9,989-byte README. The official README matches the local raw README byte for byte. The ZIP lists five files and contains the schemas documented in that README. The archive data members and local counterparts are below. [Official repository](https://github.com/KoyenaChowdhury/RSTGCN) · [Official README](https://github.com/KoyenaChowdhury/RSTGCN/blob/main/README.md) · [Official ZIP listing](https://github.com/KoyenaChowdhury/RSTGCN/blob/main/Indian-Railway-Network-and-Delays.zip)

| Official ZIP member | Uncompressed bytes | Verified schema | Local file with identical SHA-256 |
|---|---:|---|---|
| `train_routes_Sep2024.csv` | 5,353,376 | Stop serial, train number/name, station code/name, cumulative distance, scheduled arrival/departure clocks | `IRN_edges.csv` |
| `IRN_edges.csv` | 135,055 | `from,to,distance,ntrains` | `train_routes_delays_Sep2024.csv` |
| `train_routes_delays_Sep2024.csv` | 84,928,205 | Train/date/station, scheduled and actual arrival/departure clocks and decimal-minute delays | `stations_zones_mapping.json` |
| `stations_zones_mapping.json` | 66,202 | Flat station-code → zone-code object | `train_delays_Sep2024.json` |
| `train_delays_Sep2024.json` | 94,143,002 | Train → date → station → six clock/delay strings | Absent |

The upstream archive names and contents agree. The four local names point to the wrong official members, and the nested file was omitted locally. The local extraction or copying step that caused this permutation remains unverified. The local raw hashes before and after match the Task 1 inventory.

The public GitHub history lists 11 commits from August 19 through September 16, 2026. The initial commit has no ZIP at the release path. All 10 commits beginning with the August 19 archive upload expose the same ZIP size, member names, uncompressed member sizes, and member CRC-32 values. The nested JSON was present under its expected name from the first archive upload. SHA-256 equality with the local files was checked against the pinned current archive. The README also links to a reachable Kharagpur DataHub record titled *Indian Railway Operations and Delay Dataset – September 2024*. It describes a hierarchical release and provides a download link. The DataHub landing page was inspected independently of its download payload. [GitHub commit history](https://github.com/KoyenaChowdhury/RSTGCN/commits/main.atom) · [Initial archive upload](https://github.com/KoyenaChowdhury/RSTGCN/commit/6d0ca68e62cd396d4f2958aae619779e56f5f5) · [DataHub catalogue](https://datahubkgp.org/datasets/79deb8a0a7d361bb4f27)

## 2. Departure delay and the source methodology

The paper identifies RunningStatus.in as the source and describes arrival and departure delay as the respective differences between actual and scheduled times. Its four displayed examples use identical arrival and departure delays. The current RunningStatus.in rescheduled-trains view explicitly describes its displayed source departure as scheduled time plus running delay. That page is evidence about a current view. The exact September 2024 collection logic requires historical payloads or generation code. The current upstream tree has a README and ZIP. The README gives loading snippets and an illustrative HWH record containing unequal delays. The file comparison gives the evidence for the released records. [RSTGCN paper, Sections III–IV](https://arxiv.org/html/2510.01262v2#S3) · [RunningStatus.in rescheduled trains](https://runningstatus.in/rescheduledtrains) · [Official nested schema](https://github.com/KoyenaChowdhury/RSTGCN/blob/main/README.md#3-train_delays_sep2024json)

The new local scan compares the fields with exact decimal parsing. **1,282,325 of 1,282,325** arrival and departure delays are equal both numerically and as serialized text. In all 1,282,325 rows the arrival and departure clocks shift by the same number of minutes modulo one day, so the scheduled and actual dwell also agree modulo one day. **59,262 rows** encode a zero delay while the two actual clocks are each one minute later than scheduled. The nested archive independently confirms identical arrival and departure delay text on **all 1,282,325 stops**, along with equal dwell modulo one day. The nested and local release join one-to-one on train, date and station and match all four clocks and both numeric delay fields on every row. The nested format uses minute-only, hour-only, and combined hour/minute strings. The README's example for `12303` on `01-09-2024` illustrates different arrival and departure delays, while that train/date key is empty in the actual nested file. The shared signal already exists in the official nested artifact. The source data are consistent with applying one reported delay to both scheduled clocks, but the release does not establish who generated the shared shift or how. **Independent departure supervision remains unsupported by both formats.**

The nested file enumerates 116,760 train/date keys, of which 59,275 have empty station objects and 57,485 have stops. An empty dictionary indicates absence of observations in that file. It cannot distinguish a train that did not run from a missing collection. The paper reports 1,282,326 records, one above the full count in each inspected data format. The source of that one-record difference is unresolved. [RSTGCN paper, dataset record count](https://arxiv.org/html/2510.01262v2#S3)

## 3. Date semantics, order, and physical plausibility

The paper calls the date a running date, while the README describes a journey or observation date. **57,482 of 57,485** local train/date groups start at the station listed as the static origin. All stops in each group share a source date, including overnight visits. For train `12303` keyed `2024-09-02`, scheduled `PRYJ` departure is `09:45 PM` and the following `CNB` arrival is `12:02 AM`. This supports interpreting the key as a run or source-date identifier. The provider's historical status page for the example date could not be retrieved. The evidence does not settle whether the key is the scheduled start date, the actual start date for services delayed across midnight, or a provider-specific query date. The public release supplies no timezone, full event date, or explicit day index. [RSTGCN dataset description](https://arxiv.org/html/2510.01262v2#S3) · [Official flat schema](https://github.com/KoyenaChowdhury/RSTGCN/blob/main/README.md#4-train_routes_delays_sep2024csv)

### Two candidate schedules

Both methods provisionally anchor to the raw run date. The static method uses a unique `(train, station, scheduled arrival, scheduled departure)` match and advances the day on a backward scheduled clock in route serial order. The dated method uses the observation's scheduled clock pair and advances the day in CSV row order. For a testable actual event the logged delay is added to its candidate scheduled minute and checked against the actual clock modulo 1,440. Both methods leave negative travel gaps visible.

| Check | Static schedule | Dated schedule |
|---|---:|---:|
| Total file-order consecutive pairs inspected | 1,224,840 | 1,224,840 |
| Testable | 1,109,834 | 1,128,330 |
| Excluded from the pair test | 115,006 | 96,510 |
| Negative candidate travel gap | 28,606 | 29,462 |
| Groups with at least one negative candidate gap | 15,492 | 15,818 |

Each pair compares the preceding row's candidate departure with the current row's candidate arrival inside one train/date group. The static exclusions are assigned once in this order: absent scheduled visit candidate (121), ambiguous visit (1,074), unmatched scheduled clock pair (18,575), and actual clock/delay disagreement after alignment (95,236). The dated method only applies the last check, to all pairs. For the common testable pairs, 59 computed gaps change, 28,586 pairs remain inverted under both methods, 20 static inversions become nonnegative, and no common pair inverts only under the dated method. The dated method adds 876 inversions among its 18,496 extra testable pairs. Across uniquely matched rows, just 260 scheduled arrival offsets differ between methods. The dated schedule produces 33,569 groups with a rollover and assigns 2,949 arrivals to offset day 3 under the candidate date interpretation.

### Route order and timetable anomalies

- Station matching recovers **1,223,575 adjacent increasing pairs**, **50 increasing pairs with skipped serials**, **20 decreasing pairs**, and **1,195 unresolved pairs**. For this order test, a station with one route visit retains its serial even if its clocks disagree. Repeated stations retain a serial only when the clock pair distinguishes the visit.
- Routes `17029`, `17030`, and `16546` repeat station codes. The `16546` static route duplicates a 40-stop sequence and resets cumulative distance from 624 to 0. Of 1,070 rows with ambiguous visit matches, 1,040 are on `16546`, covering 26 source dates. The earlier route audit found 42 repeated train/station keys across those three routes.
- Route `16545` has two visits numbered `29`, `CHKE` and `GNR`. Its source order puts `CHKE` between visits numbered `18` and `20`. Sorting by serial generates all 20 decreasing matches in the observation order and explains the sign change for those 20 pairs. The correct serial for `CHKE` is unverified.
- There are **343** multi-stop static routes with a single repeated clock value. Train `22968` uses `04:05 AM` at all 21 static stops, while dated rows contain differing times. Of the 20,795 observations without a unique static visit/clock match, 19,663 have a scheduled clock mismatch and 62 have no train/station visit. Date-concentrated mismatches, such as 731 rows for `18236` on `2024-09-13` through `2024-09-29`, show the limitation of a single static timetable. Timetable updates, provider clock errors, and collection artifacts remain hypotheses.

### What accounts for the 28,606 static inversions

| Mutually exclusive observed pattern | Pairs | Interpretation |
|---|---:|---|
| Nonincreasing static serial with file-order disagreement | 20 | Confirmed sensitivity to the `16545` serial conflict. Dated schedule order gives a nonnegative gap in all 20 cases. |
| Positive delay followed by a recorded zero, with drop larger than scheduled travel time | 28,062 | Confirmed arithmetic conflict under both schedules. A missing-update fallback, stale status, or another source convention could produce the reset. Those mechanisms are unverified. |
| Positive delays at both stops, with drop larger than scheduled travel time | 524 | Confirmed arithmetic conflict under both schedules. Correcting the cause requires event dates or trustworthy status updates. |

For example, train `12303` on `2024-09-03` has 15 scheduled travel minutes from `MKA` to `BARH`. Its delay falls from 221 to zero, yielding a candidate gap of −206 minutes. For `13225` on `2024-09-05`, `PPTA` to `DNR` has 20 scheduled minutes, while the delay falls from 37 to 9, yielding −8 minutes. The local data establish the gaps and conflicting sequence, but cannot assign fault to the clock, delay field, event date, or collection timing for those cases.

Among 1,109,662 testable pairs with adjacent serials and positive route-distance differences, **28,585** have negative travel, **1,064** have zero travel at minute resolution, and **4,251** positive-time pairs imply an average speed above 200 km/h from the route distance. The speed threshold is an exploratory screen, and some distances are suspect. All 185 arrival delays of at least 24 hours still agree with the observed clock modulo one day. Nineteen static inversions include such a delay on either event. Modulo agreement cannot confirm the number of elapsed days. The candidate chronology is physically incompatible for inverted pairs, and no blanket day adjustment or record deletion was applied. [Distance units and graph definition in the paper](https://arxiv.org/html/2510.01262v2#S3)

## 4. Station aggregation sensitivity

Both time bases use the same **1,203,076** rows across **4,602 stations**. They require a unique static visit/clock match and a clock-congruent arrival delay. This excludes 79,249 observations from the comparison cohort. Inversions are retained where their individual arrival passes those rules. Scheduled windows use the candidate static scheduled arrival. Candidate actual windows use that minute plus the reported delay. All windows are fixed to the local midnight grid with an inclusive start and exclusive end. The analysis uses all supplied dates for diagnostics. Task 1's wider aligned-only cohort included one-minute discrepancies and therefore produced different 60-minute counts.

| Width (min) | Grouping basis | Nonempty | Single | Multi | Mean arrivals | Median | Max | Stations |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | Scheduled | 1,070,702 | 955,515 | 115,187 | 1.124 | 1 | 7 | 4,602 |
| 15 | Candidate actual | 1,064,939 | 945,709 | 119,230 | 1.130 | 1 | 7 | 4,602 |
| 30 | Scheduled | 948,241 | 761,005 | 187,236 | 1.269 | 1 | 10 | 4,602 |
| 30 | Candidate actual | 942,672 | 752,525 | 190,147 | 1.276 | 1 | 10 | 4,602 |
| 60 | Scheduled | 781,183 | 539,390 | 241,793 | 1.540 | 1 | 15 | 4,602 |
| 60 | Candidate actual | 780,027 | 539,516 | 240,511 | 1.542 | 1 | 16 | 4,602 |
| 120 | Scheduled | 601,672 | 350,230 | 251,442 | 2.000 | 1 | 24 | 4,602 |
| 120 | Candidate actual | 600,993 | 349,844 | 251,149 | 2.002 | 1 | 26 | 4,602 |
| 180 | Scheduled | 497,826 | 257,510 | 240,316 | 2.417 | 1 | 33 | 4,602 |
| 180 | Candidate actual | 497,603 | 256,447 | 241,156 | 2.418 | 1 | 36 | 4,602 |

The delay distribution below gives equal weight to each nonempty station window. Values are minutes. All ten distributions have a minimum and 10th percentile of zero. The JSON includes 25th/75th percentiles, standard deviations, and exact zero-window counts.

| Width (min) | Grouping basis | Mean | Median | P90 | P95 | P99 | Max |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | Scheduled | 33.55 | 10.00 | 81.0 | 148.0 | 383.5 | 4,322 |
| 15 | Candidate actual | 33.63 | 10.00 | 81.0 | 147.5 | 386.0 | 4,336 |
| 30 | Scheduled | 32.89 | 10.50 | 81.0 | 141.0 | 355.0 | 4,322 |
| 30 | Candidate actual | 32.85 | 10.50 | 80.0 | 141.0 | 357.0 | 4,336 |
| 60 | Scheduled | 31.88 | 11.33 | 79.5 | 133.0 | 315.0 | 4,322 |
| 60 | Candidate actual | 31.88 | 11.00 | 79.0 | 133.0 | 318.0 | 4,336 |
| 120 | Scheduled | 30.82 | 12.50 | 77.0 | 122.5 | 279.0 | 4,322 |
| 120 | Candidate actual | 30.73 | 12.33 | 77.0 | 122.5 | 277.0 | 2,795 |
| 180 | Scheduled | 29.97 | 13.00 | 75.0 | 116.0 | 255.0 | 4,322 |
| 180 | Candidate actual | 30.03 | 13.00 | 75.0 | 117.0 | 256.0 | 2,795 |

| Width (min) | Rows changing window from scheduled to actual | Shared nonempty keys | Scheduled only | Actual only | Mean absolute difference of shared window means (min) |
|---:|---:|---:|---:|---:|---:|
| 15 | 638,383 | 610,341 | 460,361 | 454,598 | 16.45 |
| 30 | 506,615 | 662,316 | 285,925 | 280,356 | 18.35 |
| 60 | 361,109 | 639,826 | 141,357 | 140,201 | 18.23 |
| 120 | 237,042 | 544,933 | 56,739 | 56,060 | 16.93 |
| 180 | 178,870 | 467,870 | 29,956 | 29,733 | 15.33 |

Wider windows reduce the fraction of single-arrival targets, but a typical nonempty window still contains one arrival at every width tested. Window membership changes substantially even where overall delay means are close. Any hierarchical consistency objective needs train and station labels from the same eligible arrivals, on the same time basis and horizon. Preserve counts and mask empty windows. A scheduled cohort can be formed at forecast time only with a timetable and service roster known before cutoff. Candidate actual membership here depends directly on the future delay label. It can be used to define a retrospective target, while using realized membership or realized counts as forecast features would leak the outcome. Final width, time basis, event eligibility, and chronological split boundaries should be evaluated jointly on training evidence after approval.

## 5. Graph integrity and as-of availability

- **Tamuria (`TMA`).** All 30 observations are on `13212`, between `JJP` and `GGH`. The static route and supplied topology instead connect `JJP` directly to `GGH`. The provider's current timetable identifies `TMA` as Tamuria and lists it between the same neighbors, with different clocks from the 2024 data. This corroborates the identifier and neighbor order. `TMA` is still absent from the released zone map and topology. The contemporary timetable was consulted for provenance and kept out of the audit inputs and proposed training data. [RunningStatus.in timetable for train 13212](https://runningstatus.in/timetable/13212)
- **Three apparent missing edges.** All occur only after sorting `16545` by serial. `BAHI–BOMN` follows the jump from serial 18 to 20, `CHKE–GNR` joins the duplicate serial 29 records, and `CHKE–TNGL` creates a −148 km distance step. None appears in the attached schedule's file order. The complete set of 9,336 file-order unordered schedule pairs matches the topology exactly. The topology contains 2-, 4-, and 3-hop paths for the three disputed pairs respectively. This evidence explains how the audit's sorting produced the three pairs and leaves the route's true sequence for source confirmation.
- **Nonpositive distances.** `SNNR–YPR` has −624 km, matching the `16546` boundary where its repeated sequence starts again at zero. `BBHT–NERH`, `DBEC–DCAB`, `DYE–SFX`, and `SEJ–VTP` have zero distance. The first three correspond only to zero step differences in the supplied routes. The last has one scheduled direction with a zero step and another with a 4 km step. The data show cumulative-distance and direction inconsistencies. Physical distances still need independent confirmation.
- **Disconnected components.** The undirected graph has components of 4,727 stations / 9,330 edges, 6 stations / 5 edges, and 2 stations / 1 edge. The six-station NR component is `ANT, ATPA, BAHL, BDGM, QG, SINA`. The two-station WR component is `KKD, PTP`. These are components of the released consecutive-stop topology. Physical rail isolation in September 2024 is unverified.
- **Direction and weights.** The paper defines the topology as undirected and `ntrains` as the count of distinct trains between neighboring stations. In the schedule, 7,979 of the 9,336 topology pairs are used in both directions. The stored endpoints have no reliable directional meaning. Against the serial-ordered schedule, `ntrains` equals the distinct-train count on 9,296 edges. It is higher by one on 37 and by two on three. Against the original file order, **all 9,336 weights equal the count of consecutive pair occurrences**, counting repeated route passages. Treat the released values as schedule passage counts, with effective timing unverified. [RSTGCN paper, graph definition](https://arxiv.org/html/2510.01262v2#S4)
- **Temporal provenance.** The public commits are dated in 2026. The paper's September 2024 test interval begins on September 26 at 08:00. The supplied graph and route files have no documented 2024 effective date or as-of roster snapshot. Their availability before evaluation is unverified. Date-stamped timetables or training-period-only graph and weight derivation would be needed to support causal input claims. [Official GitHub repository](https://github.com/KoyenaChowdhury/RSTGCN) · [RSTGCN evaluation protocol](https://arxiv.org/html/2510.01262v2#S6)

## 6. Verification and open decisions

The synthetic suite covers midnight and multi-day rollover, repeated station visits, duplicate serials, leading-zero train IDs, the literal `NAN` station code, one-minute zero-delay differences, delays over 24 hours, negative consecutive travel, and equal departure labels. It also checks nested key preservation and paired station aggregation. The 13 tests passed in the existing `.venv`. All five local raw files match their before/after SHA-256 hashes and the previous audit inventory. [Synthetic tests](../../tests/test_dataset_audit.py) · [Recorded hashes and results](./critical_investigation.json)

The remaining research blockers are independent departure provenance, authoritative event-day and timezone semantics, the source of recorded zero resets, and pre-evaluation graph availability. Final station windows and split boundaries require a separate approved decision. Preprocessing awaits approval.
