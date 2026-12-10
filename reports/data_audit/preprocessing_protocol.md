# DH-STGN RSTGCN preprocessing protocol

10 December 2026 · Design protocol with Task 2 scope update

Official RSTGCN September 2024 is the sole dataset. Task 2 preserves each released row and both original reported delay labels, with separate quality and eligibility masks. Independent departure-event supervision remains unverified. The approved architecture defines all four heads. Candidate times, forecast cutoffs and graph relations require the additional checks below when used in later tasks. [Approved preprocessing plan](./TASK_2_CLEANUP_AND_PLAN.md) · [Final dataset audit](./FINAL_DATASET_AUDIT.md) · [Approved architecture](../../ARCHITECTURE.md)

## 1. Pin file content and keep a reversible source record

At ingestion, use an approved manifest of SHA-256 hashes, byte sizes, actual encodings, exact header or JSON shape, canonical role, and upstream commit. Verify it before and after a run, and fail on unexplained input drift, repeated role assignment, or an unexpected schema. Raw filenames remain immutable. The official member names below are logical roles in configuration. For a future approved release, add a new manifest version and verify its schemas before processing it. [Verified file inventory and hashes](./critical_investigation.json)

| Local file | Canonical role | Official member |
|---|---|---|
| `data/raw/IRN_edges.csv` | Scheduled route visits | `train_routes_Sep2024.csv` |
| `data/raw/stations_zones_mapping.json` | Delay observations | `train_routes_delays_Sep2024.csv` |
| `data/raw/train_delays_Sep2024.json` | Station-zone map | `stations_zones_mapping.json` |
| `data/raw/train_routes_delays_Sep2024.csv` | Released station topology | `IRN_edges.csv` |
| `data/raw/README.md` | Dataset documentation | Repository `README.md` |

The upstream nested delay JSON served as a provenance check in Task 1B. Its records duplicate the local observations, so the production input for labels is the single verified flat CSV. The approved Task 2 row ID records the file role, hash and one-based logical row ordinal after the header. Preserve each original field. Status tables account for each parseable source record, including malformed fields and ineligible rows. Publish versioned artifacts after input verification, full reconciliation and a deterministic rerun.

## 2. Identity, route order, and join evidence

| Entity | Proposed identifier and ordering rules |
|---|---|
| Train and station | Ingest the train number and station code as strings. Preserve `00961` and the literal station `NAN`. Validate code shape and report mapping defects. Carry display names and zone attributes as optional metadata. Establish code equivalence with explicit mappings before unifying variants. |
| Source row | Key by release namespace, canonical file role, SHA-256, and logical record ordinal. Use this key for exact provenance. Avoid deriving identities from raw path names, parsed clocks, delay values, or position after sorting. |
| Train run | Use `(release namespace, train_no, raw_date_key)` as the candidate run identity for this release. Preserve source-date semantics as unresolved. Audit duplicated or incompatible run evidence and flag a collision for review. Carry the group key and original row index even if an operational run cannot be resolved. |
| Station visit | Assign the observation visit key from the run key plus original occurrence ordinal. Keep the station code as an attribute so repeated stops have distinct visit identities. For static routes, key a visit by the route-version manifest, train number, and source row ordinal. Persist source serial and file order as separate columns. |

Create a visit-candidate table with match status, schedule version, station and clock comparisons, and the reason for any excluded alignment. A unique `(train, station, scheduled arrival clock, scheduled departure clock)` candidate is evidence of alignment. A repeated stop with two matching candidates is ambiguous. Conflicting serials, missing visits, and mismatched dated schedules get explicit statuses. Route file order and observation file order survive every stage. Keep route-serial order as a separate interpretation. For `16545`, use the disagreement as evidence and avoid silently assigning `CHKE` a corrected serial. Record `TMA` in the observation namespace with its raw code and missing mapping, even when a graph relation or time alignment cannot be established.

## 3. Time fields and uncertainty

Store raw `date`, scheduled arrival/departure clocks, actual arrival/departure clocks, and delay text. Parsed clock-of-day minutes and parsed delay minutes are separate fields. A raw date key remains a run key. A verified absolute event timestamp requires source evidence for its calendar day, timezone, and meaning. Availability time is its own field and requires publication or ingestion evidence. RSTGCN lacks per-event availability timestamps.

Allow an explicitly named candidate time representation for retrospective analysis. Derive static schedule day offsets from an approved visit order and dated offsets from chronological interpretation of the dated scheduled clock pairs in observation file order. Track the assumed origin day and timezone separately, and record intervals or alternatives if more than one offset remains plausible. Record candidate actual time as scheduled candidate time plus the reported delay only where the diagnostic rule is valid. Carry the modulo-day residual against the raw actual clock as evidence. Keep the verified field null where provenance is absent. These candidates serve diagnostics and the retrospective benchmark; actual event publication times require separate evidence.

| Diagnostic evidence to retain | Resulting constraint |
|---|---|
| `date_key_semantics_unverified`, `timezone_unverified`, and `availability_unknown` | Exclude the affected field from operations that require verified absolute time or forecast-time availability. |
| `source_order_conflict`, `duplicate_route_serial`, `ambiguous_visit`, `unmatched_station`, `schedule_clock_mismatch`, and `schedule_basis_disagrees` | Preserve original rows and all candidate links. Restrict graph and window uses that require a unique visit and agreed placement. |
| `midnight_rollover_candidate`, `multi_day_candidate`, and `multiple_event_days_plausible` | Track day evidence and earliest/latest admissible event and label intervals. Withhold boundary-sensitive samples whenever unresolved days could change partition membership. |
| `clock_delay_residual_minutes`, `zero_label_clock_plus_one_minute`, and `clock_delay_disagrees` | Keep the recorded delay. Set clock-consistency status independently for arrival and departure. Treat the 59,262 zero labels with a one-minute clock discrepancy as a documented source behavior, with eligibility set per experiment. |
| `cross_stop_negative_gap`, `positive_to_zero_inversion`, `zero_time_positive_distance`, and `implied_speed_outlier` | Preserve signed candidate gaps, the previous/current visit IDs, basis, and testable/excluded counts. Flag the dependency for each use. Resolution requires corroboration. |
| `reported_delay_ge_24h`, `label_missing`, and `label_invalid` | Preserve genuine extremes. A reported `0` remains zero. Missing or invalid labels use explicit masks. Keep parsing and provenance separate from any plausibility screen. |

Advancing a day because a supported scheduled clock crosses midnight is distinct from claiming that an actual arrival occurred an extra day later. Preserve negative candidate gaps and the provenance of every assumed offset. Blocking an event for one target or input must leave its source row and other admissible uses intact.

## 4. Graph validation and forecast-time input rules

Preserve topology endpoint order, raw `distance` in kilometres, raw `ntrains`, and article/documentation provenance. The release represents unordered consecutive-stop pairs and `ntrains` matches source-order passage counts. Mark nonpositive distances before computing any inverse distance. Keep a connectivity mask separate from the validity of distance-derived edge features. Preserve the disconnected components and log any missing node indices or unsupported relations. Test edge bounds, deterministic node indices, edge direction and type, and split provenance. A `TMA` graph edge needs supporting route evidence and explicit inclusion rules. [Graph investigation](./critical_investigation.md#5-graph-integrity-and-as-of-availability)

For each forecast cutoff, a feature or edge must have **an evidence-backed `available_at` at or before cutoff** and, for outcomes used as historical inputs, a verified event time no later than the cutoff. Preserve issue time, source/version, and timestamp precision. A schedule or planned visit can describe a future event when its timetable version and roster were published before cutoff. Completed-run rows alone cannot establish which trains were known to be operating at cutoff. Build input station aggregates only from records available by the cutoff, and store missingness masks and known counts. Use the training graph rule in the experimental protocol. Arrival labels, departure clock fields, flags computed with future outcomes, target counts, and eventual visit order cannot enter inputs until their availability is established. Validation/test outcomes stay out of training statistics, route frequencies, late-status features, and station aggregate inputs.

## 5. Eligibility by intended prediction target

| Intended target | Label eligibility and masks |
|---|---|
| Train arrival delay | Use the original numeric arrival delay in minutes and the resolved visit when the task requires a dated stop. The retrospective setting may admit source-reported labels under an explicit rule. An as-of benchmark additionally requires the event/visit time and cutoff cohort to be supported and the label to be ascertainable at the evaluation freeze. Keep arrival-valid, timestamp-valid, and feature-eligible as separate conditions. |
| Station delay | Aggregate only arrival-eligible visits at the station in the defined window on the same time basis. Store the constituent visit IDs, label count, window membership rule, label-observed mask, and validity status. Count each eligible visit once. A window with no eligible observations has an unavailable target. An observed mean of zero is a valid value. For training, the station and train components of consistency must use the same label-eligible intersection. |
| Departure delay | Retain the released value with its provenance. The independent departure supervision mask is false for RSTGCN. Any separate qualified departure experiment or forecast presentation needs approval. A derived ETD may use the scheduled departure plus predicted arrival delay under an explicit scheduled-dwell assumption, only when its required schedule and visit are supported. Derived ETD has no independent departure supervision. |
| Severe delay probability | Use the same arrival eligibility as train arrival. Compute the binary event from recorded delay against an approved inclusive threshold in minutes. Sixty minutes is a trial definition. A missing arrival label yields a missing severe label. Keep the fixed event definition distinct from the probability-to-class cutoff used for F1. |

## 6. Partition before fitting and validate before release

Use chronological sample and label intervals, separate source-run identity from event timing, and enumerate purged windows, crossing runs, unresolved date groups, and late labels. Allow earlier observations only as as-of history for later splits when the original observation was already available. No fitted statistic can see future split data. Fit numeric scaling, any feature-only imputation, category mappings, categorical unknown rules, historical aggregates, graph weighting, and candidate feature selection from training indices only. Freeze those parameters for validation and test. Fit model calibration separately on a designated earlier validation block where the chronology permits. Keep the evaluation cohort and embargo rules in a versioned manifest. [Experimental protocol and proposed boundaries](./experimental_protocol.md)

Before constructing model-ready samples, require reconciled counts across raw, parsed, linked, masked, and eligible sets. Add focused synthetic verification for midnight and multi-day rollover, uncertainty across cutoffs, repeated and duplicate visits, the literal `NAN`, missing versus zero labels, one-minute discrepancy handling, long delays, invalid graph distances, graph index integrity, and temporal leakage. A future perturbation test must show that later raw outcomes, roster updates, and later edges cannot change a frozen earlier input. Re-run the materialization with the same manifest and compare deterministic outputs before releasing derived tables. These are acceptance criteria for a later approved implementation.
