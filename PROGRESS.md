# DH-STGN progress and handoff
16 December 2026. Tasks 1–15D are complete and formally accepted. The accepted release remains `dhstgn-data-rstgcn-v1`. Task 15D is formally accepted.

## Historical setup notes from the initial workspace screenshot
- Research direction, primary dataset and latest architecture finalized at design level.
- Local root C:\DH-STGN and directories artifacts/checkpoints, artifacts/results, configs, data/raw, data/interim, data/processed, data/graphs, reports/data_audit, scripts, src/data_preparation, tests visible; root README.md, requirements.txt, .gitignore present.
- `.venv` active in PowerShell; dependency installation in progress in screenshot, not confirmed complete.
- Raw folder shows IRN_edges.csv, README.md, train_delays_Sep2024.json and truncated names beginning stations_zones_mapping and train_routes_delays_Sep. Verify exact names locally. README screenshot describes topology, station-zone mapping, routes and observed arrival/departure delays. Actual schemas and counts not audited.
- Codex installed in VS Code; project documentation handoff prepared.
- Earlier Colab T4 synthetic PyG forward/backward test passed (train_node and station_node), but no project training. Colab abandoned; CLI removal and runtime termination unconfirmed.
- HOD indicated GPU access will be provided; no credentials, allocation or server configuration confirmed.

## Task 1 audit · 2026-12-10

- Files changed are `scripts/audit_dataset.py`, `reports/data_audit/summary.json`, `reports/data_audit/dataset_audit.md`, and this log. The audit script reads the raw files and writes only the audit summary. The reports contain hashes, schemas, counts, decisions, and bounded examples.
- Python 3.12.2 (64-bit) from `.venv`. All 11 listed dependencies are installed. `pip check` returned `No broken requirements found.` Git status failed because the workspace has no detectable `.git` repository.
- Four filenames disagree with their contents. The 85 MB `stations_zones_mapping.json` is the observations CSV. The documented nested train delay JSON is unavailable. The rest of the local files provide the schedule, topology, and zone mapping. Full scans found 1,282,325 observations in 57,485 train/date groups, 3,892 train numbers, 4,735 mapped stations across 17 zone codes, and 9,336 topology edges. `TMA` accounts for 30 additional observation rows outside the mapped station set.
- Independent scans confirmed matching raw file hashes, date totals, identical arrival/departure delays and equal clock-derived dwell on all rows, and 59,262 zero labels with clocks one minute later. The audit found 20,795 observations without a unique schedule-clock match and 28,606 cross-stop time inversions under the candidate reconstruction. No preprocessing tests or model experiments were run.

Core commands executed in PowerShell from `C:\DH-STGN`:

```powershell
git status --short --branch
git rev-parse --show-toplevel
Get-Content -LiteralPath 'AGENTS.md','PROJECT_CONTEXT.md','ARCHITECTURE.md','DEVELOPMENT_PLAN.md','PROGRESS.md'
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' -m pip list --format=freeze
& '.\.venv\Scripts\python.exe' scripts/audit_dataset.py --output reports/data_audit/summary.json
& '.\.venv\Scripts\python.exe' -c "import ast; from pathlib import Path; ast.parse(Path('scripts/audit_dataset.py').read_text(encoding='utf-8')); print('Audit script parses')"
Get-FileHash -LiteralPath 'data/raw/IRN_edges.csv','data/raw/README.md','data/raw/stations_zones_mapping.json','data/raw/train_delays_Sep2024.json','data/raw/train_routes_delays_Sep2024.csv' -Algorithm SHA256 | Format-List Hash,Path
```

## Scope and proposed decisions at the end of Task 1

- Approved scope is the read-only Data & Preparation audit and its artifacts. The existing four-head architecture governs feasibility checks.
- Proposed for review are identification by file content, explicit string-safe identifiers, source confirmation of service-date semantics and field provenance, and validation of repeated stops and timestamp inversions. Severe thresholds and station-hour counts in the report are audit examples. Target windows, eligibility rules, thresholds, split dates, and graph relations await approval.

## Task 1B · Critical dataset investigation · 2026-12-10

- Added `scripts/investigate_dataset.py`, `tests/test_dataset_audit.py`, `reports/data_audit/critical_investigation.json`, and `reports/data_audit/critical_investigation.md`. Updated this log. Kept the scope to read-only audit computations, source inspection, and synthetic tests.
- The official ZIP at `160da04cd3b5dd72588b6cc72b08e84e0b7210b4` contains correctly named versions of all four locally mislabeled files. Their hashes match exactly, and the README also matches. The official 94,143,002-byte nested delay JSON was inspected from the ZIP in memory. All ten GitHub archive revisions since the first ZIP upload list the same five member names, sizes, and CRC-32 values. The DataHub catalogue was reachable. Its payload was outside the archive comparison. The filename permutation arose on the local copy path, with the specific step unresolved.
- All 1,282,325 nested stops join to the flat CSV with the same four clocks and equivalent numeric delays. Both formats contain identical arrival and departure delays on every row and preserve scheduled dwell modulo a day. The nested file does not restore independent departure supervision. There are 59,275 empty train/date dictionaries. The 59,262 one-minute discrepancies and persistent candidate inversions therefore remain relevant to both formats.
- Static schedule candidates had 1,109,834 testable pairs, 115,006 exclusions, and 28,606 inversions. Dated observation schedules had 1,128,330 testable pairs, 96,510 exclusions, and 29,462 inversions. The static inversion patterns are 20 duplicate-serial/order conflicts, 28,062 positive-delay-to-zero transitions, and 524 positive-delay drops exceeding scheduled travel. The date key is a proposed run anchor. Its exact calendar semantics remain unresolved.
- Station comparisons used the same 1,203,076 rows over 4,602 stations for all five window widths and both candidate time bases. No width was selected. The released topology exactly matches consecutive unordered schedule pairs in file order, and all 9,336 `ntrains` values match file-order passage counts. The three apparent omissions result from sorting the anomalous serial on `16545`. `TMA` is corroborated as Tamuria on `13212`, with no station mapping or topology endpoint in the official release. As-of topology availability is unverified.
- Synthetic audit suite returned `13 passed`. It covers all requested conditions, nested JSON streaming, and paired station aggregation. All five raw SHA-256 hashes match before and after Task 1B and match the Task 1 inventory. No processed tables or models were generated.

Core commands executed in PowerShell from `C:\DH-STGN`:

```powershell
git status --short --branch
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
& '.\.venv\Scripts\python.exe' -B scripts/investigate_dataset.py --official
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_dataset_audit.py
```

## Task 1C · Backup feasibility and protocols · 2026-12-10

- Added `reports/data_audit/backup_dataset_feasibility.md`, `reports/data_audit/backup_dataset_feasibility.json`, `reports/data_audit/preprocessing_protocol.md`, and `reports/data_audit/experimental_protocol.md`. Updated this log. The user accepted Tasks 1 and 1B and kept RSTGCN primary.
- Verified public access to `yadavsaurabh/indian-railways-runs` at `d131017ee61b65681a1908025b93813169e8fb8f`. The publisher declares GPL-3.0 and describes a third-party collection from Where is My Train. Rights to relicense upstream records are unverified. The audit kept the backup separate and read 47,956 rows in memory from 32 pinned CSV files. The JSON includes exact byte ranges and hashes. Set comparison found 3,205 of 3,892 RSTGCN train numbers represented by five-digit backup filenames.
- Among 16,858 screened reported interior stops with consistent clocks/labels, 15,300 had distinct arrival and departure delays, and 11,936 had both distinct labels and dwell differing by at least two minutes. `reported_at` precedes the listed departure for 12,351 of these rows. A broader chronology scan found 348 inversions in 30,987 clock-testable file-order pairs. None occurred in the 25,850 clock-testable pairs satisfying the unique local sequence rule. Independent departure observation remains unverified.
- Designed immutable role mapping, source IDs, uncertainty and eligibility masks, and chronological safeguards. Proposed a paper-compatible retrospective benchmark and a strict forecasting setting gated on historical as-of evidence. The 15/30/60/120/180-minute diagnostic used only the proposed training source dates and 303,060 tightly screened candidate arrivals. The 60-minute severe threshold is a candidate and no window was chosen from this diagnostic.
- Recommended option A for approval. Shared arrival labels support train arrival, station aggregates, and severe probability. ETD would be schedule-based and explicitly derived where available. Allocation of the approved departure head remains open. A separate backup experiment requires qualified departure provenance and rights.
- Verified SHA-256 for every raw file before and after the task against Tasks 1 and 1B. Production preprocessing and model execution were outside this task. Verification focused on audit arithmetic, reports, links, pinned metadata, and raw hashes.

Core PowerShell invocations from `C:\DH-STGN`:

```powershell
git status --short --branch
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
```

The backup audit and training-date window diagnostic ran as inline Python fed to `& '.\.venv\Scripts\python.exe' -B -`. The former requested the pinned Hugging Face revision metadata endpoint and the recorded original CSV byte ranges. The latter reused `scripts/audit_dataset.py` and `scripts/investigate_dataset.py` helpers with source dates `2024-09-08` through `2024-09-20` and the masks documented in the experimental protocol.

## Departure delay recalculation · 2026-12-10

- Added `reports/data_audit/departure_recalculation.md` and `reports/data_audit/departure_recalculation.json`. Updated this log. The authorized work was a read-only clock recalculation and official-source verification.
- Recalculated arrival/departure delay and scheduled/actual dwell on every one of 1,282,325 local rows. Direct clock subtraction yielded 1,908 unequal delay pairs. The differences were exactly −1,440 minutes on 1,488 rows and +1,440 on 420 rows. Arrival/departure delay residues and scheduled/actual dwell residues matched on every row. No event dates were assigned.
- For each delay field, 1,222,878 residues exactly match the numerical label, 185 labels at least 24 hours match only modulo one day, and 59,262 shared zero labels have a one-minute clock discrepancy. Calendar-day components and the one-minute source convention remain unverified.
- Re-read the pinned official nested JSON in memory. The exact train/date/station join matched all 1,282,325 clock and numeric label records, and independent nested calculations reproduced every aggregate. The five raw SHA-256 hashes matched before and after and against Task 1B. The existing synthetic audit suite returned `13 passed`.
- The calculation recovers no independent departure supervision from RSTGCN. Keep the departure eligibility decision pending architecture review. Production preprocessing and model training remain outside the approved experiment.

Core PowerShell invocations from `C:\DH-STGN`:

```powershell
git status --short --branch
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_dataset_audit.py
```

The full local scan and official verification ran as inline Python fed to `& '.\.venv\Scripts\python.exe' -B -`. They used the exact clock arithmetic documented in the report and the existing content-based inventory, bounded nested JSON parser, and record-join helpers. The source URL, commit, and archive/member hashes are recorded in the JSON.

## Task 1D · Historical departure recovery · 2026-12-10

- Added `scripts/departure_recovery_source.py`, `scripts/historical_departure_recovery.py`, `tests/test_departure_recovery_pilot.py`, `reports/data_audit/historical_departure_recovery.md`, `reports/data_audit/historical_departure_recovery.json`, and `reports/data_audit/departure_recovery_pilot.parquet`. Updated this log. Scope was limited to source discovery, the 100-group audit, and separate enrichment evidence.
- Covered all 17 mapped origin zones, 99 train IDs, and 2,355 visits, including `12303` on `2024-09-02`. RunningStatus.in and RouteAI restrict automated collection. Direct NTES/COA/RTIS September 2024 event archive access was unverified. Where Is My Train is the backup publisher's declared upstream.
- The pinned public backup yielded 50 exact-date groups, 930 station-occurrence matches, 868 dated schedule matches, and 631 interior comparisons. Of those, 603 had distinct delays and dwell variation, 519 had a report time before departure, and none had verified independent departure provenance. All 2,355 masks in the evidence table are false. Train `12303` on the required date matched all 25 RSTGCN dated schedule visits, with only 3 of 24 comparable arrival clocks agreeing.
- Bounded date ranges initially found 43 groups. Full reads of the 11 selected unordered train assets yielded seven more. Bounded full-file confirmation completed all 17 exact-date misses, and 33 other train IDs lacked a pinned five-digit CSV. The pilot used 409 logical requests, 63,991,657 response bytes, and zero paid calls. Every existing raw SHA-256 matched before, after and against the departure recalculation checkpoint.
- The combined synthetic test suite returned `21 passed`. Partial recovery of departure-valued clocks is feasible, with independent supervision still unverified. The Parquet is audit evidence pending review. Production preprocessing, a nationwide recovery run, architecture changes, and model training are outside Task 1D.

Core PowerShell invocations from `C:\DH-STGN`:

```powershell
git status --short --branch
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
& '.\.venv\Scripts\python.exe' -B scripts/historical_departure_recovery.py --public-hf
& '.\.venv\Scripts\python.exe' -B scripts/historical_departure_recovery.py --public-hf --retry-disordered
& '.\.venv\Scripts\python.exe' -B scripts/historical_departure_recovery.py --public-hf --confirm-missing
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_dataset_audit.py tests/test_departure_recovery_pilot.py
```

## Task 1D supplement · RunningStatus.in direct URL · 2026-12-10

- The user opened the [dated 12303 record](https://runningstatus.in/status/12303-on-20240902) manually and reported equal displayed arrival and departure delays at all 18 visible intermediate stops. The workspace's default network could not connect. One approved header-only request to the exact URL returned `HTTP/1.1 403 Forbidden` with `Cf-Mitigated: challenge` and `Server: cloudflare`. The public web reader also could not retrieve the dated page. This reproduces the prior exact-path 403 and identifies the access challenge on the new request. Application rendering never received a journey response in this test. The current history index covers recent runs and its availability differs from the direct dated URL. [Cloudflare header documentation](https://developers.cloudflare.com/cloudflare-challenges/challenge-types/challenge-pages/detect-response/) · [RunningStatus.in history](https://runningstatus.in/history/12303) · [Terms](https://runningstatus.in/terms-and-conditions)
- The released `12303` run for `2024-09-02` contains 25 visits, including 23 interior visits, with identical arrival/departure labels and equal clock-derived dwell modulo one day at 25/25. `HWH` and `DDU` have both clocks one minute later than schedule despite zero delays. The dated website comparison is limited to the user's aggregate observation. Station-level overlap and September actual-clock agreement are unverified. The earlier backup comparison was a different source. The RSTGCN paper identifies RunningStatus.in as its upstream. [Departure recalculation](reports/data_audit/departure_recalculation.md) · [Consolidated pilot findings](reports/data_audit/FINAL_DATASET_AUDIT.md) · [Paper](https://arxiv.org/html/2510.01262v2#S3)
- The current timetable matched all 25 released stop codes in order and all 25 cumulative distances. Both scheduled clocks matched at 4/23 interior stops (`CNB`, `ETW`, `TDL`, `ALJN`) and both differed at the other 19. At `BWN` the release has 09:05/09:08 and the current timetable has 08:55/08:57. At `PNBE` the release has 16:00/16:10 and the current timetable has 15:43/15:50. The dated page needs a row-level comparison or timetable version metadata to identify whether it reuses a later schedule, reflects historical changes, or shows a different schedule snapshot. [Current timetable](https://runningstatus.in/timetable/12303)
- All 23 numeric speeds on the current timetable match rounded segment distance divided by scheduled time from the previous departure to the current arrival, using the displayed day numbers. For `DGR`, `62 km / 50 min` rounds to `74 km/h` on that page. The historical speed formula is unverified. Applying three possible denominators to the released `BWN` to `DGR` data gives 100.54 km/h from previous actual departure, 93.00 km/h from previous actual arrival, and 79.16 km/h from origin actual departure with cumulative distance. Those benchmarks can distinguish the formulas after the dated clocks and speed are read. [Current timetable](https://runningstatus.in/timetable/12303)
- No independently observed September 2024 departure was verified by this supplement. RunningStatus.in describes aggregated running data recorded as trains are queried. Its terms require prior written consent for automated extraction. A provider research export with source-event provenance and timetable version remains unverified. CRIS documents separate arrival and departure RTIS updates to COA, and public September 2024 event-level export access remains unverified. [RunningStatus.in disclaimer](https://runningstatus.in/disclaimer) · [Operator contact](https://www.runningstatus.in/about) · [CRIS RTIS](https://cris.org.in/loadpage?page=proRTIS) · [CRIS COA](https://cris.org.in/loadpage?page=proCOA)
- No frozen Task 1E validation CSV was present. The draft selector's training-schedule screen yielded zero candidates for a long segment at a small station. An in-memory run used the draft seed and eligibility and relaxed only that extra screen for this stratum, where 69 rows met the other criteria. The resulting ten provisional links are listed below. No page in this list was fetched. No validation value or provenance was assigned. Both raw hash inventories matched. Only `PROGRESS.md` changed during the supplement.

| Train | Run-date key | Stop and sequence | Draft selection | Browser link |
| --- | --- | --- | --- | --- |
| `12971` | 2024-09-27 | `ST` Surat, 7 | On time, major junction proxy | [Open](https://runningstatus.in/status/12971-on-20240927) |
| `12995` | 2024-09-29 | `NSD` Nasirabad, 18 | On time, small station proxy | [Open](https://runningstatus.in/status/12995-on-20240929) |
| `15204` | 2024-09-30 | `GD` Gonda, 9 | Small delay, short segment | [Open](https://runningstatus.in/status/15204-on-20240930) |
| `22182` | 2024-09-27 | `VGLJ` Virangana Lakshmibai Jhansi, 5 | Small delay, midnight crossing | [Open](https://runningstatus.in/status/22182-on-20240927) |
| `14610` | 2024-09-27 | `SRE` Saharanpur, 17 | Moderate delay, recovery | [Open](https://runningstatus.in/status/14610-on-20240927) |
| `12111` | 2024-09-30 | `KYN` Kalyan, 4 | Moderate delay, long segment | [Open](https://runningstatus.in/status/12111-on-20240930) |
| `15018` | 2024-09-26 | `MYR` Maihar, 37 | Severe delay, midnight crossing | [Open](https://runningstatus.in/status/15018-on-20240926) |
| `18464` | 2024-09-27 | `ANV` Annavaram, 25 | Severe delay, recovery | [Open](https://runningstatus.in/status/18464-on-20240927) |
| `12340` | 2024-09-29 | `MNAE` Mankar, 12 | 132 km, small station proxy, extra screen relaxed | [Open](https://runningstatus.in/status/12340-on-20240929) |
| `16331` | 2024-09-29 | `MALM` Manthralayam Rd, 16 | Multiday scheduled route | [Open](https://runningstatus.in/status/16331-on-20240929) |

PowerShell commands used from `C:\DH-STGN`

```powershell
git status --short --branch
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
curl.exe --head --silent --show-error --max-time 15 https://runningstatus.in/status/12303-on-20240902
```

The local comparison and provisional selection used inline Python via `& '.\.venv\Scripts\python.exe' -B -`. It reused `base.inventory()`, `base.audit_schedule()`, `scan()`, `fit_segment_priors()`, `evaluate()` and `manual_rows()` from the existing Task 1E draft. It printed links and checked the raw hashes a second time. The public timetable checks used the timetable visible to the web reader and the local route summary. Git status again found no repository metadata in this workspace.

## Task 1E · Physics-constrained departure delay reconstruction · 2026-12-10

- Completed `scripts/physics_constrained_departure_reconstruction.py` and added `tests/test_departure_reconstruction.py`. Added `physics_departure_reconstruction.md`, `physics_departure_reconstruction.json`, `departure_method_comparison.csv`, `departure_sensitivity_analysis.csv`, `manual_departure_validation_10.csv`, `manual_departure_validation_10.md`, and `experimental_departure_reconstruction.parquet` under `reports/data_audit/`. The Parquet holds retrospective evidence and all independent supervision masks are false.
- PC-WLS combines current and next candidate actual arrivals with released schedule references and clips dwell to the admissible closed interval. The primary assumptions are equal weights, zero minimum dwell and one minute minimum running. Of 1,282,325 rows, 494,167 (38.54%) pass the primary rule. Of 494,486 pairs tested after earlier checks, 319 have empty intervals. The largest earlier exclusions are candidate arrival inversions in a run (434,811 rows), disagreement between positive route and topology distances (182,460), and one-minute zero-label clock discrepancies at either endpoint (63,279). The results and evidence distinguish candidate timestamps, retained original labels and independently observed departure eligibility.
- Primary M3 estimates differ from the original arrival label on 345,116 eligible rows. Median departure estimate is 10 minutes and median feasible interval width is 33 minutes. M0 equals unprojected M1 on the cohort, and both violate the experimental bounds on 958 rows. M3 produces no arithmetic bound violations. The sensitivity grid has 18 scenarios. Hypothetical 110 and 130 km/h ceilings with zero minimum dwell exclude 4,819 and 3,465 additional pairs. The interval and grid ranges express conditional feasibility and sensitivity. Verified September 2024 speed/dwell limits for M5 are unavailable. The primary elapsed-time bounds alone permit implausible implied speeds.
- Approved for Task 1E only is the fit window `2024-09-08` through `2024-09-20` inclusive, with whole-journey purging. It gives 75,132 fit pairs, including 25,441 on 792 adequately supported directed segments. The internal Huber diagnostic scored arrival-to-arrival time at 7.48 minutes MAE versus 7.54 for schedule on the later internal cohort. That result concerns an elapsed-time proxy. The separate dwell and running durations remain unidentified.
- All ten provisional manual visits passed primary eligibility and were frozen. Mankar had two training rows on the directed Mankar–Howrah pair and fell short of the 20-row auxiliary screen. Its primary estimate is 39 minutes with bounds [39, 150]. No replacement was needed. The two sets of website consistency and independent accuracy fields remain empty. The user reported eight historical displayed speeds matched the displayed departure/arrival fields after rounding. These speed values were omitted as independent constraints. No historical website pages were requested in Task 1E.
- The complete CPU scan and Parquet export took 21.83 wall seconds and peaked at 354.3 MiB process RSS. All 41 tests passed. Read-back verified all 494,167 reconstructed departures against their timestamps and matched the ten frozen estimates, checked blank external columns and checked all five raw SHA-256 hashes against both the initial inventory and departure recalculation checkpoint. `pip check` reports no broken requirements. Git inspection found no `.git` metadata.
- Proposed for review is M3 as an experimental, retrospective mathematical reference. Independent departure accuracy is unmeasured. Point pseudo-target, interval and combined losses remain proposed only. Production preprocessing, model training and operational ETD use require a separate decision. The user-approved title, architecture and four heads govern subsequent work.

Core commands used from `C:\DH-STGN`

```powershell
git status --short --branch
& '.\.venv\Scripts\python.exe' -B -m pip check
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
Get-FileHash -LiteralPath 'docs/DH-STGN_Architecture.webp' -Algorithm SHA256
& '.\.venv\Scripts\python.exe' -B scripts/physics_constrained_departure_reconstruction.py --evidence
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider
```

The independent read-back used inline `& '.\.venv\Scripts\python.exe' -B -` with `pyarrow.parquet.ParquetFile.iter_batches`, recomputed the departure timestamps and manually frozen values, and compared `base.inventory()` with the departure recalculation JSON. The Task 1E report and frozen lookup table were retired in Task 2. [Consolidated historical findings](reports/data_audit/FINAL_DATASET_AUDIT.md)

## Task 2 · Phase A inventory and preprocessing plan · 2026-12-10

- The user finalized official RSTGCN September 2024 as the sole dataset and concluded the alternative-source, departure recovery and PC-WLS investigations. Both original delay labels are to be preserved. Independent departure accuracy remains unestablished. The finalized title, diagram, four heads and application deliverables govern the project.
- Inspected the workspace hierarchy, project instructions, progress, source documentation and architecture diagram. The removal inventory specifies 17 individual experimental files totaling 22,279,370 bytes with current SHA-256 fingerprints. The retained audit scripts and tests have no imports from these candidates. No separate sample downloads or project cache files were found outside the preserved `.venv`. Created `reports/data_audit/FINAL_DATASET_AUDIT.md` and `reports/data_audit/TASK_2_CLEANUP_AND_PLAN.md`.
- Rechecked the five raw fingerprints against the recorded official comparison. The diagram SHA-256 matches Task 1E. The existing `.venv` reported no broken requirements. The 13 retained audit tests passed. Git found no repository metadata. The workspace inventory and import/reference check used inline Python via `& '.\.venv\Scripts\python.exe' -B -` with read-only `os.walk`, file hashing and AST import inspection.
- Awaiting approval for the exact proposed list. Kept the original files and pre-approval code in place. After approval, verify each listed path and fingerprint, remove only authorized files, update current documentation references, and implement and validate the versioned preprocessing stage. [Consolidated audit](reports/data_audit/FINAL_DATASET_AUDIT.md) · [Exact cleanup list and production plan](reports/data_audit/TASK_2_CLEANUP_AND_PLAN.md)

Verification commands used from `C:\DH-STGN`

```powershell
git status --short --branch
Get-ChildItem -LiteralPath . -Force
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
& '.\.venv\Scripts\python.exe' -B -m pip check
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_dataset_audit.py
```

## Task 2 · Approved Phase A execution · 2026-12-10

- The user approved the exact 17-file inventory and the seven preprocessing steps. The initial authorized PowerShell execution resolved all paths under the workspace and checked each SHA-256 and length, the consolidated findings and retained Python references. It used `Remove-Item -LiteralPath $name -ErrorAction Stop` for each verified file and checked `Test-Path -LiteralPath $name` afterward. Successful output listed all 17 paths, totaling 22,279,370 bytes.
- On resumption, the successful tool execution record matched the approved inventory exactly. The same 17 paths were still absent. Recorded the verification results in `reports/data_audit/TASK_2_CLEANUP_RECEIPT.json`. Updated the project context and protocols for the sole RSTGCN dataset decision and resolved links to the retired evidence. Historical reports and test results in this log retain their dated scope. [Cleanup receipt](reports/data_audit/TASK_2_CLEANUP_RECEIPT.json) · [Final dataset audit](reports/data_audit/FINAL_DATASET_AUDIT.md)

## Task 2 · Production preprocessing and acceptance · 2026-12-10

- Completed `configs/source_manifest.json`, `configs/preprocessing.yaml`, the `src/data_preparation/` package, `scripts/preprocess_dataset.py` and `tests/test_preprocessing.py`. The package includes the source loader, explicit Arrow schemas, route alignment, candidate time and quality processing, independent Parquet reconciliation, staged publication and reporting.
- Published `train_observations.parquet`, `train_schedules.parquet`, `station_metadata.parquet`, `railway_topology.parquet` and `preprocessing_manifest.json` under `data/interim/rstgcn_v1/`. The validation reports are `reports/data_audit/preprocessing_report.md` and `preprocessing_report.json`. Updated `PROJECT_CONTEXT.md`, `DEVELOPMENT_PLAN.md`, the Task 2 plan and both protocols with the approved dataset decision and current gate.
- Both staged runs reconciled 1,282,325 observations, 85,055 schedule rows, 4,735 station mappings across 17 zones and 9,336 released edges. Every original train and station code, date key, four clocks, and both raw and typed delay labels matched. The 3,892 train IDs retain 745 leading-zero IDs. Literal `NAN` is preserved on 246 observations and `TMA` is flagged as unmapped on 30. Both original labels range from 0 to 4,336 minutes, with 458,792 zeros and 185 values at least 24 hours each. All edge pairs, distances and passage counts reconcile to the release. Component sizes are 4,727, 6 and 2.
- The pipeline found 1,261,530 unique schedule-clock matches and 1,260,730 valid ordered alignments. Candidate timestamps require matching dated and static schedule offsets. Of 1,108,885 assessed consecutive gaps, 28,542 are negative and retain their sign. Retrospective reported-label eligibility is 1,282,295 rows per delay field. Candidate arrival-timing eligibility is 1,142,957 rows. Strict forecasting eligibility and independent departure provenance are zero. All verified-event and availability timestamps are null.
- The two runs reproduced all logical table fingerprints, schemas, row counts, labels, alignment results, candidate timestamps, masks and topology. They took 126.692 s and 115.419 s. The process high-water RSS readings were 658.47 and 698.05 MiB. The latter includes the first run. All 28 tests passed in the CLI gate. `pip check` returned `No broken requirements found.`
- An independent read-back confirmed publication receipts, the exact set of staged artifacts, physical Parquet hashes, schemas and forecasting metadata, mask totals, and links to active local documentation. Final raw hashes matched both pre-run inventories and the pinned release. The diagram hash remained `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`. Git status found no repository metadata. [Production validation](reports/data_audit/preprocessing_report.md) · [Production manifest](data/interim/rstgcn_v1/preprocessing_manifest.json)

PowerShell commands executed from `C:\DH-STGN`

```powershell
git status --short --branch
& '.\.venv\Scripts\python.exe' -B -m pip check
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_dataset_audit.py
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider
& '.\.venv\Scripts\python.exe' -B scripts/preprocess_dataset.py --run-tests
Get-ChildItem -LiteralPath 'data/raw' -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
Get-FileHash -LiteralPath 'docs/DH-STGN_Architecture.webp' -Algorithm SHA256 | Format-List Hash,Path
```

The receipt recovery and independent published-artifact checks used inline PowerShell here-strings piped to `& '.\.venv\Scripts\python.exe' -B -` and `& '.\.venv\Scripts\python.exe' -X utf8 -B -`. The published-artifact check used `hashlib.file_digest` and `pyarrow.parquet.ParquetFile` against the saved manifest, raw files, and diagram. The cleanup receipt was checked against both the original successful execution output and the exact approved inventory.

## Task 3 · Production feature engineering · 2026-12-11

- The user accepted Task 2 and approved the retrospective 60-minute grid, 1/2/3-hour station horizons, 168-hour context, inclusive 60-minute severe threshold, minutes and assumed Asia/Kolkata wall time. The context, training, validation and testing partitions contain 168, 386, 54 and 112 hours. The approximation and exact boundaries are recorded in `configs/feature_engineering.yaml` and the split manifest.
- Added `configs/feature_schema.json`, `reports/data_audit/feature_specification.md`, `scripts/build_features.py`, `tests/test_feature_engineering.py` and the feature engineering, chronological splitting, temporal, spatial, train, station, target construction, normalization, validation and reporting modules under `src/data_preparation/`. The historical input stream uses row-local clock congruence and static route alignment. Task 2's later-stop chronology is restricted to screening retrospective supervision. Train feature snapshots index the most recent eligible history. Train targets retain null forecast issue and lead fields pending sampling approval.
- Published 14 Parquet tables and three JSON manifests under `data/preprocessed/rstgcn_v1/`, totaling 260,491,479 bytes. There are 1,178,918 train feature snapshots, 3,409,200 station-hour feature rows and 1,282,325 original visit target candidates. Both original labels, source IDs, leading zeros, literal `NAN` and unmapped `TMA` reconcile. Eligible visit candidates total 775,035 (579,195 train, 49,962 validation and 145,878 test). The first-exclusion whole-run quarantine withheld 102,688 additional visits after prior screens.
- The actual-hour target view contains 513,807 nonempty station-hours and 1,540,923 available cutoff/horizon targets after joining the interval index. The scheduled-hour sensitivity contains 514,349 nonempty station-hours and 1,542,449 available cutoff/horizon targets. Both views use the exact same visit cohort. A shared cutoff/horizon index reconstructs the empty masked cells without dense target copies. All 1,550,070 hierarchical membership rows reconcile to their view, station, hour and eligible visit. The released topology retains all 9,336 records and three components. The five nonpositive distances retain connectivity and have null usable kilometres.
- Two builds matched logical fingerprints, schemas, counts, row order, target membership, splits and training-only normalization. Core build times were 119.255 s and 137.553 s, totaling 256.808 s. Peak process RSS was 2,960.60 MiB. All 42 tests passed before and after construction. `pip check` found no broken requirements. An independent publication check verified output hashes and schemas, numeric input authorization and finiteness, fitted training row counts, the severe threshold, and original raw, intermediate, manifest and diagram hashes. Git status found no repository metadata.
- Train supervision sampling, fixed-time and station-step horizons, independently verified departure supervision, service rosters and observation availability remain unresolved. The template headway and neighbour features use conditional released static evidence. Strict historical eligibility is zero. Updated `DEVELOPMENT_PLAN.md` and this handoff. [Feature specification](reports/data_audit/feature_specification.md) · [Validation report](reports/data_audit/feature_engineering_report.md) · [Manifest](data/preprocessed/rstgcn_v1/feature_manifest.json)

PowerShell commands executed from `C:\DH-STGN`

```powershell
git status --short --branch
& '.\.venv\Scripts\python.exe' -B -m pip check
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider
& '.\.venv\Scripts\python.exe' -B scripts/build_features.py
```

The independent post-publication checks used an inline PowerShell here-string piped to `& '.\.venv\Scripts\python.exe' -X utf8 -B -` with `verify_inputs`, `sha256_file`, `ParquetFile`, `iter_model_inputs` and Polars full-table scans. Both preprocessing and newly added feature tests were included in the CLI gates.

## Task 4 · Static validation and expiration policy review · 2026-12-11

- The user accepted Tasks 1–3 and authorized graph construction subject to the stale-run policy gate. Inspected clean local `main` at `e9d39e01e375629b1c72766e8aee1da9e735f0fe` and confirmed `data/graphs/` is ignored. Verified raw files, four Task 2 Parquet inputs, 14 Task 3 Parquet inputs, both release manifests, split and normalization manifests, and the diagram before and after execution. The 42 existing tests passed, `pip check` found no broken requirements, and PyTorch and PyG were unavailable locally.
- Added `configs/graph_construction.yaml`, `reports/data_audit/graph_specification.md`, `scripts/build_graphs.py`, `tests/test_graph_construction.py` and four graph package modules for input verification, static indexing, causal run state and expiration diagnostics. The configuration records hourly and arrival-event cutoffs, approved 1/2/3 station-hour and train-visit horizons, a 30-minute interaction window, and a symmetric 16-neighbour cap. The production expiration parameter stays null.
- Validated in memory 4,735 station nodes, 9,336 topology records with 18,672 directed connectivity edges, 3,892 train service identities and 85,055 route occurrences. The three components have 4,727, 6 and 2 stations. The five nonpositive distances retain both orientations with unavailable usable distance. The 745 leading-zero service IDs, literal `NAN` and 30 unmapped `TMA` visits remain accounted for. The frozen training vocabulary maps 399 released services to unknown. The primary station-horizon target inventory reconciles to 1,540,923.
- Two training-only replays matched on all metrics. They evaluated 386 hourly and 23,160 distinct arrival-event cutoffs with context history. Of 31,671 runs with eligible training events, 1,680 had no eligible terminal arrival by the training boundary. Terminal-only retained 1,557.0 mean active runs. The proposed six-hour cap retained 1,213.9, with the same 494,179 unique hourly target visits and 99.59% of supervised hourly queries. The four- and two-hour caps retained 98.45% and 92.18% of supervised hourly queries. These diagnostics compare retrospective coverage and roster churn. They cannot establish physical run status.
- The diagnostic took 31.961 s including verification, with replay times of 14.623 and 14.595 s and peak RSS of 2,175.21 MiB. The extended suite passed 47 tests. Graph publication remained gated during this diagnostic. The archived reports preserve the original reviewed statistics. [Specification](reports/data_audit/graph_specification.md) · [Policy review report](reports/data_audit/graph_expiration_diagnostic.md)

PowerShell commands executed from `C:\DH-STGN`

```powershell
git --no-optional-locks status --short --branch
git rev-parse HEAD
git check-ignore -v --no-index 'data/graphs/rstgcn_v1/graph_manifest.json'
& '.\.venv\Scripts\python.exe' -B -m pip check
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider
& '.\.venv\Scripts\python.exe' -B scripts/build_graphs.py --diagnose-expiration
```

The input read-back also used an inline PowerShell here-string piped to `& '.\.venv\Scripts\python.exe' -X utf8 -B -` to compare all pinned file hashes, Parquet schemas and allowlist counts. The diagnostic recomputed independent before and after inventories through `verify_graph_inputs`.

## Task 4 · Approved production graph release · 2026-12-11

- The user approved expiration when observation age exceeds 360 minutes, with reactivation from a fresh eligible observation unless terminal evidence has closed the run. Implemented sparse static indexing and run deltas, six message-passing relations, on-demand station-indexed interactions, hourly and updated-run event issuance, multiscale history, separate forecast labels and exact station target membership. The graph package includes the public NumPy/Polars loader and training-only graph normalization. PyTorch and PyG were unavailable locally.
- Published `data/graphs/rstgcn_v1/` with 17 Parquet tables and three JSON metadata files, totaling 233,408,642 bytes. The release includes 4,735 station nodes, 18,672 directed connectivity edges from 9,336 original records, 3,892 indexed services and 57,485 candidate run identities. There are 1,124,176 nonterminal updates, 54,314 terminal updates, 720 hourly cutoffs and 43,089 event cutoffs. Hourly graphs peak at 1,375 active run nodes and 33,716 directed edges. The event index peaks at 1,389 active runs. Interaction ranking is deterministic and bounded to 16 unique neighbours after symmetrization.
- Hourly issuance produced 1,871,848 queries and 1,444,685 supervised queries covering 659,039 unique target visits. Updated-run event issuance produced 2,513,012 queries and 2,015,574 supervised queries covering 735,193 unique visits. Query counts include repeated forecasts within splits. Both original labels, the departure validity mask and the separate false independent mask reconcile to Task 3. Strict historical eligibility remains zero.
- Preserved all 1,540,923 valid actual-hour station-horizon targets and 1,542,449 scheduled-hour sensitivity targets. The actual-hour hierarchy has 649,804 complete, 188,225 partial and 702,894 unmatched groups. Only the complete mask qualifies for direct full-station consistency. The matched-subset statistic remains separate supervision metadata. Stage and publication tests verified the same snapshot with every supervision table read blocked.
- An initial two-stage deterministic comparison failed. Persisted labels now have explicit sample-key ordering, and aggregate coverage precision and Parquet write batching are fixed. The next comparison matched, and the loader gate exposed JSON serialization order sensitivity. Reconstructed partitions by their explicit chronological names and added a regression test. The final two stages matched on schemas, counts, logical hashes, split assignments, graph statistics and normalization.
- Both CLI test gates passed all 55 tests. The stages took 31.055 and 32.089 s. Total production time was 77.198 s, with 4,530.34 MiB peak process RSS. The loader measured 1.886 s for the empty and first hourly requests together, 0.029 s for one event request and 0.726 s for four history snapshots. Independent read-back checked published hashes and schemas, input pinning, cutoff queries, and history masks. Git HEAD remained at the original Task 4 baseline, with graph outputs ignored and no files staged. [Production validation](reports/data_audit/graph_construction_report.md) · [Published manifest](data/graphs/rstgcn_v1/graph_manifest.json)

PowerShell commands executed from `C:\DH-STGN`

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/build_graphs.py
git --no-optional-locks diff --check
git --no-optional-locks status --short --branch
git --no-optional-locks diff --cached --name-only
git check-ignore -v --no-index 'data/graphs/rstgcn_v1/graph_manifest.json'
git rev-parse HEAD
```

An inline here-string piped to `& '.\.venv\Scripts\python.exe' -X utf8 -B -` independently compared manifests, file hashes, Parquet metadata, normalized snapshot arrays, and station targets. A guarded read rejected all supervision paths during input snapshot and history retrieval.

## Task 5 · Independent end-to-end validation and freeze · 2026-12-11

- The user accepted Tasks 1–4 and authorized read-only validation of their production artifacts. Added `scripts/validate_data_layer.py`, `tests/test_data_layer_validation.py` and the independent `src/validation/` validators. Published the final validation and model input contracts in Markdown and JSON, `reports/data_audit/learning_phase_handoff.md` and `configs/data_layer_release.json`. At validation, the freeze status was `validated_pending_user_acceptance`. The Git commit reference was `e9d39e01e375629b1c72766e8aee1da9e735f0fe`. The status record included uncommitted Task 4/5 files. Git staging was empty at validation.
- All 55 existing tests passed before independent validation. The final suite passed 63 tests. The audit reports 15 mandatory passes, zero failures, three deferred checks and three known limitations. Independently verified the five raw hashes, all 35 production Parquet file and logical fingerprints, counts, schemas, metadata/configuration pins and diagram. Final checks found the same hashes. Reconciled all 1,282,325 original visits and 2,564,650 arrival/departure values through source lineage. The candidate target split remains 579,195 train, 49,962 validation and 145,878 test. No supervised visit straddles partitions.
- Replayed all 720 hourly graph counts, 43,089 event index rows, and 1,124,176 persisted causal run states. Independently sampled 23 complete hourly snapshots and 23 complete event-driven snapshots across all partitions. Recomputed the entire historical station-hour and calendar populations, 20 train feature samples and 60 station feature samples. Training-only counts and moments matched 100 fitted Task 3 field definitions and 28 fitted graph fields. Perturbing 800 future arrival rows and 128 future membership rows left earlier graph inputs and queries unchanged. The public input loader also reconstructed snapshots and history while supervision reads were blocked.
- Full-population validation matched 1,444,685 supervised hourly forecasts and 2,015,574 supervised event-driven forecasts. The families share 659,039 target visits and cover 735,193 unique visits in union. Mean repeats are 2.19 hourly and 2.74 event-driven per unique target. Full, partial and unmatched actual-hour hierarchy counts are 649,804, 188,225 and 702,894. Complete groups span 404,180 unique station-hours, including 108,789 multi-visit hours. All hierarchy masks and integer sums were independently reconciled. No final query weighting policy was selected.
- The model input contract records 96 float32 train fields and 101 float32 station fields with separate categorical int32 indices, presence and relation masks. The three-snapshot NumPy batch verified typed source/destination offsets and no cross-snapshot edges. Median/P95 timings in ms were 339.231/409.148 for a new loader, 12.023/60.085 warm hourly, 11.942/15.015 event-driven and 2.645/3.034 for a three-snapshot batch. The audit took 62.481 s with 5.08 GiB peak process RSS. These are local data-loading measurements and do not estimate neural training memory.
- Strict historical availability is zero and departure provenance remains unavailable. The deferred checks concern the CPU PyTorch/PyG adapter, baseline protocol parity, and Learning-phase architecture and uncertainty settings. The original architecture, both reported delay labels and four heads remain the basis for later work. [Final data audit](reports/data_audit/final_data_layer_validation.md) · [Model input contract](reports/data_audit/model_input_contract.md) · [Freeze manifest](configs/data_layer_release.json)

PowerShell commands executed from `C:\DH-STGN`

```powershell
git --no-optional-locks status --short --branch
git rev-parse HEAD
& '.\.venv\Scripts\python.exe' -B -m pip check
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider
& '.\.venv\Scripts\python.exe' -B scripts/validate_data_layer.py
git --no-optional-locks diff --check
git --no-optional-locks diff --cached --name-only
```

Before the integrated run, inline commands using `& '.\.venv\Scripts\python.exe' -X utf8 -B -` exercised the independent integrity, source and graph/target reconciliations. After the integrated run, the same inline Python entry point verified the freeze's pinned hashes and collected the split and coverage summaries. No production data or normalization file was rewritten.

## Administrative release acceptance · 2026-12-11

- The user formally accepted Task 5 and the completed Data & Preparation Layer on 11 December 2026 (Asia/Kolkata). Updated `configs/data_layer_release.json` to `accepted_and_frozen` and recorded the user acceptance and date. Updated `PROJECT_CONTEXT.md`, `DEVELOPMENT_PLAN.md` and this log. The pinned Task 5 reports and Learning handoff document the validation-time state.
- RSTGCN September 2024 remains the sole approved dataset. The approved architecture, all four prediction heads, and all finalized application deliverables govern subsequent work. Strict historical forecasting eligibility remains zero. Independent departure provenance and identifiable physical dwell residuals remain unavailable. Timetable, run activity and interaction estimates retain their conditional interpretation.
- Read-only verification before and after acceptance matched physical and logical fingerprints for all 35 production Parquet tables, hashes for the five raw files, and pins for upstream manifests, metadata, production configurations, the architecture diagram and all five validation reports. The manifest diff contains only the release status and acceptance record. Git HEAD advanced independently to `a9c7782b48debee05b150a542f694d6d7f06bf2d` during finalization. The Task 5 validation commit reference was preserved, and the acceptance edits are unstaged.

Hash verification ran as an inline PowerShell here-string piped to `& '.\.venv\Scripts\python.exe' -X utf8 -B -` using `Release.verify(logical=True)` and `sha`. Read-only Git checks used `git --no-optional-locks status --short --branch`, `git rev-parse HEAD`, `git --no-optional-locks ls-files --stage -z` and `git --no-optional-locks diff --check`.

## Task 5 handoff at release acceptance

The Data & Preparation Layer is accepted and frozen. Await the separately approved mathematical design and implementation prompt before beginning Learning & Prediction. The three deferred checks cover the CPU PyTorch/PyG adapter, baseline protocol parity, and Learning-phase architecture and uncertainty settings.

### Frozen release constraints

Tasks 1–5 are accepted. Once Learning & Prediction is separately authorized, use the frozen release manifest, exact model input contract and separate supervision APIs. Keep the RSTGCN-only dataset, six-hour cutoff-local policy, full-cohort consistency mask, separate reported departure provenance and all four prediction heads. [Release manifest](configs/data_layer_release.json) · [Learning-phase handoff](reports/data_audit/learning_phase_handoff.md)

## Task 6 · CPU PyTorch/PyG input compatibility · accepted and complete · 2026-12-11

- The user formally accepted Task 6 on 11 December 2026 (Asia/Kolkata) after reviewing the CPU compatibility report, tensor input contract and progress log. Recorded acceptance in `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- Completed the authorized Task 6 interface and reached its review gate. The work began on clean `main` at `e8380fc7dcc9afcbf0e5f5fa0825f5ef8975983d`. The accepted release remains `dhstgn-data-rstgcn-v1` and stays frozen for the RSTGCN September 2024 benchmark.
- Added `src/learning/data/` modules for exact graph tensors, separate train, station and hierarchical supervision, identity-based temporal history, PyG batching and device transfer. Added `configs/learning_cpu.yaml`, both `requirements-learning*.txt` files, `scripts/validate_learning_environment.py`, `tests/test_learning_adapter.py` and the four reports under `reports/learning/`. Recorded Task 6 state in `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- Verified Windows `.venv` Python 3.12.2, PyTorch 2.15.0+cpu, PyG 2.8.1 and pip 26.3. PyTorch defaulted to 12 CPU threads. The diagnostic entry used four CPU threads, zero data-loader workers and batches of one or two. CPU device transfers and unavailable-CUDA errors passed.
- Reconciled 13 real snapshots across all chronological splits. Graph tensors had train width 96, station width 101 and relation widths 5/5/12/5/12/12. Source and destination offsets, stable identities, parallel visit preservation, exact target references and cross-sample isolation passed. The four history branches retained candidate-run presence and elapsed offsets, including an irregular event sequence.
- Synthetic and bounded real training HGTConv forward/backward checks passed with finite values and gradients. Masked real gathers selected 3,037 train arrivals and 4,560 station targets across both views. Median real forward and backward times were 28.847 and 32.422 ms. Peak diagnostic process RSS was 3,084.8 MiB, with 3,448,340 numerical graph tensor bytes at training minute 11,580.
- The original 63 tests passed before implementation. The final suite passed 95 tests, including 32 for Task 6. An earlier repeat stopped at the fixture guard when available RAM fell below 2 GiB. Available memory recovered to 3,346 MiB and the final run passed with the learning tests first. `pip check` passed before and after. Verified the before and after SHA-256 of the accepted release manifest and all 35 physical and logical Parquet fingerprints, the architecture, five raw files and every metadata and report pin. No dependencies were installed, and no dataset rebuild, model training, commit or push occurred.

```powershell
git --no-optional-locks status --short --branch
git rev-parse HEAD
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_learning_adapter.py
.\.venv\Scripts\python.exe scripts/validate_learning_environment.py --output reports/learning/task6_environment_report.json
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_learning_adapter.py tests/test_data_layer_validation.py tests/test_dataset_audit.py tests/test_feature_engineering.py tests/test_graph_construction.py tests/test_preprocessing.py
git diff --check
```

Before implementation, an inline Python check called `Release.verify(logical=True)` and compared its inventory against all accepted freeze pins. The Task 6 validation script repeated the same checks. The freeze manifest SHA-256 matched `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`. The architecture SHA-256 matched `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`.

The benchmark remains retrospective and strict historical forecasting eligibility is zero. Independent departure provenance and identifiable physical dwell residuals are unavailable. Repeated forecasts are correlated. Timetable, run state and interactions remain conditional, and direct full-station consistency requires complete membership. The approved architecture, four prediction heads and Passenger and Admin application deliverables remain in force. [Validation report](reports/learning/task6_environment_report.md) · [Tensor contract](reports/learning/tensor_input_contract.md)

The bounded CPU benchmark measured supervision retrieval, validation and tensor conversion at 600.119 ms median and 645.818 ms p95 across five repetitions. The compatibility check passed. The retrieval latency may limit future training throughput. [CPU benchmark](reports/learning/task6_environment_report.md#cpu-timing-and-memory)

For acceptance, `& '.\.venv\Scripts\python.exe' -X utf8 -B -` ran an inline read-only check using `Release.verify(logical=True)`. The physical and logical fingerprints of all 35 Parquet tables matched the accepted inventory. The freeze manifest remained `accepted_and_frozen` and its recorded SHA-256 matched. The architecture, five raw files, upstream manifests, configuration, metadata and pinned validation reports also matched. `.\.venv\Scripts\python.exe -m pip check` reported no broken requirements. `git --no-optional-locks diff --check` passed. The test and HGTConv results above are from the reviewed Task 6 runs.

At Task 6 acceptance, department CUDA validation, baseline protocol parity and production mathematical design were pending.

## Task 7 · Learning & Prediction mathematical design · complete and awaiting review · 2026-12-11

- The user authorized the design and initial experimental hyperparameters. Tasks 1–6 remain accepted. Task 7 is ready for review, with the proposed settings recorded separately from the approved architecture and frozen September 2024 data.
- Created `reports/learning/mathematical_design.md`, `mathematical_design.json`, `model_tensor_shapes.md`, `experimental_protocol.md`, `complexity_and_feasibility.md` and `unified_dwell_specification.md`. Added `configs/model_design.yaml`, `configs/training_initial.yaml` and the standalone `scripts/validate_mathematical_design.py`. Updated this log, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- The initial design uses frozen widths 96 and 101, latent width 128, six sparse relations and separate 12/7/3/8-position recent/daily/weekly/event windows. The proposed model counts 2,171,943 trainable parameters on RSTGCN. A verified future adaptive dwell mode would add 8,516 parameters. Synthetic dwell checks produced departures of 23, 17 and 20 minutes for the increased, reduced and unchanged cases, with rollover, signed deviation, missingness and gradient gates verified.
- All 720 hourly anchors and 43,089 indexed event clocks were inspected. Candidate-run identity coverage on all hourly anchors and bounded event samples confirms sparse daily evidence. No current run can have a weekly presence because the largest frozen activity span is 4,901 minutes. Weekly station evidence is available but limited. At reference train minute 11,580 the history union is 9,247 runs, and the regular dense temporal forward estimate is 30.46B MAC per graph. Supervision retrieval remains a potential training bottleneck at 600.119 ms median and 645.818 ms p95 from Task 6.
- The mathematical checks passed for shapes and vocabularies, sparse attention, causality and masks, finite rounded/continuous probability math and gradients, severe thresholding, complete-cohort aggregation, and the unified dwell and uncertainty identities. Existing tests passed preflight (95 in 14.92 s) and at the review gate (95 in 16.27 s). The same dependency deprecation warning appeared in both runs. `pip check` found no broken requirements. Python 3.12.2, PyTorch 2.15.0+cpu and PyG 2.8.1 were confirmed.
- `Release.verify(logical=True)` matched the frozen physical and logical fingerprints for 35 tables, hashes for five raw files, the diagram and all pinned metadata and reports before and after design work. The frozen manifest remains `accepted_and_frozen` with SHA-256 `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`. The architecture SHA-256 is `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`. No production neural modules, training runs, external datasets, dependency installations, commits or pushes were introduced.

```powershell
git --no-optional-locks status --short --branch
git rev-parse HEAD
.\.venv\Scripts\python.exe -B -c "import sys,torch,torch_geometric; print(sys.version.split()[0], torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_learning_adapter.py tests/test_data_layer_validation.py tests/test_dataset_audit.py tests/test_feature_engineering.py tests/test_graph_construction.py tests/test_preprocessing.py
.\.venv\Scripts\python.exe -X utf8 -B scripts/validate_mathematical_design.py --output reports/learning/mathematical_design.json
.\.venv\Scripts\python.exe -B -m pip check
git --no-optional-locks diff --check
```

Preflight also ran an inline read-only `Release.verify(logical=True)` plus freeze-pin comparison through `.\.venv\Scripts\python.exe -X utf8 -B -`. The standalone script repeated the integrity checks at the review gate.

Independent physical dwell supervision is unavailable, the data remains retrospective, repeated forecasts are correlated and graph relations remain conditional proxies. Weekly support, distribution suitability, residual correlation and realized cohort selection limit interpretation. Baseline parity, department CUDA, full training memory/runtime, novelty and predictive superiority remain unresolved. Await Task 7 review and separate authorization for Task 8 production input representation and SHGT. [Review report](reports/learning/complexity_and_feasibility.md) · [Task 7 mathematical design](reports/learning/mathematical_design.md)

## Task 7 final review refinements · 2026-12-12

- Recorded the review refinements in `reports/learning/mathematical_design.md`, `reports/learning/experimental_protocol.md`, `reports/learning/complexity_and_feasibility.md` and this log. The approved architecture, heads, dwell mechanism, dataset, initial width and attention settings, and Passenger and Admin deliverables remain in force.
- Specified bounded same-run history gathering and equivalent skipping of all-masked temporal branches by sample and node type. Weekly train work is skipped while available weekly station history remains trainable. The recent window stays at 12 positions with 15 as a sensitivity experiment.
- Recorded 772 training graph executions and 193 optimizer updates per complete epoch, 38,600 graph executions per complete 50-epoch seed and 115,800 across three seeds. Documented the seven-stage future GPU profiling procedure and distinguished planning estimates from Task 6 diagnostic measurements and pending full-model measurements. Supervision retrieval remains a potential bottleneck.
- Specified per-graph backward with globally normalized update coefficients, extreme-parameter likelihood gradient checks, reported-scale train scoring and separate latent summaries. Added hierarchy diagnostics for per-horizon loss and gradients, complete-cohort coverage, singleton versus multi-train results, individual tasks with and without regularization, and realized cohort selection.

```powershell
git --no-optional-locks status --short --branch
git rev-parse HEAD
.\.venv\Scripts\python.exe -X utf8 -B scripts/validate_mathematical_design.py
git --no-optional-locks diff --check
```

The standalone validator passed dimensions, numerical checks and the frozen physical and logical fingerprints for all 35 tables, including checks against raw file, architecture, metadata and report pins. An inline PyTorch fixture passed via `.\.venv\Scripts\python.exe -X utf8 -B -`. It verified the workload counts, 12/15 recent-window specification, full versus bounded same-run gathers, masked weekly train output with available station history, and equality of separate backward passes with the globally normalized update for empty-cutoff and short-update cases.

The refinements were ready for formal acceptance at the close of this review. Full-model runtime and memory, department CUDA, baseline parity and the stated scientific limitations remain open. [Feasibility and review report](reports/learning/complexity_and_feasibility.md)

## Task 7 formal acceptance · 2026-12-12

- The user formally accepted Task 7, Complete Mathematical Design, Architectural Specification and Feasibility Validation, on 12 December 2026 (Asia/Kolkata). Recorded the acceptance in `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`. Tasks 1–7 are accepted and complete.
- Acceptance covers type-specific inputs and embeddings, edge-aware SHGT, multiscale GD-TCN and irregular event encoding, adaptive spatial-temporal and bidirectional hierarchical fusion, the four probabilistic prediction heads, permanent unified dwell-time and departure-delay estimation, probability-aware hierarchical consistency, globally normalized training objectives, the experimental, evaluation and feasibility protocols and all final review refinements.
- The approved initial design estimates are **2,171,943 trainable parameters** in RSTGCN reported-delay mode and **2,180,459** in future adaptive dwell mode. Both remain estimates pending verification against the production model.
- The accepted specifications and initial configurations constitute the authoritative implementation contract. This dated record establishes acceptance of the reviewed artifacts. Any necessary scientific or architectural change requires separate review before implementation. [Mathematical design](reports/learning/mathematical_design.md) · [Model configuration](configs/model_design.yaml) · [Training configuration](configs/training_initial.yaml)
- Independent physical dwell supervision remains unavailable. Strict historical forecasting validity remains unverified, weekly evidence is limited to station history, and baseline parity, full-model runtime, training memory and department CUDA compatibility remain unverified. The other scientific and engineering limitations in the review evidence continue to apply. [Feasibility and review evidence](reports/learning/complexity_and_feasibility.md)

Acceptance integrity verification used `.\.venv\Scripts\python.exe -X utf8 -B -` with an inline `Release.verify(logical=True)` check and comparisons to every accepted freeze pin. All 35 physical and logical Parquet fingerprints, five raw files, upstream metadata, configurations and pinned validation reports matched. The release remains `accepted_and_frozen` with manifest SHA-256 `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`. The approved architecture SHA-256 matched `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`.

Git inspection used `git --no-optional-locks status --short --branch --untracked-files=all`, `git rev-parse HEAD`, `git --no-optional-locks diff --cached --name-only` and `git --no-optional-locks diff --check`. During the acceptance step, `main` advanced independently from `e8380fc` to `54205078e234a6ad22a6bd94a3f6e70afb020f3d`, which includes the previously untracked work. The final working tree has only the three unstaged acceptance documents.

At Task 7 acceptance, separate authorization was required for Task 8 production input representation and SHGT.

## Task 8 · Production input representation and SHGT implementation review · 2026-12-12

- Started on `main` at `54205078e234a6ad22a6bd94a3f6e70afb020f3d`, with the three existing Task 7 acceptance documentation edits unstaged. The user resolved the §4 dropout discrepancy before implementation. Both current and historical projection use affine → GELU → LayerNorm → presence mask with shared parameters. SHGT retains its specified 0.1 dropout.
- Added `src/learning/models/input_representation.py`, `edge_encoder.py`, `shgt.py` and `spatial_encoder.py`, `tests/test_spatial_encoder.py` and `scripts/profile_spatial_encoder.py`. Added the Task 8 Markdown and JSON review reports under `reports/learning/` and updated the three project status documents.
- Reconciled 344,632 input and edge encoding parameters and 841,264 SHGT parameters, for 1,185,896 total. Both sparse layers matched independent FP32 reference weights and messages. The final run passed 113 tests in 39.93 s with one existing TorchScript deprecation warning. `pip check` found no broken requirements.
- Five real context and training graphs passed inference and disposable backward checks. Training minute 11,880 retained parallel visits 18,554 and 18,556. The independent real two-graph evaluation batch matched separate forwards. At minute 11,580, median inference was 242.972 ms and backward alone was 518.728 ms, with a 1,745.6 MiB measured process peak and 2.83B estimated scoped forward MACs.
- The pre-implementation full suite reached the existing 2 GiB RAM guard at 980,029,440 bytes available. The initial multi-cutoff profile stopped at 1,960,116,224 bytes before minute 6. Fresh per-cutoff processes retained the guard and completed the cases, and the final full suite passed. The batch-only profile needed explicit evaluation mode for equivalent dropout behavior and passed after correction.

```powershell
git --no-optional-locks status --short --branch
git rev-parse HEAD
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_spatial_encoder.py
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_spatial_encoder.py --repeats 5 --output reports/learning/task8_spatial_encoder_report.json
# Repeated for 11580, 11880, 14821 and 6 in separate processes with distinct output paths.
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_spatial_encoder.py --cutoff $task8Cutoff --repeats 5 --output $task8Out
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_spatial_encoder.py --batch-only --repeats 5 --output (Join-Path $task8Dir 'batch.json')
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_learning_adapter.py tests/test_spatial_encoder.py tests/test_data_layer_validation.py tests/test_dataset_audit.py tests/test_feature_engineering.py tests/test_graph_construction.py tests/test_preprocessing.py
.\.venv\Scripts\python.exe -B -m pip check
git --no-optional-locks diff --check
```

The preflight and final inline integrity checks ran through `.\.venv\Scripts\python.exe -X utf8 -B -` using `scripts.validate_mathematical_design.frozen_integrity()`. All 35 physical and logical fingerprints, five raw files, the approved diagram and all pinned metadata and reports matched. The accepted Task 7 specifications and initial configurations were preserved. The project remains on the September 2024 retrospective benchmark. Full-model profiling, CUDA and other recorded limitations remain open. [Task 8 review report](reports/learning/task8_spatial_encoder_report.md)

## Task 8 formal acceptance · 2026-12-12

- The user formally accepted Task 8, Production Input Representation and Sparse Heterogeneous Graph Transformer, on 12 December 2026 (Asia/Kolkata) after reviewing the report and machine-readable evidence. Tasks 1–8 are accepted and complete. This entry records the acceptance in `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`. [Task 8 review report](reports/learning/task8_spatial_encoder_report.md) · [Validation evidence](reports/learning/task8_spatial_encoder_report.json)
- The verified counts are **344,632** parameters for input and edge encoding, **841,264** for two-layer SHGT and **1,185,896** total trainable production parameters. All counts exactly match the accepted Task 7 estimates.
- All **113 automated tests** passed, including **18 new Task 8 tests**. Both SHGT layers matched the independent FP32 mathematical reference. All five real frozen graph smoke tests, the independent two-graph batching check and all frozen release integrity checks passed during implementation validation.
- The reference graph had **6,076 nodes and 33,716 directed edge instances**. Median inference was **242.972 ms**, median autograd forward was **350.599 ms** and median backward alone was **518.728 ms**. Peak measured process working set was **1,745.6 MiB**.
- The accepted Task 7 mathematical design remains the authoritative implementation contract. The shared projection for current and historical inputs is **affine → GELU → LayerNorm → presence mask**. The input projection has no dropout. Dropout remains authorized only at explicitly approved locations, including the two SHGT residual branches. [Mathematical design](reports/learning/mathematical_design.md)
- The CPU profile remains preliminary and scoped to the spatial encoder. Supervision retrieval overhead remains a potential bottleneck. Independent physical dwell supervision remains unavailable. Strict historical forecasting validity, baseline parity, department CUDA compatibility and full-model training feasibility remain unverified. [Feasibility report](reports/learning/complexity_and_feasibility.md)

Acceptance verification used `.\.venv\Scripts\python.exe -X utf8 -B -` with an inline `Release.verify(logical=True)` check against every accepted freeze pin. All 35 physical and logical Parquet fingerprints, five raw files, the approved architecture, configurations, metadata and pinned reports matched. The release remains `accepted_and_frozen`. `Get-FileHash -Algorithm SHA256 -LiteralPath $paths` also matched before and after for all 20 inspected files, including the Task 8 code and evidence and the accepted Task 7 specifications and configurations.

Git verification used `git --no-optional-locks status --short --branch --untracked-files=all`, `git rev-parse HEAD`, `git --no-optional-locks diff --cached --name-only` and `git --no-optional-locks diff --check`. The three status documents are unstaged on `main` at `5420507`. The eight existing Task 8 files remain untracked and the index is empty.

Await separate Task 9 authorization for production GD-TCN.

## Task 9 · Production temporal encoder implementation review · 2026-12-12

- Implemented strictly earlier recent, daily, weekly and event histories, shared historical input projection, three gated dilated branches, the irregular elapsed-time recurrence and masked adaptive branch weighting. Added `src/learning/models/temporal_history.py`, `gd_tcn.py`, `event_temporal_encoder.py` and `temporal_encoder.py`. Extended the existing cutoff-local input path in `src/graph_construction/graph_loader.py` and `dynamic_graph.py` with a node-only snapshot interface. The accepted Task 7 design and the Task 8 input projection govern the implementation.
- Added `tests/test_temporal_encoder.py`, `scripts/profile_temporal_encoder.py` and the Task 9 Markdown and JSON review reports. Updated `PROJECT_CONTEXT.md`, `DEVELOPMENT_PLAN.md` and this log. The starting Git commit was `54205078e234a6ad22a6bd94a3f6e70afb020f3d` on `main`, with the three status documents already unstaged and eight existing Task 8 paths untracked.
- Reconciled 592,896 regular, 66,432 event and 516 branch-scoring parameters. The 659,844 new parameters bring the unique Tasks 8–9 total to 1,845,740, counting the shared projection once. The six gated layers and irregular recurrence matched independent FP32 references. Equivalence checks covered masked row compaction, gradients and controlled dropout.
- All 129 tests passed in 33.63 seconds, including all 18 Task 8 tests and 16 Task 9 tests. Full frozen forward/backward checks passed at minutes 0, 26 and 11,580. The independent real batch of minutes 0 and 26 matched separate execution. The reference graph had 1,341 runs and 4,735 stations, 106 services with multiple active runs, no available weekly train rows, and 4,735 available weekly station rows.
- Reference temporal inference took 2,692.519 ms median, autograd forward took 2,585.756 ms and backward alone took 5,798.648 ms. Peak process working set was 2,629.3 MiB. The original 2 GiB guard was retained before graph profiling. Forward and backward profiles ran in separate processes, and the dense comparison used 192 runs and 192 stations after the initial full comparison was guarded. [Review report](reports/learning/task9_temporal_encoder_report.md) · [Validation evidence](reports/learning/task9_temporal_encoder_report.json)

Validation commands used the existing Windows environment. The cutoff, stage and output values in the profile command were supplied for each run.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests/test_temporal_encoder.py
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_temporal_encoder.py --cutoff $cutoff --part $part --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_temporal_encoder.py --batch --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B -m pip check
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -Algorithm SHA256 -LiteralPath $task9PinnedPaths
git --no-optional-locks status --short --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

The forward and backward stages covered `0`, `26` and `11580`. The optimization stage covered `11580`. The integrated suite included one PyTorch deprecation warning. Dependency integrity and all 35 frozen physical and logical fingerprints, the five raw hashes, the approved diagram and pinned metadata and validation reports passed. The 20 recorded specification, configuration, architecture and Task 8 file hashes matched before and after. Diagnostic objectives used random initialization. The release remains `accepted_and_frozen`.

Task 9 is complete and awaiting review. Independent dwell supervision, strict historical forecasting validity, station-only weekly evidence, baseline parity, supervision throughput, department CUDA and full-model training feasibility remain open. Begin Task 10 only after separate authorization. All work remains uncommitted.

## Task 9 formal acceptance · 2026-12-12

- The user formally accepted Task 9, Production Gated Dilated Temporal Convolutional Network, on 12 December 2026 (Asia/Kolkata). Tasks 1–9 are accepted and complete. This administrative update covers `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- The accepted scope includes strictly pre-issue history preparation, candidate-run and station alignment, the shared Task 8 input projection, recent, daily and weekly causal GD-TCN branches, irregular elapsed-time event recurrence and masked adaptive temporal branch fusion. Task 9 adds **659,844 trainable parameters**, bringing Tasks 8–9 to **1,845,740 unique trainable parameters**.
- The review accepted the **129 passing automated tests**, independent FP32 reference agreement, full forward and backward checks at three frozen cutoffs, independent two-graph batching, bounded CPU profiles and equivalent computational optimizations, and frozen integrity evidence. The dense optimization comparison used a subset of 192 runs and 192 stations. [Task 9 review report](reports/learning/task9_temporal_encoder_report.md) · [Validation evidence](reports/learning/task9_temporal_encoder_report.json)
- Weekly evidence remains limited to stations. Full-model training feasibility, department CUDA compatibility, baseline parity, supervision throughput and strict historical forecasting validity remain unverified. Independent physical dwell supervision remains unavailable. The accepted Task 7 design, sole RSTGCN dataset, finalized architecture, four prediction heads, permanent unified dwell mechanism and Passenger and Admin Panel deliverables continue to govern the project.

Acceptance verification matched all 35 frozen production Parquet physical and logical fingerprints, five raw file hashes, the approved architecture, and pinned configurations, metadata and validation reports. The release remains `accepted_and_frozen`. Before-and-after SHA-256 hashes matched for all 45 checked files, including the Task 8 and Task 9 implementations, the graph loader changes, validation scripts, tests, review evidence, the Task 7 specifications and configurations.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $acceptancePaths
.\.venv\Scripts\python.exe -X utf8 -B -m pip check
git --no-optional-locks status --porcelain=v1 --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

`pip check` found no broken requirements and `git diff --check` passed. Git remains at `54205078e234a6ad22a6bd94a3f6e70afb020f3d` on `main`, with five tracked files modified and unstaged, 16 untracked files and an empty index. Only the three status documents were edited during acceptance.

Task 10, Adaptive Spatial-Temporal Fusion, requires separate authorization.

## Task 10 · Production adaptive spatial-temporal fusion · 2026-12-12

- Verified the acceptance records for Tasks 1–9 and matched the fusion equations, dimensions and parameter counts to Section 4 of the accepted Task 7 design. Started on `main` at `33f30eff23387c5835bddf7e4dd5d93f548785f4` with a clean working tree.
- Added `src/learning/models/spatial_temporal_fusion.py`, `tests/test_spatial_temporal_fusion.py`, `scripts/profile_spatial_temporal_fusion.py` and the Task 10 Markdown and JSON review reports. Added projected-input methods to `spatial_encoder.py` and `temporal_encoder.py` so the integrated path computes the current projection once. The original encoder entry points and temporal fallback were verified through regression and integration checks. Updated this log, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- Reconciled **33,152** train and **33,152** station parameters for **66,304** new and **1,912,044** cumulative unique trainable parameters. Independent FP32 mathematical references passed. All **140 tests** passed in 31.64 seconds, including 11 Task 10 tests and all 129 earlier tests, with one existing TorchScript deprecation warning.
- Full frozen forward and backward checks passed at minutes **0**, **26**, **11,580** and **11,880**, and the independent batch at minutes 0 and 26 matched separate execution. Both training cutoffs produced finite nonzero gradients in all exercised shared-input, spatial edge, SHGT, temporal and fusion parameter tensors. The early cutoff exercised the exact no-history fallback.
- Reference minute 11,580 median CPU times were 8.124 ms fusion-only inference, 7.181 ms fusion-only autograd forward, 11.481 ms fusion-only backward, 1,447.149 ms integrated inference, 1,518.934 ms integrated autograd forward and 3,284.980 ms integrated backward. The highest process working set across the runs was 3,143.0 MiB. The 2 GiB pre-load guard remained active and all required full-size checks and the independent batch completed. [Task 10 report](reports/learning/task10_spatial_temporal_fusion_report.md) · [Validation evidence](reports/learning/task10_spatial_temporal_fusion_report.json)

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests/test_spatial_temporal_fusion.py
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_spatial_temporal_fusion.py --cutoff $cutoff --phase $phase --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_spatial_temporal_fusion.py --cutoff $cutoff --phase backward --repeats 1 --output $output
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_spatial_temporal_fusion.py --batch --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
.\.venv\Scripts\python.exe -X utf8 -B -m pip check
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $acceptancePaths
git --no-optional-locks status --short --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

Preflight and final verification matched the 35 physical and logical table fingerprints, five raw hashes, architecture and pinned artifacts. SHA-256 checks preserved the Task 7 specifications and accepted review evidence. The only changed hashes among the 57 starting files checked were the two encoder files with additive integration entry points. Dependency integrity and the Git whitespace check passed. The runs used diagnostic objectives in the existing CPU environment.

Task 10 is complete and awaiting review. Full-model training memory, runtime, department CUDA, baseline parity, supervision throughput and the established data limitations remain open. Task 11, Adaptive Bidirectional Hierarchical Fusion, requires separate authorization.

## Task 10 formal acceptance · 2026-12-12

- The user formally accepted Task 10, Production Adaptive Spatial-Temporal Fusion, on 12 December 2026 (Asia/Kolkata). Tasks 1–10 are accepted and complete. The administrative edits cover `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- The accepted parameter counts are **66,304** trainable parameters for Task 10 and **1,912,044** cumulative unique parameters for Tasks 8–10, in exact agreement with the Task 7 inventory. The integrated encoder uses one shared current-input projection per forward pass.
- The accepted validation evidence records **140 passing automated tests**, including 11 new Task 10 tests, and independent FP32 reference agreement. Full integrated forward and backward diagnostics passed at frozen minutes **0**, **26**, **11,580** and **11,880**. Independent two-graph evaluation batching passed at minutes **0** and **26**. Both hourly training cutoffs produced finite, nonzero gradients through the shared input projection, spatial encoder, temporal encoder and fusion. [Task 10 report](reports/learning/task10_spatial_temporal_fusion_report.md) · [Validation evidence](reports/learning/task10_spatial_temporal_fusion_report.json)
- At reference minute 11,580, integrated median inference was **1,447.149 ms**, median autograd forward was **1,518.934 ms** and median backward was **3,284.980 ms**. The maximum measured process working set was **3,143.0 MiB**. These are bounded evaluation-mode diagnostics with a synthetic objective. Actual training throughput and memory remain unverified.
- Full-model runtime, training memory, department CUDA compatibility, baseline parity and supervision throughput remain open. Existing scientific limitations continue to apply, including station-only weekly evidence, unverified strict historical forecasting validity, unavailable independent physical dwell supervision and departure provenance, repeated forecast correlation and conditional graph relationships.

The frozen-release checks before and after acceptance matched all 35 physical and logical production table fingerprints, five raw input hashes, the approved architecture and pinned configurations, metadata and validation reports. Before-and-after SHA-256 hashes matched for all 60 checked files, including the accepted Task 10 implementation and reports and the Task 7 specifications. The implementation review reports remain historical evidence. This dated entry records the formal acceptance.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $task10AcceptancePaths
git --no-optional-locks status --porcelain=v1 --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

`git diff --check` passed. Git remained on `main` at `33f30eff23387c5835bddf7e4dd5d93f548785f4` with five modified tracked files, five untracked files and an empty index. Task 11, Adaptive Bidirectional Hierarchical Fusion, requires separate authorization.

## Task 11 · Production adaptive bidirectional hierarchical fusion · 2026-12-12

- Verified the formal acceptance records for Tasks 1–10 and matched the hierarchy equations, relation inventory and parameter total to the accepted Task 7 design. Started on `main` at `33f30eff23387c5835bddf7e4dd5d93f548785f4` with five tracked Task 10 paths modified and five Task 10 paths untracked.
- Added `src/learning/models/hierarchical_fusion.py`, `tests/test_hierarchical_fusion.py`, `scripts/profile_hierarchical_fusion.py` and the Task 11 Markdown and JSON reports. Added optional encoded-edge arguments to `spatial_encoder.py` and `spatial_temporal_fusion.py` so SHGT and hierarchy reuse the same edge encoding. Updated this log, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- Reconciled **86,466** trainable parameters per direction, **172,932** for Task 11 and **2,084,976** cumulative unique parameters. Each update reads the original Task 10 rows, preserves parallel visits and jointly normalizes incoming observed and scheduled instances. The independent FP32 reference and A6–A8 directional interface tests passed. The full suite passed **157 tests in 37.13 seconds**, including 17 Task 11 tests and all 140 previous tests, with one existing TorchScript deprecation warning.
- Full frozen forward and backward checks passed at minutes **0**, **26**, **11,580** and **11,880**, and independent batching at 0 and 26 matched separate inference. Reference coverage was **1,307 of 4,735 stations** bottom-up and **1,341 of 1,341 trains** top-down, with a maximum attention sum error of **2.38e-7**. Visits **18,554** and **18,556** remained separate edge rows at minute 11,880. Both training cutoffs exercised finite, nonzero gradients in both hierarchy directions and the upstream components, including the shared edge encoder.
- At minute 11,580, median hierarchy-only inference was **29.290 ms**. Integrated median inference, autograd forward and backward were **2,556.793 ms**, **2,572.181 ms** and **5,884.953 ms**. The highest process working set was **2,996.8 MiB** at minute 11,880. Reference estimated hierarchy work was **284,008,064 MACs**. All full-size and batch checks completed under the existing 2 GiB guard. [Task 11 report](reports/learning/task11_hierarchical_fusion_report.md) · [Validation evidence](reports/learning/task11_hierarchical_fusion_report.json)

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests/test_hierarchical_fusion.py
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_hierarchical_fusion.py --cutoff $cutoff --phase $phase --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_hierarchical_fusion.py --batch --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B -m pip check
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $task11InventoryPaths
git --no-optional-locks status --short --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

Preflight and final frozen verification matched all 35 physical and logical production table fingerprints, five raw hashes, the architecture and pinned artifacts. Among 86 protected starting hashes, only the two additive encoder integration changes differed. Task 7 and previous validation evidence matched. Dependency integrity and the Git whitespace check passed. Git advanced independently to `f2c75e3ecb5c9037d23b57d10dd63216bca8b5f8` with the accepted Task 10 work. The final index is empty, and five modified tracked files and five untracked files contain the Task 11 changes.

Task 11 is complete and awaiting review. Full-model runtime and training memory, department CUDA, baseline parity, supervision throughput and existing scientific limitations remain open. Task 12 requires separate authorization.

## Task 11 formal acceptance · 2026-12-12

- The user formally accepted Task 11, Adaptive Bidirectional Hierarchical Fusion, on 12 December 2026 (Asia/Kolkata). Tasks 1–11 are accepted and complete. This administrative update covers `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`.
- The review confirmed exact compliance with the accepted Task 7 equations. It accepted simultaneous bottom-up and top-down updates, joint normalization across eligible incoming relation instances, preserved parallel scheduled occurrences, exact identity fallback for uncovered destinations and shared differentiable input and edge encoding. The additive changes to `spatial_encoder.py` and `spatial_temporal_fusion.py` are accepted with their existing interfaces and behavior preserved.
- The accepted counts are **172,932** new parameters and **2,084,976** cumulative unique parameters. All **157 automated tests** passed, including 17 Task 11 tests. Both independent mathematical references and A6–A8 directional switches passed. Full frozen forward and backward diagnostics passed at minutes **0**, **26**, **11,580** and **11,880**. Both training cutoffs produced finite, nonzero gradients through both directions and the upstream encoders. [Task 11 report](reports/learning/task11_hierarchical_fusion_report.md) · [Validation evidence](reports/learning/task11_hierarchical_fusion_report.json)
- The reference hierarchy cost was **284,008,064 estimated MACs** and the maximum measured process working set was **2,996.8 MiB**. The CPU profile used bounded diagnostic execution and preliminary timing samples. Full-model training feasibility, department CUDA compatibility, baseline protocol parity and supervision throughput remain open.
- Strict historical forecasting validity remains unverified. Independent departure provenance and physical dwell supervision remain unavailable. Weekly evidence remains limited to stations. Repeated forecast correlation and conditional graph relationships remain limitations. Attention and gate summaries describe randomly initialized models. Learned operational importance and causal interpretations remain unestablished.

Frozen-release verification before and after the update matched all 35 physical and logical production table fingerprints, five raw input hashes, the approved architecture and pinned configurations, metadata and validation reports. SHA-256 hashes matched for all 91 protected files checked, including the Task 11 implementation, accepted specifications and prior validation evidence. This entry records the acceptance date while preserving the original review reports.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $task11AcceptancePaths
git --no-optional-locks status --porcelain=v1 --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

`git diff --check` passed. Git remained on `main` at `f2c75e3ecb5c9037d23b57d10dd63216bca8b5f8` with five modified tracked files, five untracked files and an empty index. Task 12 requires separate authorization.

## Task 12 · Forecast queries, four probabilistic heads and unified dwell · 2026-12-12

- Verified formal acceptance of Tasks 1–11 and reconciled the issued-query, observation-model and departure requirements with the accepted Task 7 specifications. Started on `main` at `7be2da8c6d91b969713bfed01dcbf057ed350a02` with a clean working tree.
- Added `forecast_inputs.py`, `query_representation.py`, `delay_distributions.py`, `prediction_heads.py`, `unified_dwell.py` and `dhstgn.py`, two focused test files, `scripts/profile_prediction_heads.py` and the Task 12 Markdown and JSON reports. Updated this log, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`. Previously accepted production code stayed unchanged.
- Reconciled **86,967** new parameters and **2,171,943** unique active parameters. The RSTGCN departure head has no parameters and reuses the arrival distribution. The future conditional dwell increment remains a design count of 8,516. The focused tests checked exact scheduled occurrence alignment, the FP64 likelihood kernels at all eight combinations of parameter extremes, rounded and fractional observation scales, bounded offline reported moments, the unified signed timing identities and supervision isolation.
- All **179 tests** passed in 39.18 seconds, including 22 Task 12 tests and all 157 previous tests. One existing TorchScript deprecation warning was emitted. Full-model forward and backward diagnostics passed at minutes **0**, **26**, **11,580**, **11,880** and **14,821**. The two hourly training cutoffs exercised both query MLPs, the three parameterized heads and the upstream encoders. The training event at 14,821 issued 198 train and zero station forecasts. Parallel visits 18,554 and 18,556 at minute 11,880 remained separate forecasts. Independent real batching at minutes 26 and 11,580 matched separate inference.
- Reference minute 11,580 issued 3,938 train and 14,205 station forecasts. Separate retrieval aligned 3,037 valid arrivals and 2,246 actual-hour station labels. Full-model median inference was 2,633.201 ms, autograd forward was 2,786.645 ms and backward was 5,743.561 ms. Peak process working set was 3,529.0 MiB. All required checks completed under the 2 GiB pre-load guard. [Task 12 report](reports/learning/task12_prediction_heads_report.md) · [Validation evidence](reports/learning/task12_prediction_heads_report.json)

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests/test_delay_distributions.py tests/test_prediction_heads.py
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_prediction_heads.py --cutoff $cutoff --phase $phase --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B scripts/profile_prediction_heads.py --batch --repeats 3 --output $output
.\.venv\Scripts\python.exe -X utf8 -B -m pip check
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $task12InventoryPaths
git --no-optional-locks status --porcelain=v1 --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

Preflight and final frozen verification matched all 35 physical and logical table fingerprints, five raw hashes, architecture and pinned artifacts. All 91 protected starting file hashes matched, including the Task 7 specifications, configurations and previously accepted implementation and evidence. `pip check` and `git diff --check` passed. Git remains on `main` at the starting commit with an empty index. The CPU diagnostics used the existing environment, fixed random initialization and backward evaluations.

The user-approved milestone is to finish model implementation, training and testing before the Pongal 2027 break. Application-layer development is deferred until after Pongal. Task 12 is complete and awaiting review. Task 13, Probability-Aware Hierarchical Consistency Loss and Multi-Task Objectives, requires separate authorization.

## Task 12 formal acceptance · 2026-12-12

- The user formally accepted Task 12, Production Forecast Query Representations, Four Probabilistic Prediction Heads and Permanent Unified Dwell Mechanism, on 12 December 2026 (Asia/Kolkata). Tasks 1–12 are accepted and complete. **100% of the approved active trainable model architecture has been implemented.** The acceptance covers implementation and diagnostic evidence. Training feasibility and predictive accuracy remain unverified.
- The review accepted the train and station query representations, exact scheduled occurrence resolution and preservation of parallel visits, and all four approved prediction heads. Rounded train and fractional station likelihoods use separate observation models and stable FP64 intermediates. Independent numerical references passed at all eight parameter-bound combinations. Likelihood gradients remained finite through the released **4,336-minute** extreme.
- The permanent unified dwell mechanism uses a deterministic zero additional-dwell residual in RSTGCN mode and has zero registered future adaptive dwell parameters. The severe-delay latent boundary is **59.5 minutes**. The accepted inventory is **86,967 new parameters** and **2,171,943 unique active parameters**, in exact agreement with Task 7.
- All **179 tests** passed, including 22 Task 12 tests. Full frozen forward and backward diagnostics passed at minutes **0**, **26**, **11,580**, **11,880** and **14,821**. Independent batch inference equivalence and retrospective supervision isolation passed. Both hourly training cutoffs produced finite, nonzero gradients through the parameterized heads and upstream encoders. Peak measured process working set was **3,529.0 MiB**. All full-size diagnostics completed under the memory guard. [Task 12 report](reports/learning/task12_prediction_heads_report.md) · [Validation evidence](reports/learning/task12_prediction_heads_report.json)
- Full training feasibility, department CUDA compatibility, baseline protocol parity and strict historical forecasting validity remain open. Independent physical dwell and departure provenance remain unavailable. Nominal prediction intervals still require empirical calibration, and candidate ETA and ETD use an unverified relative schedule clock. CPU measurements used random initialization and bounded diagnostic execution. Task 14 must profile history preparation and supervision retrieval as potential throughput bottlenecks and verify GPU compatibility and performance of FP64 likelihood execution. Previously documented limitations continue to apply.

The user approved the following execution plan.

1. Complete Task 12 formal acceptance and its Git checkpoint. Acceptance is recorded and the checkpoint remains pending.
2. Complete Task 13 implementation, validation and formal acceptance after separate authorization.
3. Pause development after Task 13 until departmental GPU access becomes available.
4. Resume Task 14 only after separate user authorization.
5. Complete model training and scientific testing before the Pongal 2027 break, subject to GPU availability and experimental feasibility.
6. Defer Application Layer development until after Pongal.

This administrative update covers `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`. Frozen-release verification before and after the update matched all 35 physical and logical production table fingerprints, five raw hashes, the architecture and pinned configurations, metadata and validation reports. SHA-256 hashes matched for all 103 protected files checked during acceptance, including the Task 12 implementation, accepted specifications and original validation evidence. This includes the 91 starting files verified during Task 12 implementation.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_mathematical_design import frozen_integrity; print(json.dumps(frozen_integrity()))"
Get-FileHash -ErrorAction Stop -Algorithm SHA256 -LiteralPath $task12AcceptancePaths
git --no-optional-locks status --porcelain=v1 --branch --untracked-files=all
git rev-parse HEAD
git --no-optional-locks diff --cached --name-only
git --no-optional-locks diff --check
```

`git diff --check` passed. Git remained on `main` at `7be2da8c6d91b969713bfed01dcbf057ed350a02` with three modified tracked files, 11 untracked files and an empty index. Task 13 requires separate authorization.

## Task 13 · Production multi-task objectives · complete and awaiting review · 2026-12-12

Tasks 1–12 acceptance and the clean `main` checkpoint `1fa8e62e0836a64a3b63a432c15df4e1f86297fa` were verified before implementation. Task 13 adds the exact Task 7 objective in `src/learning/losses/`. Fixed training-only population normalization supports independent graph microbatches, and the active parameter inventory remains 2,171,943. The additive change in `src/learning/data/supervision_adapter.py` retains both frozen target hours for exact retrospective membership validation. Existing model inputs and prediction interfaces are unchanged.

Files added include seven objective files in `src/learning/losses/`, `tests/test_multitask_objectives.py`, the two Task 13 scripts under `scripts/`, and the Markdown and JSON validation reports. The project context and roadmap record the current review gate. [Task 13 report](reports/learning/task13_multitask_objectives_report.md) · [File inventory and validation evidence](reports/learning/task13_multitask_objectives_report.json)

Validation commands used the existing Windows environment. The preparation and execution commands shown for 11,580 were repeated for minutes 0, 26, 11,880 and 14,821. Minute 11,580 additionally ran at epoch 1, and minute 11,880 ran at epoch 6. The profile and validation scripts received temporary output and prepared-file paths outside the frozen release.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/profile_multitask_objectives.py --construct-inventory --inventory "$env:TEMP\dhstgn-task13-inventory.npz" --output "$env:TEMP\dhstgn-task13-inventory.json"
.\.venv\Scripts\python.exe scripts/profile_multitask_objectives.py --cutoff 11580 --prepare-only --prepared "$env:TEMP\dhstgn-task13-11580.pt" --inventory "$env:TEMP\dhstgn-task13-inventory.npz" --output "$env:TEMP\dhstgn-task13-prepare-11580.json"
.\.venv\Scripts\python.exe scripts/profile_multitask_objectives.py --cutoff 11580 --epoch 8 --horizon-gradients --prepared "$env:TEMP\dhstgn-task13-11580.pt" --inventory "$env:TEMP\dhstgn-task13-inventory.npz" --output "$env:TEMP\dhstgn-task13-final-11580-8.json"
$prepared = @(0,26,11580,11880,14821 | ForEach-Object { '--prepared'; "$env:TEMP\dhstgn-task13-$_.pt" })
.\.venv\Scripts\python.exe scripts/validate_multitask_objectives.py --inventory "$env:TEMP\dhstgn-task13-inventory.npz" --output "$env:TEMP\dhstgn-task13-coverage.json" @prepared
.\.venv\Scripts\python.exe -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
git diff --check
git status --short --branch -uall
```

All 204 tests passed, including 25 new cases. Independent reference, gradient-routing, exact lookup, coverage and accumulation checks passed. The guarded execution confirmed full-model backward at five unique frozen minutes with hierarchy weights zero, 0.06 and 0.10. Initial same-process memory blocks were resolved by running preparation and execution separately while retaining the 2 GiB guard. The highest completed execution working set was 2,165.5 MiB. Dependency integrity and final frozen-release verification passed. The protected inventory verified 89 unchanged files plus the one additive metadata change.

The approved sequence is review and formal Task 13 acceptance, a Git checkpoint, and the departmental GPU pause. Task 14 requires separate authorization. Full training feasibility, department CUDA, baseline parity, FP64 GPU likelihood performance, supervision and history throughput, and all previously recorded scientific limitations remain open. The Pongal 2027 training and testing target remains subject to GPU access and feasibility. Application development remains deferred until after Pongal.

## Task 13 formal acceptance and pre-GPU development freeze · 2026-12-12

The user formally accepted Task 13, Probability-Aware Hierarchical Consistency Loss and Multi-Task Objectives, on 12 December 2026 (Asia/Kolkata). **Task 13 is ACCEPTED. Tasks 1–13 are complete and accepted.** Development is `PAUSED_AWAITING_DEPARTMENT_GPU`.

- The review accepted all Task 7 objectives, including rounded arrival and fractional station likelihoods, severe classification and probability agreement, and the permanent unified dwell mechanism with zero independent departure loss in RSTGCN mode.
- The hierarchy uses complete cohorts with exact membership verification, sparse equicorrelation variance aggregation, a detached mean denominator, differentiable variance consistency and the exact approved warm-up. The accepted additive change to `src/learning/data/supervision_adapter.py` keeps actual and scheduled target-hour fields in retrospective supervision for cohort verification. Cutoff-known prediction inputs exclude both supervision fields.
- The review accepted training-only inverse multiplicity weighting, independently reconciled fixed global denominators, hourly and event-driven family balancing, sampled-update normalization and deterministic per-graph gradient accumulation equivalence.
- The accepted evidence records **204 passing tests**, including 25 Task 13 tests, and full forward and backward diagnostics at frozen minutes **0**, **26**, **11,580**, **11,880** and **14,821**. Task 13 added zero trainable parameters. The model has **2,171,943 unique active trainable parameters** and zero registered future adaptive dwell parameters. The diagnostic runs executed zero optimizer steps. `pip check` and `git diff --check` passed during implementation. [Task 13 report](reports/learning/task13_multitask_objectives_report.md) · [Validation evidence](reports/learning/task13_multitask_objectives_report.json)
- The approved architecture, Task 7 specifications, configurations and pinned validation evidence were preserved. The accepted implementation evidence records 89 of 90 protected starting files unchanged, with the sole difference being the accepted retrospective supervision addition.

Data & Preparation is complete and frozen. The trainable model architecture and learning objectives are complete. The integrated training pipeline is pending Task 14, model training has yet to start, and scientific performance evaluation is pending. The Application Layer is deferred until after Pongal.

Department CUDA and FP64 compatibility and performance, integrated training memory and runtime, history preparation and supervision throughput, convergence, predictive accuracy, baseline parity, empirical uncertainty calibration and controlled regularization and architectural ablations remain open. Complete-cohort coverage decreases across horizons. Realized future membership conditioning and repeated forecast dependence remain limitations. Independent physical dwell and departure provenance, strict historical forecast validity, absolute operational ETA and ETD verification and station-only weekly historical evidence retain their documented limitations.

Task 14 may begin only after departmental GPU access and separate user authorization. The Task 13 Git checkpoint remains pending. Task 15 will cover full model training, validation, testing, baseline comparisons and ablation experiments. Training and scientific testing remain targeted before Pongal 2027, subject to GPU availability and feasibility. [Task 14 resumption sequence](DEVELOPMENT_PLAN.md#n-task-14-resumption-checkpoint)

Administrative changes cover `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`. Before and after this update, the frozen verifier matched all 35 physical and logical table fingerprints, all five raw hashes, the approved architecture, and pinned metadata, configurations and validation reports. SHA-256 comparison confirmed that all 161 other tracked or untracked project files were unchanged during acceptance.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "import json; from scripts.validate_learning_environment import verify_frozen; print(json.dumps(verify_frozen()))"
git --no-optional-locks ls-files -z --cached --others --exclude-standard
git --no-optional-locks diff --check
git --no-optional-locks status --short --branch -uall
git --no-optional-locks diff --cached --name-only
git rev-parse HEAD
```

`git diff --check` passed. Git remains on `main`, aligned with the local `origin/main` reference at `1fa8e62e0836a64a3b63a432c15df4e1f86297fa`. The working tree retains four modified tracked files and twelve untracked files from Task 13, with an empty index.

## 2026-12-14 · Pre-Task 14 department GPU validation · FAIL

At 9f8ed39 the authorized diagnostic stopped at the mandatory frozen configuration check. Only PROGRESS.md changed for this task. No training, source changes, checkout repairs or frozen writes. Prior migration results remain user-reported. CUDA device discovery and CPU model construction succeeded. Python 3.12.10, torch 2.14.0+cu126, PyG 2.8.1, P5000 SM 6.1, driver 582.78, 13940 MiB free at inspection. Exactly 2171943 trainable parameters. No real GPU module, likelihood, gradient, parity, runtime or peak memory results.

Reproduction commands from repository root (PowerShell)

```powershell
git status --short
git rev-parse --short HEAD
git config --get core.autocrlf
git ls-files --eol configs
git diff --ignore-cr-at-eol --stat
git ls-files -s configs/feature* configs/source*
Get-ChildItem configs/feature*,configs/source* | ForEach-Object {git hash-object --no-filters $_.FullName}
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
.\.venv\Scripts\python.exe -B -c "from scripts.profile_multitask_objectives import *; import torch_geometric,sys; print(sys.version,torch.__version__,torch_geometric.__version__,torch.cuda.get_device_properties(0)); m=DHSTGN(FrozenContract.read(ROOT),yaml.safe_load(open('configs/model_design.yaml'))); print(sum(p.numel() for p in m.parameters() if p.requires_grad))"
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
.\.venv\Scripts\python.exe -B -c "import json,pathlib,hashlib; print(json.load(open('configs/data_layer_release.json'))['configuration_sha256']); print([(p.name,hashlib.sha256(p.read_bytes()).hexdigest(),hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()) for p in pathlib.Path('configs').glob('*') if p.is_file()])"
```

The three status entries matched their index blobs and frozen hashes. graph_construction.yaml and preprocessing.yaml had CRLF bytes with SHA-256 prefixes 58e24e46 and 8ff1e14d. In-memory LF conversion matched both full expected hashes (a8e7af52 and 0105055e prefixes). No substantive source diff detected. Full verification incomplete.

Proposed pending approval — restore just those two configurations to the pinned LF bytes, rerun the complete verifier and resume diagnostics only after success. Task 14 remains unauthorized.

## 2026-12-14 · Controlled LF recovery and pre-Task 14 CUDA · PASS

Authorized restoration only of configs/graph_construction.yaml and configs/preprocessing.yaml. Both LF candidates and both restored files matched full pins. Complete verifier passed twice, 5 raw files and 35 physical/logical tables. No additional mismatch. Five identical index blobs refreshed, no staged changes. Prior PROGRESS.md entry preserved. Added scripts/pre14_cuda.py and reports/learning/pre14_cuda.md with local pre14_cuda.log. Pytest left .pytest-gpu-1797222636192/ untracked after the fresh-temp rerun. First run 197 passed and seven setup errors, rerun 204 passed in 18.94 s. pip check clean.

All nine measured passes at 11580, 14821 and the mixed batch passed with 2171943 parameters and zero optimizer updates. Peak reserved 3376 MiB. History preparation dominated. [Detailed measurements](reports/learning/pre14_cuda.md). Proposed one graph and four accumulation steps initially. Await separate Task 14 approval.

PowerShell commands for recovery and validation (historical record, the pytest base directory is single-use)

```powershell
.\.venv\Scripts\python.exe -B -c "from pathlib import Path
from hashlib import sha256
pins={'graph_construction.yaml':'a8e7af52ae75ab312400f9dd5601905891872ab7f96cbe1faf71648d5855df44','preprocessing.yaml':'0105055e4d40a85049462320c1554f7806aeb8d2c3d834138f316567af775bc1'}
plan={Path('configs',n):Path('configs',n).read_bytes().replace(b'\r\n',b'\n') for n in pins}
for p,b in plan.items():
 print('before write',p,sha256(b).hexdigest()); assert sha256(b).hexdigest()==pins[p.name]
for p,b in plan.items(): p.write_bytes(b)
for p in plan:
 h=sha256(p.read_bytes()).hexdigest(); print('after',p,h); assert h==pins[p.name]"
git update-index --refresh
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
.\.venv\Scripts\python.exe -B -c "import json,pathlib,hashlib
f=json.load(open('configs/data_layer_release.json'))
def scan(x):
 if isinstance(x,dict):
  if 'path' in x and 'sha256' in x:
   p=pathlib.Path(x['path'])
   if p.suffix in ['.json','.md','.yaml','.txt'] and p.stat().st_size<50000000:
    b=p.read_bytes(); h=lambda s:hashlib.sha256(s).hexdigest()
    print(p,'OK' if h(b)==x['sha256'] else (x['sha256'],h(b),h(b.replace(b'\r\n',b'\n'))==x['sha256']))
  for v in x.values(): scan(v)
 elif isinstance(x,list):
  for v in x: scan(v)
scan(f)"
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q --tb=short --basetemp=.pytest-gpu-1797222636192
git update-index --really-refresh
$paths = @('configs/feature_engineering.yaml','configs/feature_schema.json','configs/graph_construction.yaml','configs/preprocessing.yaml','configs/source_manifest.json'); foreach ($p in $paths) {if ((git hash-object --no-filters $p) -ne (git rev-parse ":$p")) {throw $p}}; git update-index -- $paths; git diff --cached --stat; git status --short
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.pre14_cuda
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.pre14_cuda | Tee-Object -FilePath reports/learning/pre14_cuda.log; exit $LASTEXITCODE
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
git diff --ignore-cr-at-eol --stat
git status --short
```

## 2026-12-14 · Task 14 integrated training and department pilot

User accepted the preflight and authorized bounded Task 14 only. [Report and handoff](reports/learning/task14_training.md) · [Measurements](reports/learning/task14_measurements.json). Base 9f8ed39. The full release verifier passed before and after (5 raw, 35 physical and logical tables, all pins). Tests passed twice during development, finally 215 in 24.62 s with one TorchScript warning. No held-out evaluation, model changes, frozen writes, dependency changes or Git publication.

New files in src/learning/training/ are inputs.py, engine.py and metrics.py. Added scripts/task14_benchmark.py, scripts/task14.py, tests/test_task14.py, reports/learning/task14_training.md and reports/learning/task14_measurements.json. Updated PROGRESS.md. Local outputs are reports/learning/task14_{bench,diag,pilot}.log and artifacts/checkpoints/task14/{interruption,subset,pilot}.pt. Existing pre14_cuda files, preflight progress and pytest temporary directory were retained.

Bounded diagnostic completed ten fixed updates, one replay, two paired probes and a no-step accumulation check. Maximum gradient discrepancy 5.96e-8, resume difference 7.45e-9. Fixed loss 10.4422 to 10.3976. Separate seed-42 pilot ran four updates in 46.84 s and sampled 15 validation graphs, score 30.494 min. No production checkpoint selection. Proposed PASS for approval with batch one and four accumulation steps. Duration and generalization remain unverified. Await explicit authorization before full training or Task 15.

PowerShell from repository root. Historical commands only. The two training commands run bounded diagnostics and overwrite same-named local diagnostic checkpoints. The evidence export creates a new file exclusively. The test command was run twice.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
.\.venv\Scripts\python.exe -B -u -m scripts.task14_benchmark > reports/learning/task14_bench.log; exit $LASTEXITCODE
.\.venv\Scripts\python.exe -B -u -m scripts.task14 diagnostic > reports/learning/task14_diag.log; exit $LASTEXITCODE
.\.venv\Scripts\python.exe -B -u -m scripts.task14 pilot > reports/learning/task14_pilot.log; exit $LASTEXITCODE
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp="$env:TEMP\dhstgn14-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
.\.venv\Scripts\python.exe -B -c "from pathlib import Path
import json
root=Path('reports/learning')
def read(name):
 b=(root/('task14_'+name+'.log')).read_bytes()
 return [json.loads(line) for line in b.decode('utf16' if b.startswith(bytes([255,254])) else 'utf8').splitlines()]
data={name:read(name) for name in ['bench','diag','pilot']}
assert len(data['bench'])==72 and len(data['pilot'])==6
with (root/'task14_measurements.json').open('x',encoding='utf8') as f: json.dump(data,f,indent=2,allow_nan=False)"
```

## 2026-12-14 · Task 14G GPU optimization and full validation

Task 14A–F accepted for bounded validation. [Task 14G report, CLI and handoff](reports/learning/task14g.md) · [Measurements](reports/learning/task14g_measurements.json). Proposed PASS for Task 15 authorization review. Await approval. No production run or test evaluation. Base 9f8ed39. Frozen checks passed before and after, 5 raw and 35 physical/logical tables. 229 tests passed in 31.84 s, one existing TorchScript warning.

Added src/learning/training/{store,staging,production,fast_validation}.py, scripts/{task14g,benchmark14g,check14g_heads,train_dhstgn}.py, tests/test_task14g.py, reports/learning/task14g.md and reports/learning/task14g_measurements.json. Updated src/learning/training/{inputs,engine}.py and PROGRESS.md. Retained previously uncommitted work. Local outputs reports/learning/task14g_{compare,validation,baseline,subset,optimized,cpu,heads}.log. Cache RAM only. No new production checkpoints.

Complete validation of the existing pilot took 634.821 s for 3294 graphs, score 26.212387 min, independent aggregation matched. Three four-update throughput cases gave 0.360 original and 1.157 / 1.352 optimized graphs/s. Separate 24-update fixed subset loss 10.44416 to 10.24498. Recommend primed batch 1 and four accumulation steps initially. Projected 21.70 min combined epoch. Full production epoch, long recovery, calibration and scientific performance remain open.

Reproduction commands from project root, historical diagnostic record. The measurement export is exclusive and requires a fresh destination on a rerun. No production command was launched.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.task14g compare > reports/learning/task14g_compare.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.task14g validation > reports/learning/task14g_validation.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.benchmark14g baseline > reports/learning/task14g_baseline.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.benchmark14g subset > reports/learning/task14g_subset.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.benchmark14g optimized > reports/learning/task14g_optimized.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.benchmark14g cpu > reports/learning/task14g_cpu.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp="$env:TEMP\dhstgn14-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.check14g_heads > reports/learning/task14g_heads.log; if ($LASTEXITCODE) { throw "Diagnostic failed" }
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --help
.\.venv\Scripts\python.exe -B -c "from pathlib import Path
import json,numpy as np
def read(n):
 b=Path('reports/learning/task14g_'+n+'.log').read_bytes()
 return [json.loads(row) for row in b.decode('utf16' if b.startswith(bytes([255,254])) else 'utf8').splitlines()]
d={k:read(k) for k in ('compare','validation','baseline','subset','optimized','cpu')}
for name in ('Inputs','Store'):
 for warm in (False,True):
  rows=[x for x in d['cpu'] if x.get('source')==name and x['warm']==warm]
  print(name,warm,np.percentile([x['ms'] for x in rows],[50,95]),[round(x['ms']) for x in rows])
a=[x for name in ('baseline','optimized') for x in d[name] if 'loss' in x]
for j in [0,4,8]:
 rows=a[j:j+4]
 assert [x['keys'] for x in rows]==[x['keys'] for x in a[:4]]
 print([x['loss'] for x in rows],{k:np.percentile([x.get(k,0) for x in rows],[50,95]).round(1).tolist() for k in ['ms','graph','history','issue','labels','stage_ms']})
print([round(x['loss'],5) for x in d['subset'] if 'loss' in x])
for x in d['optimized']:
 if 'gps' in x:
  train=772/x['gps']; print(train/60,(train+634.821)/60,((train+634.821)*50+48.49)/3600)
print([x['key'] for x in d['compare'] if 'key' in x])
print([np.median(x['transfer_and_total_ms'],axis=0) for x in d['subset'] if 'pin' in x])
with Path('reports/learning/task14g_measurements.json').open('x',encoding='utf8') as f:json.dump(d,f,indent=2,allow_nan=False)"
```

## 2026-12-14 · Tasks 1–14G accepted · Task 15A complete for review

The user formally accepted Task 14G and authorized exactly one seed-42 production epoch. The accepted 229 tests and 3,294-graph preflight remain Task 14G results. [First production epoch report](reports/learning/task15a.md) · [Measurements and logs](reports/learning/task15a_measurements.json).

Matched the accepted implementation fingerprint, all four heads and 2,171,943 parameters. Preflight and postflight verified all frozen pins, five raw hashes and 35 physical and logical tables. Exactly 772 training graphs, 193 updates and 3,294 validation graphs. Training 574.218 s, validation 643.029 s, epoch 1218.085 s. Composite 19.134342 min. Both validated files reloaded at step 193 with identical SHA-256 3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce. No extra step, held-out evaluation, baseline or ablation. Proposed continuation from latest.pt after approval, monitoring station H2 and H3. No subsequent run authorized.

Updated PROJECT_CONTEXT.md, DEVELOPMENT_PLAN.md, PROGRESS.md and scripts/train_dhstgn.py. Added scripts/production_monitor.py, scripts/audit15a.py and reports/learning/task15a.md and task15a_measurements.json. Local artifacts/checkpoints/production/seed42 contains best.pt, latest.pt, progress.jsonl, checkpoints.jsonl and gpu.jsonl. Retained earlier local changes. The editor selection differed from the saved progress file. Updates preserved the on-disk history.

Historical commands from F:\DH-STGN. The fresh-run command was issued once. The preflight expected an absent run directory. The export uses exclusive creation.

```powershell
git status --short
git rev-parse HEAD
nvidia-smi
Get-FileHash scripts/train_dhstgn.py,configs/model_design.yaml,configs/training_initial.yaml
.\.venv\Scripts\python.exe -X utf8 -B -c "import json,shutil,torch
from scripts.validate_learning_environment import verify_frozen,memory_status
from scripts.train_dhstgn import arguments
from scripts.production_monitor import MonitoredProduction,resources
from src.learning.training.store import Store
from src.learning.training.inputs import ROOT,TRAIN,RELEASE,H,E
from src.learning.training.engine import LIMIT,STEPS,rate
from src.validation.release import sha
r=verify_frozen();print(r); assert r['freeze_sha256']==RELEASE
d=ROOT/'artifacts/checkpoints/production/seed42'
assert not d.exists()
s=Store(); t=MonitoredProduction(s,42,1,d)
assert tuple(json.loads((ROOT/'reports/learning/task14g_measurements.json').read_text())['optimized'][0]['version'])==s.version
print(t.signature,resources(),memory_status(),shutil.disk_usage(ROOT))
assert memory_status()[1]>24*2**30 and resources()['free']>6*2**30 and shutil.disk_usage(ROOT).free>5*2**30
assert LIMIT==9650 and STEPS==193 and rate(193)==.00015 and rate(386)==.0003
assert all(p.dtype==torch.float32 for p in t.model.parameters())
assert all(hasattr(t.model.heads,k) for k in ('arrival','departure','station','severe'))
assert sum(p.numel() for p in t.model.parameters() if p.requires_grad)==2171943
plan=t.schedule(); assert len(plan)==193 and all([f for _,f in row]==[H,E,H,E] for row in plan)
print('threads',torch.get_num_threads(),TRAIN['resource'],TRAIN['optimizer'],TRAIN['schedule'])
for f in ('scripts/train_dhstgn.py','scripts/production_monitor.py','configs/model_design.yaml','configs/training_initial.yaml','artifacts/checkpoints/task14/pilot.pt'):print(f,sha(ROOT/f))
print(arguments('--run seed42 --seed 42 --epochs 1 --prime --batch-size 1 --checkpoint-every 10'.split()))"
nvidia-smi --query-compute-apps=pid,process_name --format=csv
$gpuIds=nvidia-smi --query-compute-apps=pid --format=csv,noheader; Get-Process -Id $gpuIds -ErrorAction SilentlyContinue | Select-Object -ExpandProperty ProcessName | Sort-Object -Unique
Test-Path artifacts/checkpoints/production/seed42
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --run seed42 --seed 42 --epochs 1 --prime --batch-size 1 --checkpoint-every 10
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.audit15a
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
Get-FileHash artifacts/checkpoints/task14/pilot.pt,artifacts/checkpoints/production/seed42/*.pt | Format-List
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.audit15a import rows,ROOT,DIR,sha,main
from contextlib import redirect_stdout
import io,json
out=io.StringIO()
with redirect_stdout(out): main()
data=json.loads(out.getvalue())
data['records']={k:rows(k) for k in ['progress','gpu','checkpoints']}
data['fingerprints']={str(p.relative_to(ROOT)):sha(p) for p in [*DIR.glob('*.jsonl'),ROOT/'scripts/train_dhstgn.py',ROOT/'scripts/production_monitor.py',ROOT/'scripts/audit15a.py']}
with (ROOT/'reports/learning/task15a_measurements.json').open('x',encoding='utf8') as f: json.dump(data,f,indent=2,allow_nan=False)
print(data['fingerprints'])"
git diff --cached --stat
```

## Task 15A formal acceptance and Task 15B authorization · 14 December 2026

The user accepted [Task 15A](reports/learning/task15a.md). Epoch one covered 772 graphs and 193 updates, with 3,294 validation graphs, score 19.134342172016193 minutes and duration 1,218.085 s. Checkpoint SHA-256 3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce verified and retained as epoch01.pt. Frozen verification passed. Resume budget is 49 remaining boundaries, up to 9,457 additional updates. No other seeds or test evaluation authorized.

## Task 15B · Seed 42 complete for review · 14 December 2026

[Report](reports/learning/task15b.md) · [Epoch CSV](reports/learning/task15b_epochs.csv) · [Curves](reports/learning/task15b_curves.svg) · [Audit](reports/learning/task15b_measurements.json)

Seed 42 resumed from step 193. Patience eight stopped the process normally after epoch 28 at step 5,404. All 28 full validations passed. Selected epoch 20 at 13.619717025305498 minutes, terminal score 13.889210611625241. Total active epoch time 35,050.602 seconds. Best and latest checkpoints both passed read-only recovery. No nonfinite failure. Before and after frozen verification matched all 35 tables, 5 raw sources and supporting pins. No changes to training code, protocol, dependencies or release. No held-out evaluation or other experiments. No remaining execution blocker. Proposed Task 15C replication awaits authorization.

Updated PROJECT_CONTEXT.md, DEVELOPMENT_PLAN.md and this log. Added scripts/audit15b.py, scripts/plot15b.py and the four linked reports. Under artifacts/checkpoints/production/seed42, saved epoch01.pt, rotated best.pt and latest.pt, and appended progress.jsonl, gpu.jsonl and checkpoints.jsonl. The Task 15A report and measurements preserve first-epoch evidence. Existing unrelated changes were retained.

Historical commands in F:\DH-STGN. The 49-boundary command applied only at the epoch-one checkpoint. Audit and plot exports create new files exclusively.

```powershell
git status --short
Get-Content scripts/train_dhstgn.py,src/learning/training/production.py
Get-FileHash artifacts/checkpoints/production/seed42/latest.pt
.\.venv\Scripts\python.exe -X utf8 -B -c "import json,torch,shutil
from scripts.validate_learning_environment import verify_frozen,memory_status
from scripts.train_dhstgn import arguments
from src.learning.training.engine import STEPS,LIMIT,rate
from src.learning.training.inputs import ROOT,TRAIN,RELEASE
from src.learning.training.store import fingerprint
from src.validation.release import sha
r=verify_frozen(); print(r); assert r['freeze_sha256']==RELEASE
d=ROOT/'artifacts/checkpoints/production/seed42'
a=json.loads((ROOT/'reports/learning/task15a_measurements.json').read_text())
for f in ('latest.pt','best.pt'):assert sha(d/f)=='3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce'
s=torch.load(d/'latest.pt',map_location='cpu',weights_only=True)
assert s['signature'][1]==42 and s['signature'][-2][0]==fingerprint() and s['signature'][3]==RELEASE
assert s['step']==193 and s['validated']==1 and s['epoch']==2 and s['best']==19.134342172016193 and not s['stale']
assert s['sampler']==(42,2,0,386) and s['scheduler']==(193,rate(193)) and s['optimizer']['state'] and len(s['rng'][3])==torch.cuda.device_count()==1
for f,h in a['fingerprints'].items():assert sha(ROOT/f)==h,f
args=arguments('--run seed42 --seed 42 --resume --epochs 49 --prime --batch-size 1 --checkpoint-every 10'.split())
updates=args.epochs*STEPS-s['step']%STEPS
assert updates==9457 and s['step']+updates==LIMIT==9650 and TRAIN['schedule']['early_stopping_patience_epochs']==8
print(args,updates,s['signature'],s['scheduler'],s['sampler'],memory_status(),shutil.disk_usage(ROOT))"
.\.venv\Scripts\python.exe -B -c "from pathlib import Path
import hashlib
d=Path('artifacts/checkpoints/production/seed42')
b=(d/'latest.pt').read_bytes()
assert hashlib.sha256(b).hexdigest()=='3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce'
with (d/'epoch01.pt').open('xb') as f: f.write(b)
assert (d/'epoch01.pt').read_bytes()==b"
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --run seed42 --seed 42 --resume --epochs 49 --prime --batch-size 1 --checkpoint-every 10
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.audit15b
.\.venv\Scripts\python.exe -B -m scripts.plot15b
.\.venv\Scripts\python.exe -X utf8 -B -c "from scripts.validate_learning_environment import verify_frozen; print(verify_frozen())"
Get-FileHash artifacts/checkpoints/production/seed42/*.pt | Format-List
git diff --cached --stat
```

## Session log template
Date / task / files changed / commands executed / observed output and tests / approved decisions / proposed decisions / blockers / next action.


## Task 15B formal acceptance and Task 15C authorization

The user accepted all 28 seed-42 epochs, 5,404 updates, 21,616 training and 92,232 validation graphs, epoch 20 selection, patience 8/8 and successful integrity and recovery checks. Preserve best.pt and latest.pt. Task 15C permits fresh seeds 123 and 2026 sequentially with the same protocol. No test evaluation.

## Task 15C completed on 15 December 2026

Task 15B is formally accepted. [Task 15C](reports/learning/task15c.md) completed fresh seeds 123 and 2026 sequentially. Selected epochs were 26 of 34 and 14 of 22. The three-seed composite validation MAE averaged 13.937175 minutes with sample SD 0.559790. Preserve all six checkpoints. Review seed 2026 gradient magnitudes before authorizing Task 15D. Task 15C was accepted on 16 December 2026.


Added scripts/run15c.ps1, scripts/audit15c.py and scripts/report15c.py, updated the context and plan, and saved reports/learning/task15c* with individual metrics, curves and summary. The initial detached preflight stopped on a wrong log inventory reference before either run. Corrected it to the accepted Task 15B inventory and verified independently. Both detached launches used the same command below. The successful launcher used a fresh log directory. Do not repeat on this workspace.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.audit15c
Start-Process -FilePath powershell.exe -WindowStyle Hidden -WorkingDirectory F:\DH-STGN -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File F:\DH-STGN\scripts\run15c.ps1' -PassThru
.\.venv\Scripts\python.exe -B -m scripts.report15c
```

All 229 tests passed with one warning. See the launcher for child commands and artifacts/results/task15c/production for output, errors and status. Each production directory contains progress, GPU and checkpoint JSONL records. Frozen and recovery checks passed. No held-out evaluation, other experiments, commit or push.

## Formal Task 15B and 15C acceptance and gradient review, 16 December 2026

The user accepted the three production runs. Selected epochs and composite validation MAE in minutes were 42 (20, 13.619717), 123 (26, 13.608276) and 2026 (14, 14.583531). Mean 13.937175, sample SD 0.559790. All reached patience eight. Totals were 84 epochs, 16,212 updates, 64,848 training and 276,696 validation graphs. The accepted implementation preserves 2,171,943 trainable parameters and four heads. No reported nonfinite failures. The prior suite passed 229 tests.

The [read-only audit](reports/learning/task15c_gradient_stability_audit.md) reconciled the logs and verified the release and six checkpoints. Seed 2026 showed sustained norm growth from epoch 9. Cause unresolved. Hold Task 15D pending review. Disposable training-only diagnostics are proposed and require separate approval.

Added scripts/gradient_audit15c.py and reports/learning/task15c_gradient_stability_audit.md and .json. Updated PROGRESS.md, PROJECT_CONTEXT.md and DEVELOPMENT_PLAN.md. Reproduce from the project root with `.\.venv\Scripts\python.exe -X utf8 -B -m scripts.gradient_audit15c`. The final run includes AdamW second-moment reconstruction. No model passes, updates, test evaluation or changes to production artifacts. No new regression run.

## Accepted gradient audit and completed bounded diagnostics, 16 December 2026

The user formally accepted the pre-Task 15D audit. Tasks 15B and 15C remain accepted. [Matched training diagnostics](reports/learning/task15c_gradient_diagnostics.md) used four disposable states and three training groups, with 48 graph forwards, 288 reverse traversals and no optimizer updates. All six production hashes and the frozen release matched before and after. The evidence localizes seed 2026 amplification to the spatial path, particularly the second SHGT attention residual. Its cause during training remains unresolved. Preserve all three selections. No corrective retraining is recommended. Task 15D remains on hold pending separate approval.

The [selection plan](reports/learning/task15c_gradient_plan.md) preceded execution. Added the report, reports/learning/task15c_gradient_diagnostics.json and both scripts below. Updated PROGRESS.md, PROJECT_CONTEXT.md and DEVELOPMENT_PLAN.md. The ledger and group measurements are under artifacts/results/gradient15c. No production changes or validation/test supervision. The authorized budget is exhausted. Commands recorded for provenance only.

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.gradient_diagnostics15c
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.summarize_gradients15c
```

## Task 15D held-out evaluation completed on 16 December 2026

The user formally accepted the gradient audit and bounded matched diagnostics. The subsequent Task 15D authorization was limited to the three previously selected states. [Scientific report](reports/learning/task15d_evaluation.md) and [inventory](reports/learning/task15d_inventory.csv) are ready for review. Each seed processed 6,832 graphs. Held-out composite MAE in minutes was 13.856228 for seed 42, 13.913479 for 123 and 14.830200 for 2026. Mean 14.199969, sample SD 0.546546. Keep the SHGT amplification limitation. No causal attribution, independent departure validation, baseline comparison or live accuracy claim. The test outcomes are now observed. Preserve the locked selection and scoring decisions. Stop before subsequent work.

The two attached authorizations had identical content. Fixed probability threshold 0.50 before observing test outcomes. Five new synthetic tests and 229 existing tests passed. Bounded training checks at 11580 and 13301 and before/after release and checkpoint verification passed. The shared evaluation took 3,634.95 s. No numerical failures. The short temporal window limits uncertainty estimation. Updated this file, PROJECT_CONTEXT.md and DEVELOPMENT_PLAN.md. The report contains the complete commands and the inventory records all scripts, tests, reports and local artifacts under artifacts/results/task15d.

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.evaluate_dhstgn --split train
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp="$env:TEMP\dhstgn15d-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.evaluate_dhstgn --split test
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.report15d --pilot
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.report15d
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.check15d
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.figures15d
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.handoff15d
```

## Task 15D acceptance and Task 15E authorization

Task 15D was formally accepted on 16 December 2026. Preserve the locked test results. Task 15E authorizes only Historical Mean, Persistence and adapted RSTGCN and GAT-LSTM-GRU-MoE comparisons. Standalone LSTM, TCN, HGT and ablations remain deferred.

Task 15E execution is complete and awaits scientific review. The [comparison report](reports/learning/task15e_baseline_comparison.md) documents six sequential fits and two deterministic baselines. DH-STGN had lower mean MAE and RMSE across matched strata. The adapted GAT mixture had lower positive-target MAPE in seven of eight train strata. Exact paper reproduction remains unverified. Task 15F requires separate authorization.

Task 15E is now formally accepted. Task 15F authorizes A1, A3, A8, A9 and A10 only. Option A supersedes the deterministic A10 description. Task 7 A10 uses plain_mean, a fixed one-minute Huber scale without variance matching or uncertainty normalization. All four heads and probabilistic scoring remain active. Reuse locked Task 15D outputs for A0.

The report includes the PowerShell commands for scripts/{baselines,train,statistical,compare,report}15e.py and the full suite including tests/test_baselines15e.py. Results include 238 passing tests, one TorchScript warning, 99 comparison rows, paired resampling, SVG/PNG and JSON under reports/learning/task15e_*. See artifacts/results/task15e for epoch histories, predictions and checkpoints. All 12 baseline states matched logs after JSON serialization, including update tuples. The frozen release, six original checkpoints and 473 locked entries passed verification. The first GAT pilot required smaller validation batches due to GPU reservation. The station filename correction affected offline reduction only. No DH-STGN rerun.

## Task 15F in progress

[Plan and commands](reports/learning/task15f_plan.md) cover scripts/ablate15f.py, evaluate15f.py, report15f.py, finish15f.ps1 and tests/test_ablate15f.py. Five switch tests passed. The pilot verified the release and production pins and produced finite losses and norms on 20 training graph passes. Sequential fits launched with the completion script waiting on trainer PID 21160. A1 seed 42 reached update 37 with the step 30 checkpoint logged. Review terminal states, matched scoring and final integrity before drawing conclusions. No Task 15G authorization.


## Task 15F completed for review on 23 December 2026

All 15 runs completed. [Study report](reports/learning/task15f_ablation.md) records 367 epochs, 70,831 retained updates and 243 passing tests. A3 reduced composite MAE by 1.153% relative to A0. A10 selected two pre-penalty states. Preserve A0 and await scientific review. Task 15G remains on hold.

The RAM guard interrupted A8 seed 123. Repeating the fit command in the [execution plan](reports/learning/task15f_plan.md) restored verified step zero, replaying one update. All 30 ablation state hashes and locked integrity checks passed. Reports include JSON, metrics, training and paired CSVs and SVG/PNG. The final offline reconciliation used scripts/close15f.py.

## Task 15G - Learning and Prediction Layer freeze, 23 December 2026

Task 15F is formally accepted with its documented limitations. [Final scientific report](reports/learning/task15g_final_scientific_report.md) and [release manifest](configs/learning_layer_release.json) preserve A0, the four prediction heads and the three validation-selected production states. The composite MAE was 14.199969 minutes with sample SD 0.546546. A3 improved every seed's composite without establishing a gating advantage. No held-out model selection or application checkpoint selection occurred. [Release integrity](reports/learning/task15g_integrity.json) records verification. The release is frozen for scientific review. Module 3 remains on hold.

The [interface notes](reports/learning/task15g_interface.md) document the legacy fingerprint boundary. Adding release metadata under configs changes the old all-files directory digest. Use the release verifier here and a separate original workspace for legacy replay.

[File changes](reports/learning/task15g_inventory.csv) include the scientific report, structured tables, figures index, interface, verifier, manifest and integrity record. Reused Task 15F regression evidence. Only summary reductions, strict CPU state loading and release checks were required. No training, new evaluation or application work. Commands from the root follow.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.freeze15g build
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.freeze15g check
```

Build is a one-time operation. Use check for future verification. Await review and separate authorization.
