# Task 15H | DH-STGN terminal review

**PASS for the retrospective demonstration.** Task 15G is accepted. Both layers remain frozen. The approved package layout preserves the requested module command and the exact top-level file inventory. No Module 3 work was performed.

## Start from PowerShell

```powershell
Set-Location F:\DH-STGN
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.demo_dhstgn
```

Use the original workstation environment. Enter browses train numbers or station codes. Use n and p to change pages, enter the displayed number to choose a row, or q to return. Option 8 exits. Each forecast is freshly computed. Y at the second prompt fetches supervision. Any other answer leaves outcomes hidden.

### Review walkthrough

* Joint prediction, option 3. Enter train 12301, journey 2 (26 September), cutoff 9 (27 September 01:00), then Y and Y. One forward generates the PRYJ, CNB and NDLS visits and three independent hourly horizons per station. NDLS terminal ETD is N/A. Train MAE was about 1.16 minutes across three visits. Seven of nine station targets were available with MAE about 48.15 minutes. These are sample errors only.
* Option 1 uses the same train and journey. Choose 1 then 9 for hourly, or 2 then 6 for event-driven. Option 4 also shows the two severe scores and direct decision. The reported threshold is 60 minutes and the direct decision cutoff is 0.5.
* Option 2 accepts CNB and cutoff 18. Each horizon covers a half-open hour. Results are mean arrival delays, unrelated to physical occupancy or a single train's visit index.
* Option 5 accepts 01025 with journey, family and cutoff each set to 1. The leading zero matters. The first hourly issuance also illustrates unavailable reported targets. Options 6 and 7 switch validation-selected checkpoints and display archived three-seed evidence respectively.

The selector uses issuance eligibility only. It never screens on reported outcomes. Partial visit sets, unavailable targets and invalid candidate clocks remain visible. Predictions and signed errors use minutes. Sample MAE and RMSE use only matched targets, and coverage includes both endpoints.

## Checkpoints

All three selected states were strict-loaded with digest, validation score, seed, epoch, step, release and architecture checks. A0 has 2,171,943 trainable parameters and four heads. Seed 123 is the lowest validation MAE and the temporary demo default. No application model was selected.

| Seed | Epoch | Validation MAE (min) |
|---|---:|---:|
| 42 | 20 | 13.619717 |
| 123 | 26 | 13.608276 |
| 2026 | 14 | 14.583531 |

## Bounded validation

[CUDA transcript with scripted keyboard input](task15h_transcript.txt) | [CPU command transcript](task15h_cpu.txt) | [Raw measurements](task15h_measurements.json) | [Structured report](task15h_demo_report.json)

Seven seed-123 CUDA requests used three unique snapshots. The first forward includes cold initialization. Each row below shows synchronized milliseconds on the Quadro P5000. Total includes graph, history, issuance and selection alignment, transfer, forward and output computation. Startup, user interaction, terminal formatting and outcome lookup are excluded.

| Request | Minute | Graph | History | Forward | Total |
|---|---:|---:|---:|---:|---:|
| Hourly | 37500 | 123.2 | 2071.1 | 1103.9 | 3935.1 |
| Event | 37488 | 28.9 | 1057.8 | 129.8 | 1276.8 |
| Station | 37500 | 26.1 | 363.9 | 123.8 | 648.7 |
| Joint | 37500 | 28.5 | 367.8 | 114.5 | 682.3 |
| Severe | 37488 | 27.9 | 367.0 | 110.4 | 562.7 |
| Unavailable | 36480 | 26.5 | 366.6 | 110.3 | 682.3 |
| Declined reveal | 37500 | 33.2 | 368.3 | 111.8 | 675.7 |

Median warm forward 113.2 ms. CPU event fallback took 789.6 ms forward and 3317.5 ms total with CUDA hidden. An additional direct CUDA launch checked the menu, inspection and the unavailable joint example. No full evaluation was repeated.

Against Task 15D seed 123, 22 eligible row comparisons including repeated requests passed. Max absolute differences were 0.00006099 min for means, 0.00023882 min for interval endpoints and 0.000000051 for probabilities. The check uses relative tolerance 1e-5 plus absolute tolerance 0.001 min or 1e-5 probability to accommodate FP32 graph reduction order before FP64 distribution calculations. Target tolerance was 1e-6 absolute and relative. CPU was a functional smoke test only.

The test matched sample IDs and station/hour/horizon keys after prediction. The adapter also resolves candidate runs, scheduled occurrence IDs and graph endpoints. Hooks verified evaluation and inference mode and one forward per forecast. Six confirmed reveals followed forecasts and one decline performed no retrieval. Test-only archive comparisons were outside prediction timing. Zero and missing outcomes were tested separately.

The model and loader persist. History preparation uses the accepted bounded station cache. All prediction weak references cleared after the session. GPU allocated bytes at request checkpoints stayed at 17,226,752. Process high-water RSS rose from 3,445,235,712 to 4,160,339,968 bytes including archive checks and was unchanged on the last two readings. This short check cannot establish long-session memory stability.

## Integrity and tests

The original Task 15G checker passed before and after, verifying 2,884 pinned files, all 35 physical and logical tables, the five raw files and production, baseline and ablation state digests. An intermediate check failed because the new test was inside the recursive tests inventory. The identical file was moved into the approved package and all three tests were collected there. No pinned files or expected hashes changed. The original Task 15G snapshot hashes of PROGRESS.md and PROJECT_CONTEXT.md still match, so acceptance is recorded here. Two pre-existing deleted temporary pytest fixture entries in Git status were left untouched.

Manifest SHA-256
a92300429e38b0ee9f1ff2e3146a685978fa2ce461afa5d49da127774b92dead

Executed commands from the root (CPU visibility override was isolated to the smoke process).
```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.freeze15g check
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.demo_dhstgn
$env:DHSTGN_CAPTURE='1'
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q -p no:cacheprovider --tb=short tests/demo15h/test_terminal.py tests/test_prediction_heads.py
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q -p no:cacheprovider --tb=short tests/test_prediction_heads.py::test_full_model_inventory_gradients_and_deterministic_round_trip --basetemp="$env:TEMP\dhstgn15h-$([guid]::NewGuid())"
$env:CUDA_VISIBLE_DEVICES='-1'
@'
1
12301
2
2
6
Y
N
8
'@ | .\.venv\Scripts\python.exe -X utf8 -B -m scripts.demo_dhstgn | Out-File reports/learning/task15h_cpu.txt -Encoding utf8
if ($LASTEXITCODE -ne 0) {throw 'CLI failed'}
Get-Content reports/learning/task15h_cpu.txt -Encoding UTF8 | Select-String 'parameters|forward|Candidate ETA'
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.freeze15g check
```

The first test invocation passed 12 cases. One existing test failed setup due to Windows temp permissions and passed alone in a fresh temp directory. All 13 distinct cases passed, including three CLI tests. The earlier 243-test result is archived evidence only. For a repeat without overwriting evidence, leave DHSTGN_CAPTURE unset and run the current test path.
```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q -p no:cacheprovider scripts/demo_dhstgn/test_terminal.py tests/test_prediction_heads.py --basetemp="$env:TEMP\dhstgn15h-$([guid]::NewGuid())"
```

## Complete added file inventory

- scripts/demo_dhstgn/__main__.py
- scripts/demo_dhstgn/engine.py
- scripts/demo_dhstgn/test_terminal.py
- reports/learning/task15h_measurements.json
- reports/learning/task15h_transcript.txt
- reports/learning/task15h_cpu.txt
- reports/learning/task15h_demo_report.json
- reports/learning/task15h_demo_report.md

## Scope

September 2024 test data were unseen in training and have already been evaluated scientifically. Historical event availability and clock provenance are unverified. Unified dwell adds zero additional dwell. Independent physical departure accuracy is unknown. Candidate ETA and ETD do not establish operational accuracy. There is no live feed or synthetic scenario support. Stop for review.
