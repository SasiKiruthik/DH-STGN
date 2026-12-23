# Task 15A · First seed-42 production epoch

14 December 2026 · F:\DH-STGN · base 9f8ed3963f15e0874c4db9655dda2154e6c974a4 with accepted local Task 14G implementation

**PASS. Recommend continuing seed 42 from latest.pt after separate authorization.** The CLI exited at update 193 with one completed validation and zero stale epochs. No subsequent training, held-out evaluation, baseline or ablation was run. [Complete update, objective, resource and checkpoint records](task15a_measurements.json) · [Task 14G handoff](task14g.md)

## Preflight and integrity

Frozen verification passed before execution, inside the CLI and after completion. Five raw sources, all 35 physical and logical tables (4/14/17), five reports and pinned architecture, configurations, metadata and manifests matched. Release SHA-256 was 309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27. No test outcomes were selected for training or evaluation.

SHA-256 fingerprints

| Item | Digest |
|---|---|
| Architecture | 3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112 |
| Task 14G source and configuration namespace | b088769ec9f9143ce3b756d53b4343d69d4201b31f9d85b9d46cf56d051d9a65 |
| Model design | b0559a2bef4be4b8ea61cc37e33063803f1a05223c8730a9845faac02be4f553 |
| Training configuration | 382991c2dcb8ae840de1f879df0bd6f1be3d8af3ff76b93d40a19ee9972250f3 |
| CLI before telemetry | c327dbcc19c056f9966b0143a459086e9532b3eb2075c54ded54f21b9bd443d0 |
| CLI executed | e027b98bed2db2642f1d53fb356cb81f5989a7000a869d8d1cb2edc423f082b2 |
| Monitoring module | ffc3503b316c8249f81fd8c0b4c53c162df85db1164aadb415449b79a7176a07 |

The CLI added detached objective logging, post-step parameter checks, GPU sampling and checkpoint CRC and hash recording. The production src and config namespace matched Task 14G. All four heads and 2,171,943 trainable FP32 parameters were confirmed. Existing FP64 likelihoods and the zero additional-dwell residual remained active. No optimizer or mathematical changes.

Preflight found 14,066 MiB free on the Quadro P5000, 42.64 GiB system RAM available and 1.827 TB disk free. The process inspection found desktop, display and remote-session applications and no competing intensive job. Sampled GPU utilization before launch was 11–18%. The production directory did not exist. The diagnostic pilot SHA-256 remained 76fad7a3815496dad0eb60feaf8e24ebbbdf26d68c33e090137104b190733418.

## Execution

The exact approved command ran once. The directory now exists. Do not repeat this fresh-run command for continuation.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --run seed42 --seed 42 --epochs 1 --prime --batch-size 1 --checkpoint-every 10
```

The audit reconstructed the complete seed-42 plan. All 193 updates matched in order, containing 386 unique hourly and 386 unique event cutoffs. Each used four batch-one backwards, two per family, and one clipped AdamW step. Four torch CPU threads, zero DataLoader workers, ordered asynchronous preparation and station priming were active.

| Phase | Seconds | Rate |
|---|---:|---:|
| Store setup | 1.271 | |
| Station priming | 49.017 | |
| Training including periodic saves and pending-validation checkpoint | 574.218 | 1.3444 graphs/s |
| Complete validation | 643.029 | 5.123 graphs/s |
| Epoch including validation finalization and saves | 1218.085 | 20 min 18.09 s |

Training started at 11:09:11.884 IST, reached step 193 at 11:18:46.102 and finished validation and saves at 11:29:29.970. Training and epoch durations use logged timestamps. Validation uses a monotonic timer. The logged interval from initial run metadata through completion was 1267.133 seconds including priming. Process launch, release verification and initial trainer construction precede that interval.

## Validation and selection

All 54 hourly and 3,240 event graphs were evaluated. Values are latent-mean absolute errors in minutes on the frozen retrospective validation split.

| Component | Selection MAE | Eligible support | Issue MAE |
|---|---:|---:|---:|
| Hourly arrival | 13.213212 | 41,181 visits / 82,099 issues | 17.214395 |
| Event arrival | 13.137591 | 47,109 visits / 128,136 issues | 13.393025 |
| Actual station H1 | 21.142212 | 37,321 rows | |
| Actual station H2 | 26.205379 | 37,318 rows | |
| Actual station H3 | 27.932256 | 37,298 rows | |

The recomputed selection score was **19.134342172016193 minutes**, using one quarter of each visit MAE and one sixth of each station MAE. This first eligible production checkpoint became best. The earlier pilot scored 26.212387 with identical support. The station H2 and H3 errors increased from 24.962122 and 25.110828 respectively, despite a lower composite. Monitor these separately. One epoch does not establish convergence, calibrated probabilities or generalization. Strict historical as-of validity remains unverified. Independent departure evidence is unavailable.

## Objective and schedule audit

Mean weighted objective 8.001595, range 4.083015–12.538460. The first and final updates were 10.136419 and 6.762507. Block means reduce the influence of individual shuffled graph draws.

| Updates | Mean total |
|---|---:|
| 1–25 | 8.980549 |
| 26–50 | 8.902998 |
| 51–75 | 8.487971 |
| 76–100 | 7.653873 |
| 101–125 | 7.553918 |
| 126–150 | 7.561906 |
| 151–175 | 7.343029 |
| 176–193 | 7.344538 |

| Mean normalized term | Value | Epoch 1 coefficient |
|---|---:|---:|
| Arrival | 3.758058 | 1 |
| Station | 4.042655 | 1 |
| Independent departure | 0 | 0 |
| Severe classification | 0.396278 | 0.5 |
| Hierarchy | 0.080624 | 0 |
| Severe agreement | 0.054867 | 0.05 |

All 193 totals reconciled to their weighted terms. The hierarchy diagnostic was computed but contributed zero as prescribed for epochs 1–3. Its coefficient starts at 0.02 in epoch 4 and reaches 0.10 in epoch 8. All logged rates matched the unchanged 9,650-step schedule. LR rose from 7.7720207e-7 to 0.00015, halfway through the 386-step warmup. The next scheduled rate would be 0.0001507772021. Peak 0.0003 remains at update 386 followed by cosine decay to 0.00003.

Gradient norm min/mean/max before clipping was 0.687909 / 1.769451 / 4.945776. After clipping it was 0.687909 / 0.985911 / 0.9999998. Norm clipping applied to 176/193 updates. No nonfinite failures in checked predictions, objectives, gradients, model parameters or final optimizer state.

## Resource and checkpoint evidence

GPU utilization averaged 54.42% over 113 training readings and 42.55% over 126 validation readings, with overall sampled maxima of 99% and 69°C. All 249 samples including setup succeeded. Peak CUDA allocation was 1,695.51 MiB and peak reservation 1,908 MiB. Peak process working set was 9.28 GiB. Sampled available RAM stayed above 37.13 GiB.

Cumulative cache hits were 106,462/116,908 (91.06%) for history nodes and 14,458/15,066 (95.96%) for station hours including priming. Training CPU history preparation averaged 888 ms per update, followed by supervision retrieval at 382 ms, query issuance 303 ms, alignment/collation 256 ms and graph loading 170 ms. Validation preparation spent 317.65 s on history and 162.56 s on graph construction. Producer work overlaps GPU execution. Validation consumed 52.8% of the epoch.

23 atomic writes took 8.04 s in total. They include initialization, 19 saves every ten updates through step 190, the pending-validation save at 193 and two validated files. Each write passed ZIP CRC and received a SHA-256. Periodic latest files rotate in place. Both final files are 26,372,011 bytes with the same SHA-256 because this was the first validation.

- [best.pt](../../artifacts/checkpoints/production/seed42/best.pt)
- [latest.pt](../../artifacts/checkpoints/production/seed42/latest.pt)

```
3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce
```

The read-only audit rehashed both, checked CRC, restored both through Production.resume and verified finite model and optimizer tensors, signature compatibility, sampler, schedule, step 193, next epoch 2, one completed validation, best score and zero stale epochs. No new update was executed. A resumed GPU trajectory may exhibit small numerical differences.

Assuming unchanged runtime, full validation every epoch and no early stopping, 50 epochs project to 16.92 h per seed, 16.58 h remaining for seed 42, or 50.75 h total across three seeds. Additional setup, restarts, external load, testing, baseline and ablation costs are excluded. Authorization remains limited to the completed epoch.
