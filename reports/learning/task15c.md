# Task 15C · Independent seed replication

Each column uses the epoch selected by composite validation MAE. Sample SD uses two degrees of freedom. These descriptive results cover validation only.

| Validation MAE (min) | 42 | 123 | 2026 | Mean | Sample SD |
|---|---|---|---|---|---|
| hourly | 8.272792 | 8.285689 | 9.202194 | 8.586892 | 0.532906 |
| event | 8.034306 | 8.113264 | 8.903976 | 8.350515 | 0.480934 |
| H1 | 13.041312 | 12.827280 | 14.128851 | 13.332481 | 0.697930 |
| H2 | 20.439940 | 20.202372 | 21.724219 | 20.788844 | 0.818722 |
| H3 | 23.776403 | 24.021577 | 24.488861 | 24.095614 | 0.361953 |
| score | 13.619717 | 13.608276 | 14.583531 | 13.937175 | 0.559790 |

## Seed 42

[Learning curves](task15b_curves.svg) · [Epoch metrics](task15b_epochs.csv) · [Measurements](task15b_measurements.json)

28 epochs, 5,404 updates, 21,616 training graphs and 92,232 validation graphs. Stopped with 8/8 stale epochs (patience exhausted). Epoch 20 scored 13.619717025 minutes. The terminal score was 13.889210612.

| Epoch | hourly | event | H1 | H2 | H3 | score |
|---|---|---|---|---|---|---|
| 1 | 13.213212 | 13.137591 | 21.142212 | 26.205379 | 27.932256 | 19.134342 |
| 20 | 8.272792 | 8.034306 | 13.041312 | 20.43994 | 23.776403 | 13.619717 |
| 28 | 8.502785 | 8.319779 | 12.609932 | 20.854235 | 24.63725 | 13.889211 |

### Objective and gradient stability

Terms are per-update epoch means before weighting, except total loss. The independent departure term stayed zero under unified dwell.

| Term | First | Selected | Terminal |
|---|---|---|---|
| loss | 8.001595 | 6.371729 | 6.393545 |
| arrival | 3.758058 | 2.829135 | 2.882163 |
| station | 4.042655 | 3.477946 | 3.447001 |
| hierarchy | 0.08062388 | 0.1379725 | 0.1407266 |
| severe_classification | 0.3962781 | 0.1015846 | 0.1004932 |
| severe_probability_consistency | 0.05486723 | 0.001179814 | 0.001222729 |

Clipping affected 5,387/5,404 updates (99.69%). Mean norm changed from 5.0936 before clipping to 0.9995 afterward. Maximum pre-clipping norm was 49.297. The update audit found no nonfinite losses or norms.

### Time and resources

Training took 16783.99 s and validation took 18251.30 s. Active epoch windows totaled 35050.60 s including boundary overhead. Priming took 100.48 s separately. Mean sampled GPU utilization was 45.0% with peak 70 °C and 0 sampling errors. Peak allocated and reserved VRAM were 1.66 and 1.86 GiB. Peak process RAM was 9.51 GiB with minimum available RAM 35.92 GiB. History and station cache hits were 91.18% and 99.84%.

### Verified checkpoints

- `artifacts/checkpoints/production/seed42/best.pt`  
  `993bc25d8c2c28ca12fc21be9d55c4b08e630915956125e0c3fd009034273e70`
- `artifacts/checkpoints/production/seed42/latest.pt`  
  `b5a5a4dee66694fe5b7156325002f4458d47da7b9229c23e57573c04cc5cf454`

## Seed 123

[Learning curves](task15c_seed123_curves.svg) · [Epoch metrics](task15c_seed123_epochs.csv) · [Measurements](task15c_seed123_measurements.json)

34 epochs, 6,562 updates, 26,248 training graphs and 111,996 validation graphs. Stopped with 8/8 stale epochs (patience exhausted). Epoch 26 scored 13.608276287 minutes. The terminal score was 14.027882661.

| Epoch | hourly | event | H1 | H2 | H3 | score |
|---|---|---|---|---|---|---|
| 1 | 13.19148 | 13.004538 | 20.002852 | 24.615078 | 26.758952 | 18.445152 |
| 26 | 8.285689 | 8.113264 | 12.82728 | 20.202372 | 24.021577 | 13.608276 |
| 34 | 8.473635 | 8.294843 | 12.81048 | 21.029017 | 25.175082 | 14.027883 |

### Objective and gradient stability

Terms are per-update epoch means before weighting, except total loss. The independent departure term stayed zero under unified dwell.

| Term | First | Selected | Terminal |
|---|---|---|---|
| loss | 8.135791 | 6.346962 | 6.274642 |
| arrival | 3.865808 | 2.825341 | 2.775208 |
| station | 4.063656 | 3.457617 | 3.437063 |
| hierarchy | 0.08178427 | 0.1427426 | 0.1443701 |
| severe_classification | 0.4071393 | 0.09934877 | 0.09575141 |
| severe_probability_consistency | 0.05516513 | 0.001100574 | 0.001169052 |

Clipping affected 6,536/6,562 updates (99.60%). Mean norm changed from 5.7027 before clipping to 0.99952 afterward. Maximum pre-clipping norm was 99.642. The update audit found no nonfinite losses or norms.

### Time and resources

Training took 20500.69 s and validation took 22575.74 s. Active epoch windows totaled 43097.51 s including boundary overhead. Priming took 49.58 s separately. Mean sampled GPU utilization was 44.8% with peak 69 °C and 0 sampling errors. Peak allocated and reserved VRAM were 1.65 and 1.83 GiB. Peak process RAM was 9.30 GiB with minimum available RAM 35.81 GiB. History and station cache hits were 91.19% and 99.88%.

### Verified checkpoints

- `artifacts/checkpoints/production/seed123/best.pt`  
  `39148029a4859ffc05a4fbf1c6813c2b7510f34bcda98f34c78c22c18532529b`
- `artifacts/checkpoints/production/seed123/latest.pt`  
  `c312a96cecfbbaf64db4da7334c37b460467a9469a85b24f45d47cd5b722ed21`

## Seed 2026

[Learning curves](task15c_seed2026_curves.svg) · [Epoch metrics](task15c_seed2026_epochs.csv) · [Measurements](task15c_seed2026_measurements.json)

22 epochs, 4,246 updates, 16,984 training graphs and 72,468 validation graphs. Stopped with 8/8 stale epochs (patience exhausted). Epoch 14 scored 14.583530913 minutes. The terminal score was 15.265553331.

| Epoch | hourly | event | H1 | H2 | H3 | score |
|---|---|---|---|---|---|---|
| 1 | 14.183109 | 13.603015 | 20.303051 | 24.731064 | 25.866353 | 18.763276 |
| 14 | 9.202194 | 8.903976 | 14.128851 | 21.724219 | 24.488861 | 14.583531 |
| 22 | 9.544123 | 9.144889 | 15.125633 | 22.938946 | 25.495224 | 15.265553 |

### Objective and gradient stability

Terms are per-update epoch means before weighting, except total loss. The independent departure term stayed zero under unified dwell.

| Term | First | Selected | Terminal |
|---|---|---|---|
| loss | 8.022631 | 6.652471 | 6.716045 |
| arrival | 3.770373 | 2.997806 | 3.033369 |
| station | 4.04494 | 3.583506 | 3.608441 |
| hierarchy | 0.085558 | 0.1451024 | 0.1522009 |
| severe_classification | 0.4085807 | 0.1131572 | 0.1178771 |
| severe_probability_consistency | 0.0605444 | 0.00140401 | 0.001530756 |

Clipping affected 4,224/4,246 updates (99.48%). Mean norm changed from 144.68 before clipping to 0.99927 afterward. Maximum pre-clipping norm was 3550.6. The update audit found no nonfinite losses or norms.

### Time and resources

Training took 13305.54 s and validation took 14339.40 s. Active epoch windows totaled 27658.27 s including boundary overhead. Priming took 47.53 s separately. Mean sampled GPU utilization was 45.4% with peak 70 °C and 0 sampling errors. Peak allocated and reserved VRAM were 1.65 and 1.79 GiB. Peak process RAM was 10.82 GiB with minimum available RAM 34.92 GiB. History and station cache hits were 91.18% and 99.81%.

### Verified checkpoints

- `artifacts/checkpoints/production/seed2026/best.pt`  
  `813784f75c11dedd0525a0a3c30d7fdd8ce5835e180052d81901a97633c77673`
- `artifacts/checkpoints/production/seed2026/latest.pt`  
  `20f87b4798a7bd7605ac10ff453f005a4bdafd82a49ec49bb7ea35dc86bae383`


## Execution and review

The initial preflight stopped before training on an incorrect log inventory path. After correction, the independent check and detached preflight passed. The successful launcher ran from 14 December 2026 at 22:26:15 IST to 15 December at 18:10:01 IST (19 h 43 min 46 s). Seed 123 took 11 h 59 min 43 s of process time. Its audit passed before seed 2026 began at 10:27:19 IST. Seed 2026 took 7 h 42 min 17 s. See [launcher](../../scripts/run15c.ps1) and local logs under artifacts/results/task15c/production. One-shot command used from the project root, retained for provenance only.

```powershell
Start-Process -FilePath powershell.exe -WindowStyle Hidden -WorkingDirectory F:\DH-STGN -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File F:\DH-STGN\scripts\run15c.ps1' -PassThru
```

The regression suite passed 229 tests with one warning. Both fresh initializations used 2,171,943 trainable parameters and the accepted four heads with FP32 model and FP64 likelihood. The production fingerprint remained b088769ec9f9143ce3b756d53b4343d69d4201b31f9d85b9d46cf56d051d9a65. The [audit](../../scripts/audit15c.py) checked the 9,650-step schedule, hierarchy coefficients, two hourly and two event graphs per update at batch size one, checkpoint cadence every ten updates, 3,294 graphs per validation, selection and patience. Both new checkpoint pairs passed archive, SHA-256, model and optimizer recovery checks. Seed 42 was checked by hash only and never resumed. Final release verification passed for five raw files, 35 tables and supporting pins. Release SHA-256 was 309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27.

Arrival, station, severe classification and severe agreement losses fell between the first and selected epochs for every seed. Raw hierarchy loss increased across those same observations. Seed 123 continued reducing training loss after selection while H2 and H3 worsened. Seed 2026 had higher selected MAE on every component than both other runs. Its pre-clipping norm exceeded 100 on 1,483 updates and 1,000 on 60. At step 3,940 the maximum 3,550.625 clipped to 0.99999994 with finite loss 8.2580. Neither other run reached 100. Frequent clipping alone obscures this difference in magnitude. These observations do not establish causation.

**Recommendation for Task 15D** Proceed to review under the locked protocol, retaining all three selected checkpoints. Examine the seed-2026 gradient distribution in the existing logs before further execution. No tuning, held-out evaluation, baselines or ablations were performed. Separate approval is required. Three seeds support descriptive variability only.

