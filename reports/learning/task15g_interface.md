# A0 inference contract and reproducibility

This describes the existing Python interface. No application, live feed, service endpoint or application checkpoint is selected. Use [the manifest](../../configs/learning_layer_release.json) for identities and [the mathematical design](mathematical_design.md) for the equations.

## Snapshot to predictions

1. Bind a snapshot to the frozen feature contract and vocabulary. Resolve candidate_run_id and train_number through run_index and service_index. A displayed train number alone cannot identify a run. Use station_index for global stations. Preserve the mapping from source IDs to frozen indices. Local node indices are specific to one graph.
2. Use the existing GraphLoader and adapter as in [evaluate_dhstgn.py](../../scripts/evaluate_dhstgn.py). Convert get_graph_snapshot(cutoff_minute, family) with the frozen tensor adapter. Retain the snapshot identity, cutoff timestamp, integer minute, split and hourly_joint or event_driven family. Preserve both node types, presence masks, all six directed relation stores, edge attributes, parallel scheduled visits and order. Use only cutoff-known inputs, original training transformations and missingness indicators.
3. Prepare history with history.prepare(graph, restrict_runs=False) and issue rows with ForecastIssuer.issue(graph). Preserve aligned histories, time masks and candidate clocks. IssuedForecasts carries identities, train, station and timing. Train rows include sample_id, run_index, service_index, target_schedule_row, target_station_index, station_step and cutoff_minute. Steps 1–3 are scheduled visits, not elapsed hours. Station rows are issued at hourly cutoffs for present stations. Horizon h covers the half-open hour starting at cutoff plus h−1 hours. Retain target_hour, horizon_hours and station_index.
4. Strict-load the validation-selected state for a specified seed into DHSTGN(contract, DESIGN), then use eval mode and torch.inference_mode(). Move graph, history and issued rows to the same device. The existing call model(graph, history, issued) returns ForecastPredictions with issued rows and heads. Keep row ordering. Preserve checkpoint digest, seed, cutoff, request family, target keys and prediction generation time separately. The generation time must be supplied by an eventual caller.
5. Use heads.arrival and heads.station for zero_logit, mu and sigma. The zero mass is sigmoid(zero_logit). The positive part is lognormal with log-space location and scale in the minute-based model. Point reporting uses latent_moments().mean. interval(reported=True) gives reported train quantiles and interval() gives continuous station quantiles, including the median and central 90% limits. Preserve FP64 likelihood calculations, reported train discretization and the zero atom.
6. heads.departure.distribution shares arrival under unified dwell. Use heads.departure.candidate_timing(arrival_mean). ETA adds arrival delay to the scheduled arrival. ETD adds scheduled dwell to valid ETA. With zero added dwell the departure delay equals arrival delay. Honor eta_valid and etd_valid independently, including scheduled-time validity, missing dwell and terminal masks. Masked clock placeholders must never be rendered as observed zeros.
7. heads.severe.logit.double().sigmoid() gives the direct probability. heads.severe.arrival_probability gives the distribution-derived probability. Keep these separate. The benchmark uses a 60-minute severe threshold and a 0.5 decision cutoff. Keep the row eligibility and presence masks. Train arrival, departure and severe supervision masks, realized station cohorts and hierarchy completeness belong only to retrospective scoring. Never supply outcomes to inference.

## Requirements and blockers

Use the archived Windows environment, FP32 weights and original PyTorch/PyG graph operations. The benchmark used a Quadro P5000 with 16 GiB VRAM and four CPU threads, batch one. [Task 15D](task15d_evaluation.md) gives measured RAM, VRAM and timing. These observations establish neither minimum hardware nor service latency guarantees. Offline EvaluationInputs and the evaluation CLI include retrospective tables and CUDA calls. They are unsuitable as a live ingestion API. A verified historical availability feed, real-time graph and history construction, identifier reconciliation, clock provenance, independent dwell supervision and operational validation remain outstanding. The eventual checkpoint policy requires a separate validation-based decision.

## Reproduction boundaries

From the repository root, the following read-only command checks the release, strict CPU checkpoint loading, inventories and dataset. It does not execute a forward pass.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.freeze15g check
```

The legacy Store.fingerprint includes every file directly under configs. The new manifest changes that directory digest. The release checker reconstructs the accepted pre-manifest digest over all source files and all original configurations, excluding only the manifest itself, then checks the manifest separately against the detached integrity record. No original expected hash has changed. Legacy training resume and scripts that assert the old digest require a separate pre-freeze reproduction workspace containing the original sources and configs without the new release manifest. Leave this release intact.

For provenance only, the following commands describe the archived full evaluation sequence in a separate pre-manifest workspace with fresh Task 15D output paths, original selected states and frozen inputs. The first command is the two-snapshot training-split inference preflight required by the second. The reducer writes its own reports. None of these three commands belongs to release verification.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.evaluate_dhstgn --split train
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.evaluate_dhstgn --split test
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.report15d
```

See the [baseline commands](task15e_baseline_comparison.md), [ablation commands](task15f_plan.md) and [locked scoring rules](task15d_lock.md). Reproduction commands were inspected without repeating completed experiments.
