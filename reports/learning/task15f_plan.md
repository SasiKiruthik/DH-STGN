# Task 15F · Selected component ablations

Task 15E is formally accepted. The [Task 7 protocol](experimental_protocol.md) and the user's Option A correction govern this run. Use the locked [Task 15D](task15d_evaluation.md) A0 predictions and selected production checkpoints as the reference. Never initialize from production weights.

| ID | Sole experimental change | Trainable parameters |
|---|---|---:|
| A1 | Freeze the edge encoder and zero and freeze bias-free edge score, value and hierarchical projections. Preserve relation biases, edge instances and raw scheduled query features. | 2,111,239 |
| A3 | Remove six sigmoid gate convolutions. Keep the tanh filters, causal padding, dilation, residuals, masks, normalization and irregular branch. | 1,876,263 |
| A8 | Disable and freeze both hierarchical exchanges with the accepted direction switches. Keep SHGT and the consistency penalty. | 1,999,011 |
| A9 | Use off for zero hierarchical coefficient throughout. | 2,171,943 |
| A10 | Use plain_mean for Huber on mean discrepancy at fixed one-minute scale, without normalization by uncertainty or variance matching. | 2,171,943 |

Every variant retains four heads, probabilistic likelihood training, unified dwell, NLL, CRPS, PICP and MPIW. A1 and A8 each remove grouped mechanisms. A10 jointly changes two parts of regularization. These tests cannot separately attribute every design choice.

Each seed starts with the production RNG sequence and fresh weights. Sequential seeds 42, 123, 2026 use 193 updates of two hourly and two event graphs, physical batch one, primed cache, production optimizer, clipping, 9,650-step scheduler, validation on 3,294 graphs and patience eight. Checkpoint every ten updates and on boundaries. Only selected checkpoints enter matched evaluation.

The pilot used the first seed-42 update group and no optimizer step. Pilot JSON under artifacts/results/task15f records GPU peaks, timing, loss, norm, code and integrity. Planning estimates using serial preparation plus compute and 634.821 s historical validation were 189 h at 28 epochs per run and 338 h at 50. Startup costs and cache overlap limit extrapolation.

## Reproduction from the project root

Use a fresh output directory for reproduction. Run fit once at a time. Resume an interrupted fit using the same fit command, retaining the pilot and training directories. The completion script can wait for a live training process with -TrainerId. Do not launch a second copy while a worker is active.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.ablate15f pilot
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_ablate15f.py --tb=short -p no:cacheprovider
.\.venv\Scripts\python.exe -X utf8 -B -u -m scripts.ablate15f fit
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File scripts\finish15f.ps1
```

The last command checks terminal records then runs scripts.evaluate15f and scripts.report15f. Each variant shares graph staging across its three seeds. Checkpoints, validation and update JSONL, GPU telemetry and test artifacts remain under artifacts/results/task15f. The final report must await all stages.

After evaluation and report generation, run the full suite and the study-specific offline reconciliation.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp="$env:TEMP\dhstgn15f-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -B -m scripts.close15f
```
