"""Summarize audited validation runs without opening any model or dataset."""
import json
from statistics import mean, stdev
from scripts.plot15b import BASE, render
from src.validation.release import sha

KEYS = ["hourly","event","H1","H2","H3","score"]
TERMS = ["loss","arrival","station","hierarchy","severe_classification","severe_probability_consistency"]


def save(name, text):
    with (BASE/name).open("x",encoding="utf8") as out:
        out.write(text+"\n")


def table(keys, rows):
    return "\n".join(["| "+" | ".join(keys)+" |","|"+"---|"*len(keys),
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def main():
    selected = {}
    reports = {}
    for seed in (42,123,2026):
        prefix = "task15b" if seed==42 else f"task15c_seed{seed}"
        data = json.loads((BASE/f"{prefix}_measurements.json").read_text())
        directory = BASE.parents[1]/"artifacts/checkpoints/production"/f"seed{seed}"
        for name, digest in data["log_hashes"].items():
            assert sha(directory/name)==digest
        checks = []
        for name, record in data["files"].items():
            assert sha(directory/name)==record["sha256"]
            checks.append(f'- `{directory.relative_to(BASE.parents[1]).as_posix()}/{name}`  \n  `{record["sha256"]}`')
        rows = data["epochs"]
        pick = selected[seed] = rows[data["selected"]-1]
        assert pick["score"]==data["best"]==min(x["score"] for x in rows)
        last = rows[-1]
        n = last["step"]
        clips = sum(x["clip_count"] for x in rows)
        stop = "patience exhausted" if data["early_stopped"] else "epoch limit"
        if seed!=42:
            svg = render(data).replace("Seed 42",f"Seed {seed}").replace("seed 42",f"seed {seed}")
            save(prefix+"_curves.svg",svg)
        reports[seed] = f"""## Seed {seed}

[Learning curves]({prefix}_curves.svg) · [Epoch metrics]({prefix}_epochs.csv) · [Measurements]({prefix}_measurements.json)

{len(rows)} epochs, {n:,} updates, {4*n:,} training graphs and {3294*len(rows):,} validation graphs. Stopped with {data['stale']}/8 stale epochs ({stop}). Epoch {pick['epoch']} scored {pick['score']:.9f} minutes. The terminal score was {last['score']:.9f}.

{table(["Epoch",*KEYS], [[r["epoch"],*[round(r[k],6) for k in KEYS]] for r in (rows[0],pick,last)])}

### Objective and gradient stability

Terms are per-update epoch means before weighting, except total loss. The independent departure term stayed zero under unified dwell.

{table(["Term","First","Selected","Terminal"],[[k,*[f"{r[k]:.7g}" for r in (rows[0],pick,last)]] for k in TERMS])}

Clipping affected {clips:,}/{n:,} updates ({clips/n:.2%}). Mean norm changed from {mean(r['norm'] for r in rows):.5g} before clipping to {mean(r['clipped'] for r in rows):.5g} afterward. Maximum pre-clipping norm was {max(r['max_norm'] for r in rows):.5g}. The update audit found no nonfinite losses or norms.

### Time and resources

Training took {data['train_s']:.2f} s and validation took {data['validation_s']:.2f} s. Active epoch windows totaled {data['seconds']:.2f} s including boundary overhead. Priming took {data['priming_s']:.2f} s separately. Mean sampled GPU utilization was {data['gpu_util']:.1f}% with peak {data['peak_temp']} °C and {data['gpu_errors']} sampling errors. Peak allocated and reserved VRAM were {data['peak_bytes']['allocated_peak']/2**30:.2f} and {data['peak_bytes']['reserved_peak']/2**30:.2f} GiB. Peak process RAM was {data['ram_max']:.2f} GiB with minimum available RAM {data['free_min']:.2f} GiB. History and station cache hits were {data['history_hits']:.2%} and {data['station_hits']:.2%}.

### Verified checkpoints

"""+"\n".join(checks)
    stats = {k:dict(mean=mean(r[k] for r in selected.values()),sample_sd=stdev(r[k] for r in selected.values())) for k in KEYS}
    save("task15c_summary.json",json.dumps(dict(selected=selected,statistics=stats),indent=2,allow_nan=False))
    summary = table(["Validation MAE (min)","42","123","2026","Mean","Sample SD"],
                    [[k,*[f"{v:.6f}" for v in [*(r[k] for r in selected.values()),*stats[k].values()]]] for k in KEYS])
    save("task15c.md","# Task 15C · Independent seed replication\n\nEach column uses the epoch selected by composite validation MAE. Sample SD uses two degrees of freedom. These descriptive results cover validation only.\n\n"+summary+"\n\n"+"\n\n".join(reports.values()))
    print(summary)


if __name__=="__main__":
    main()
