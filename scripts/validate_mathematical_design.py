"""Check the Task 7 specification with frozen aggregates and small CPU identities."""

import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy import integrate, special
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ROOT / "data/graphs/rstgcn_v1"
REPORTS = ROOT / "reports/learning"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.validation.release import BOUNDS, Release, check, json_read, sha


def frozen_integrity():
    path = ROOT / "configs/data_layer_release.json"
    frozen = json_read(path)
    expected = "309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27"
    check(frozen["release_identifier"] == "dhstgn-data-rstgcn-v1"
          and frozen["release_status"] == "accepted_and_frozen" and sha(path) == expected,
          "Frozen release identity or acceptance digest differs")
    actual = Release(ROOT).verify(logical=True)
    for field, observed in (
        ("architecture_sha256", "architecture_sha256"), ("source_hashes", "sources"),
        ("upstream_release_manifests", "manifests"), ("configuration_sha256", "configs"),
        ("production_table_inventory", "tables"), ("upstream_metadata_sha256", "extra_metadata"),
    ):
        check(frozen[field] == actual[observed], f"Frozen inventory differs: {field}")
    for pin in frozen["validation_reports"].values():
        check(sha(ROOT / pin["path"]) == pin["sha256"], f"Frozen report differs: {pin['path']}")
    counts = {stage: len(tables) for stage, tables in actual["tables"].items()}
    check(sum(counts.values()) == 35 and sha(path) == expected, "Frozen table count or manifest differs")
    return {"release": frozen["release_identifier"], "status": frozen["release_status"],
            "manifest_sha256": expected, "architecture_sha256": actual["architecture_sha256"],
            "tables_by_stage": counts, "raw_files": len(actual["sources"]),
            "validation_reports": len(frozen["validation_reports"])}


def linear(a, b):
    return (a + 1) * b


def shape_and_parameter_checks(config, training):
    source = json_read(ROOT / "reports/data_audit/model_input_contract.json")
    contract = json_read(REPORTS / "tensor_input_contract.json")
    spec = config["input"]
    d, e = config["hidden_dim"], spec["edge_dim"]
    vocabs, mask_dims = {}, {}
    for kind, count in spec["node_widths"].items():
        item = contract["nodes"][kind]
        check(item["x"]["shape"][1] == count and item["x"]["columns"] == source["nodes"][kind]["x_order"],
              f"{kind} numeric order differs")
        mask_dims[kind] = {field: item[field]["shape"][1] for field in ("validity", "missing", "binary")}
        combined = count + spec["embeddings"]["node_type"]["width"] + spec["elapsed_time_embedding"]["output_dim"]
        for key, vocab in source["nodes"][kind]["categories"].items():
            rows = vocab["training_classes"] + 1
            check(spec["embeddings"][key]["rows"] == rows
                  and vocab["unknown_index"] == spec["unknown_category_index"] == 0
                  and set(vocab["frozen_mapping"].values()) == set(range(1, rows)), f"{key} vocabulary differs")
            vocabs[key] = {"rows": rows, "width": spec["embeddings"][key]["width"]}
            combined += vocabs[key]["width"]
        check(combined == spec["projection_widths"][kind], f"{kind} projection width differs")
    allowed_fusion = {"bottom_up": {"latest_observed_at", "scheduled_to_visit"},
                      "top_down": {"observed_train", "scheduled_train"}}
    for direction, allowed in allowed_fusion.items():
        check(set(config["hierarchical_fusion"][direction]) == allowed
              and allowed <= contract["relations"].keys(), "Fusion contains an unapproved relation")
    check(config["hierarchical_loss"]["require_complete_cohort"]
          and config["hierarchical_loss"]["cohort_view"] == "actual", "Primary hierarchy eligibility differs")
    check(set(spec["edge_widths"]) == contract["relations"].keys(), "Relation inventory differs")
    for relation, width in spec["edge_widths"].items():
        item = contract["relations"][relation]
        check(item["edge_attr"]["shape"][1] == width and item["edge_index"]["shape"] == [2, "edge_count"]
              and item["edge_attr"]["columns"] == source["relations"][relation]["edge_attr_order"],
              f"{relation} input layout differs")
        mask_dims[relation] = {field: item[field]["shape"][1] for field in ("validity", "missing", "binary")}
    for partition, expected in source["split_boundaries"].items():
        check(list(map(datetime.fromisoformat, training["partitions"][partition]))
              == list(map(datetime.fromisoformat, expected)), "Training partition differs")
    n_rel = len(spec["edge_widths"])
    shgt = config["shgt"]
    heads, k, f = shgt["heads"], shgt["head_dim"], shgt["feedforward_dim"]
    check(heads * k == d, "Attention heads do not tile latent width")
    q = config["queries"]
    h = q["horizon_embedding_dim"]
    check(q["train_input_dim"] == 2 * d + h + spec["edge_widths"]["scheduled_to_visit"]
          and q["station_input_dim"] == d + h and q["hidden_dims"] == [d, d], "Query projection shape differs")
    check(q["train_stop_steps"] == q["station_horizons_hours"] == [1, 2, 3], "Horizon set differs")
    temporal = config["temporal"]
    conv_layers = sum(len(temporal[name]["dilations"]) for name in ("recent", "daily", "weekly"))
    kernel = temporal["convolution_kernel_size"]
    attention = config["hierarchical_fusion"]["attention_dim"]
    dims = spec["elapsed_time_embedding"]
    components = {
        "categorical_and_type_embeddings": sum(item["rows"] * item["width"] for item in spec["embeddings"].values()),
        "elapsed_time_embedding": linear(dims["input_dim"], dims["output_dim"]),
        "node_projections_and_norms": sum(linear(width, d) + 2 * d for width in spec["projection_widths"].values()),
        "edge_projections": sum(linear(width, e) for width in spec["edge_widths"].values()),
        "shgt": shgt["layers"] * (2 * (d*d + linear(d, d) + linear(d, f) + linear(f, d) + 4*d)
                                  + n_rel * (2*d*d + heads*e + heads + d*e)),
        "regular_gated_temporal": conv_layers * (2 * (kernel*d*d + d) + 2*d),
        "event_recurrence": 2 * linear(2*d + 1, d) + 3*d,
        "temporal_branch_weights": 4 * (d + 1),
        "spatial_temporal_fusion": 2 * (linear(2*d, d) + 2*d),
        "bidirectional_hierarchical_fusion": 2 * (2*d*attention + 2*(e*attention + 1 + d*d)
                                                   + attention + linear(2*d, d) + 2*d),
        "query_horizon_embeddings": 6*h,
        "train_query_mlp": linear(q["train_input_dim"], d) + linear(d, d),
        "station_query_mlp": linear(q["station_input_dim"], d) + linear(d, d),
        "train_arrival_head": linear(d, 3),
        "station_delay_head": linear(d, 3),
        "severe_delay_head": linear(d, 1),
        "reported_departure_arithmetic": 0,
    }
    dwell = config["heads"]["train_departure"]["adaptive_dwell"]
    optional = linear(d, dwell["hidden_dim"]) + linear(dwell["hidden_dim"], len(dwell["outputs"]))
    return {"vocabularies": vocabs, "mask_widths": mask_dims, "components": components,
            "trainable_reported_delay": sum(components.values()), "adaptive_dwell_increment": optional,
            "trainable_future_adaptive_dwell": sum(components.values()) + optional}


def sparse_and_temporal_checks():
    # The first destination receives parallel occurrences and another relation.
    destination = torch.tensor([0, 0, 0, 1])
    logits = torch.tensor([[1000., -1000.], [1001., -999.], [999., -1001.], [5., -3.]], requires_grad=True)
    values = torch.arange(8, dtype=torch.float32).view(4, 2)
    outputs = []
    for row in range(3):
        take = destination == row
        if take.any():
            scores = logits[take]
            exp = (scores - scores.max(dim=0).values).exp()
            weights = exp / exp.sum(dim=0)
            torch.testing.assert_close(weights.sum(dim=0), torch.ones(2))
            outputs.append((weights * values[take]).sum(dim=0) + 7)
        else:
            outputs.append(torch.zeros(2))
    out = torch.stack(outputs)
    check(not out[2].any(), "Empty neighbourhood retained an output bias")
    out.square().sum().backward()
    check(torch.isfinite(logits.grad).all() and logits.grad[:3].abs().sum() > 0, "Sparse attention gradients differ")

    x = torch.arange(12, dtype=torch.float32).view(1, 1, -1)
    presence = torch.tensor([[[True, True, False, True, True, True, False, True, True, True, True, True]]])

    def causal(series):
        h = series * presence
        for dilation in (1, 2, 4):
            padded = F.pad(h, (2 * dilation, 0))
            candidate = F.conv1d(padded, torch.tensor([[[0.1, 0.2, 0.3]]]), bias=torch.ones(1), dilation=dilation)
            h = (h + candidate.tanh() * candidate.sigmoid()) * presence
        return h

    changed = x.clone()
    changed[..., 8:] += 10000
    before, after = causal(x), causal(changed)
    torch.testing.assert_close(before[..., :8], after[..., :8])
    check(not before[~presence].any() and 1 + 2 * sum((1, 2, 4)) == 15, "Temporal masking or receptive field differs")
    state = torch.tensor([-1., .3, 2.])
    present = torch.tensor([True, False, True])
    rates = F.softplus(torch.tensor([.1, .2, .3]))

    def event_step(gap, is_present):
        if not is_present:
            return state, torch.zeros_like(state)
        decay = state * (-rates * gap / 60).exp()
        proposal = (decay + torch.tensor([.1, .3, 1.])).tanh()
        result = F.layer_norm(.5 * (proposal + decay), (3,))
        return result, result

    absent_state, absent_output = event_step(10., present[1])
    check(torch.equal(absent_state, state) and not absent_output.any()
          and not torch.allclose(event_step(10., present[0])[0], event_step(120., present[2])[0]),
          "Irregular event recurrence or missingness differs")
    branch_mask = torch.tensor([False, True, False, True])
    scores = torch.tensor([1000., 1., 999., 2.])
    weights = torch.zeros_like(scores)
    weights[branch_mask] = scores[branch_mask].softmax(0)
    check(not weights[~branch_mask].any() and torch.isclose(weights.sum(), torch.tensor(1.)),
          "Masked branch normalization differs")
    empty = torch.zeros_like(branch_mask)
    fallback = state if not empty.any() else torch.zeros_like(state)
    check(torch.equal(fallback, state), "Empty branch must select the current representation")
    left, right = torch.tensor([-1., 2.], requires_grad=True), torch.tensor([3., -2.], requires_grad=True)
    gate = (left + right).sigmoid()
    (gate * left + (1 - gate) * right).square().sum().backward()
    check(left.grad.abs().sum() > 0 and right.grad.abs().sum() > 0, "Spatial or temporal gate has no gradient")
    return {"sparse_destination_head_normalization": "PASS", "parallel_and_empty_messages": "PASS",
            "causality_absence_and_receptive_field": "PASS", "irregular_gap_and_fallback": "PASS",
            "fusion_gradient_paths": "PASS"}


def probability_checks(design):
    bounds = design["heads"]["distribution_bounds"]
    loc = np.array(bounds["log_location"])
    scale = np.array(bounds["log_scale"])
    # Evaluate the stable FP32 formulas at both parameter endpoints and an ordinary case.
    y = torch.tensor([0., 1., 59., 60., 4336.])
    for mu0 in (*loc, 3.0):
        for sigma0 in (*scale, 0.6):
            for a0 in (-bounds["zero_logit_abs"], bounds["zero_logit_abs"], 0.0):
                a, mu, sigma = [torch.tensor(value, dtype=torch.float32, requires_grad=True)
                                for value in (a0, mu0, sigma0)]
                lp0, lp1 = F.logsigmoid(a), F.logsigmoid(-a)
                l = (torch.log(y[1:] - .5) - mu) / sigma
                u = (torch.log(y[1:] + .5) - mu) / sigma
                # Reflect right-tail intervals before taking the difference.
                larger = torch.special.log_ndtr(torch.where(l >= 0, -l, u))
                smaller = torch.special.log_ndtr(torch.where(l >= 0, -u, l))
                log_bin = larger + torch.log(-torch.expm1(smaller - larger))
                zero = torch.logaddexp(lp0, lp1 + torch.special.log_ndtr((math.log(.5) - mu) / sigma))
                loss = -(zero + (lp1 + log_bin).sum())
                loss.backward()
                check(torch.isfinite(loss) and all(torch.isfinite(t.grad) for t in (a, mu, sigma)), "Rounded NLL instability")
                p, p0 = torch.exp(lp1), torch.exp(lp0)
                pos_mean = torch.exp(mu + sigma.square() / 2)
                moment = p * pos_mean
                variance = p * pos_mean.square() * (torch.expm1(sigma.square()) + p0)
                severe = torch.exp(lp1 + torch.special.log_ndtr((mu - math.log(59.5)) / sigma))
                check(torch.isfinite(moment) and torch.isfinite(variance) and variance >= 0 and 0 <= severe <= 1,
                      "Moment or exceedance outside mathematical range")

    pi, mu, sigma = 0.37, 3.0, 0.6
    normalizer = integrate.quad(lambda z: math.exp(-z*z/2) / math.sqrt(2*math.pi), -np.inf, np.inf)[0]
    check(abs(pi + (1 - pi) * normalizer - 1) < 1e-12, "Continuous mixture does not normalize")
    fractional = torch.tensor([.25, 3.75, 35.125])
    z = (fractional.log() - mu)/sigma
    log_density = math.log1p(-pi) - fractional.log() - math.log(sigma) - .5*(z.square() + math.log(2*math.pi))
    check(torch.isfinite(log_density).all() and math.isfinite(math.log(pi)), "Fractional or zero station NLL differs")
    boundaries = special.ndtr((np.log(np.arange(10001) + .5) - mu) / sigma)
    masses = np.r_[pi + (1-pi)*boundaries[0], (1-pi)*np.diff(boundaries),
                   (1-pi)*special.ndtr((mu-math.log(10000.5))/sigma)]
    check(np.all(masses >= 0) and abs(masses.sum() - 1) < 1e-12, "Rounded mixture does not normalize")
    probability = np.linspace(.01, .99, 99)
    u = np.maximum(np.finfo(float).tiny, (probability-pi)/(1-pi))
    quantiles = np.where(probability <= pi, 0, np.exp(mu + sigma * special.ndtri(u)))
    check((np.diff(quantiles) >= 0).all() and (np.diff(np.maximum(0, np.ceil(quantiles-.5))) >= 0).all(),
          "Quantiles are not monotonic")
    check(abs(masses[60:].sum() - (1-pi)*special.ndtr((mu-math.log(59.5))/sigma)) < 1e-12,
          "Arrival bin model and severe threshold disagree")
    return {"continuous_and_rounded_normalization": "PASS", "finite_fp32_likelihood_moments_gradients": "PASS",
            "quantile_order_and_inclusive_severe_probability": "PASS", "largest_checked_reported_minutes": 4336}


def hierarchy_and_dwell_checks():
    deviations = np.array([2., 4., 10.])
    n = len(deviations)
    for rho in (0., .1, .5, 1.):
        covariance = np.outer(deviations, deviations) * rho + np.diag(deviations**2) * (1-rho)
        analytic = ((1-rho)*np.sum(deviations**2) + rho*np.sum(deviations)**2)/n**2
        check(np.linalg.eigvalsh(covariance).min() >= -1e-10 and analytic >= 0
              and abs(covariance.sum()/n**2 - analytic) < 1e-12, "Aggregate variance or PSD condition differs")
    loss_rows = torch.tensor([1., 2.], requires_grad=True)
    complete_and_valid = torch.tensor([False, False])
    loss_rows[complete_and_valid].sum().backward()
    check(not loss_rows.grad.any(), "Masked empty supervision produced gradients")
    scores = torch.tensor([1., 2., 3., 4., 5.], requires_grad=True)
    full_count = torch.tensor([2, 2, 0, 2, 2])
    matched_visits = torch.tensor([2, 1, 0, 2, 2])
    declared_full = torch.tensor([True, False, False, True, True])
    valid_target_and_members = torch.tensor([True, True, True, False, False])
    eligible = declared_full & (full_count > 0) & (matched_visits == full_count) & valid_target_and_members
    scores[eligible].mean().backward()
    check(scores.grad.tolist() == [1., 0., 0., 0., 0.], "Ineligible cohort contributed direct consistency")
    v = torch.tensor(4., requires_grad=True)
    m = torch.tensor(3., requires_grad=True)
    (m / (v.detach() + 1).sqrt()).backward()
    check(v.grad is None and m.grad > 0, "Uncertainty denominator leaked a gradient")

    def departure(arrival, scheduled, actual, *, applies=True):
        if not applies or scheduled is None or scheduled < 0 or actual < 0:
            return None
        return arrival + actual - scheduled

    values = [departure(20, 5, actual) for actual in (8, 2, 5)]
    check(values == [23, 17, 20] and departure(1, 5, 0) == -4, "Dwell arithmetic differs")
    check(departure(20, None, 8) is None and departure(20, 5, 8, applies=False) is None
          and departure(20, -5, 8) is None and departure(20, 5, -8) is None, "Dwell applicability mask differs")
    scheduled_arrival = datetime(2024, 9, 10, 23, 58)
    scheduled_departure = scheduled_arrival + timedelta(minutes=5)
    etd = scheduled_arrival + timedelta(minutes=28)
    check(etd.day == 11 and (etd-scheduled_departure).total_seconds()/60 == 23, "Midnight identity differs")
    check((scheduled_arrival + timedelta(days=2, minutes=5) - scheduled_arrival).total_seconds()/60 == 2885,
          "Dated multi-day arithmetic differs")
    sampled_positive_dwell = torch.exp(torch.tensor([-4., 7.]) + 1.25 * torch.tensor([-4., 4.]))
    check(torch.isfinite(sampled_positive_dwell).all() and (sampled_positive_dwell > 0).all(), "Invalid dwell support")
    arrival = torch.tensor(20., requires_grad=True)
    dwell_raw = torch.tensor(2., requires_grad=True)
    (arrival + torch.zeros_like(arrival)).backward()
    check(dwell_raw.grad is None and arrival.grad == 1, "Reported mode trained dwell")
    paired_arrival, paired_dwell = np.array([0., 10., 30., 40.]), np.array([0., 5., 7., 10.])
    residual = paired_dwell - 5
    cov = np.cov(paired_arrival, residual, ddof=0)[0, 1]
    check(abs(np.var(paired_arrival + residual) - np.var(paired_arrival) - np.var(residual) - 2*cov) < 1e-12,
          "Paired departure uncertainty identity differs")
    return {"covariance_psd_and_average_variance": "PASS", "empty_supervision_and_detached_floor": "PASS",
            "complete_cohort_only_gradient": "PASS",
            "dwell_delta_examples": values, "signed_departure_example": -4, "midnight_multi_day_and_masks": "PASS",
            "frozen_dwell_gradient_and_paired_uncertainty": "PASS"}


def history_and_coverage(config, task6):
    temporal = config["temporal"]
    event = pl.read_parquet(GRAPHS / "dynamic/event_cutoff_index.parquet", columns=["cutoff_minute"])
    cutoffs = event["cutoff_minute"].to_numpy()
    update = pl.read_parquet(GRAPHS / "dynamic/train_node_updates.parquet",
                             columns=["state_start", "active_until", "run_index"])
    starts, ends, runs = (update[name].to_numpy() for name in ("state_start", "active_until", "run_index"))
    check(np.all(starts[:-1] <= starts[1:]), "Run states are not ordered")
    span = (update.group_by("run_index").agg((pl.col("active_until").max()
                                              - pl.col("state_start").min()).alias("span"))["span"])
    weekly_step = temporal["weekly"]["stride_minutes"]
    check(span.max() + 59 < weekly_step, "Weekly run history requires a fuller interval overlap check")
    cache = {}

    def active(minute):
        if minute not in cache:
            size = np.searchsorted(starts, minute, side="right")
            keys = runs[:size][ends[:size] > minute]
            cache[minute] = np.unique(keys)
            check(len(cache[minute]) == len(keys), f"Duplicate active candidate run at {minute}")
        return cache[minute]

    def history(minute):
        anchor = minute // 60 * 60
        answer = {}
        for name in ("recent", "daily", "weekly"):
            step, length = temporal[name]["stride_minutes"], temporal[name]["length"]
            latest = anchor if name == "recent" and minute != anchor else anchor - step
            answer[name] = [latest-i*step for i in range(length-1, -1, -1) if latest-i*step >= 0]
        right = np.searchsorted(cutoffs, minute, side="left")
        answer["event"] = cutoffs[max(0, right-temporal["event"]["length"]):right].tolist()
        check(all(t < minute for values in answer.values() for t in values), "History includes issue/future cutoff")
        return answer

    def snapshot(minute):
        current = active(minute)
        history_points = history(minute)
        branches, past = {}, []
        for name, points in history_points.items():
            by_time = [active(t) for t in points]
            keys = np.unique(np.concatenate(by_time)) if by_time else np.empty(0, dtype=runs.dtype)
            past.extend(by_time)
            branches[name] = {"steps": len(points), "offset_minutes": [t-minute for t in points],
                              "current_runs_with_history": int(np.isin(current, keys).sum()),
                              "current_run_present_cells": sum(int(np.isin(current, keys).sum()) for keys in by_time)}
        union = np.unique(np.concatenate(past)) if past else np.empty(0, dtype=runs.dtype)
        return {"current_runs": len(current), "history_run_union": len(union), "branches": branches}

    totals, sampled, event_grid = {}, {}, {}
    for split, (left, right) in BOUNDS.items():
        aggregate = {name: {"cutoffs_with_history": 0, "steps": 0, "max_steps": 0, "current_run_hits": 0}
                     for name in ("recent", "daily", "weekly", "event")}
        active_count = 0
        points = range(left, right, 60)
        for minute in points:
            item = snapshot(minute)
            active_count += item["current_runs"]
            for name, record in item["branches"].items():
                row = aggregate[name]
                row["cutoffs_with_history"] += int(record["steps"] > 0)
                row["steps"] += record["steps"]
                row["max_steps"] = max(row["max_steps"], record["steps"])
                row["current_run_hits"] += record["current_runs_with_history"]
        totals[split] = {"hourly_cutoffs": len(points), "active_run_cutoff_pairs": active_count, "branches": aggregate}
        section = cutoffs[(cutoffs >= left) & (cutoffs < right)]
        available = dict.fromkeys(aggregate, 0)
        for minute in section:
            for name, points in history(int(minute)).items():
                available[name] += int(bool(points))
        event_grid[split] = {"cutoffs": len(section), "cutoffs_with_history": available}
    for row in task6["sampled_cutoffs"]:
        minute = row["cutoff_minute"]
        sample = snapshot(minute)
        check(sample["current_runs"] == row["nodes"]["train_node"][0], "Active run scan disagrees with Task 6")
        sampled[f"{row['family']}:{minute}"] = sample
    irregular = history(22)["event"]
    check(irregular == [6, 9, 11, 21], "Irregular event cutoffs changed")
    hierarchy = (pl.scan_parquet(GRAPHS / "supervision/hierarchical_alignment.parquet")
                 .group_by("view", "split", "horizon_hours").agg(
                     pl.len().alias("available"), pl.col("full_cohort_alignment").sum().alias("full"),
                     pl.col("partial_cohort_alignment").sum().alias("partial"),
                     ((pl.col("full_station_target_member_count") == 1)
                      & pl.col("full_cohort_alignment")).sum().alias("full_singleton"))
                 .sort("view", "split", "horizon_hours").collect().to_dicts())
    return {"hourly_identity_availability": totals, "event_clock_availability": event_grid,
            "sampled_anchors": sampled, "hierarchy_coverage": hierarchy,
            "run_activity_span_max_minutes": span.max(), "same_run_weekly_overlap_possible": False,
            "irregular_event_example": {"anchor_minutes": 22, "cutoff_minutes": irregular}}


def feasibility(config, parameters, observed, task6):
    d = config["hidden_dim"]
    sample = next(row for row in task6["sampled_cutoffs"] if row["cutoff_minute"] == 11580)
    sizes = observed["sampled_anchors"]["hourly_joint:11580"]
    train, station = sizes["current_runs"], sample["nodes"]["station_node"][0]
    nodes = train + station
    edge_count = {key: shape[0] for key, shape in sample["edges"].items()}
    edges = sum(edge_count.values())
    timeline = sum(branch["steps"] for branch in sizes["branches"].values())
    full_union = sizes["history_run_union"]
    raw_dense = timeline * (train*96 + station*101) * 4
    raw_union = timeline * (full_union*96 + station*101) * 4
    temporal_bytes = timeline * nodes * d * 4
    convolution_steps = sum(sizes["branches"][name]["steps"] * len(config["temporal"][name]["dilations"])
                            for name in ("recent", "daily", "weekly"))
    conv_one = convolution_steps * nodes * d * 4
    attention_one = edges * d * 4
    p = parameters["trainable_reported_delay"]
    return {"reference_cutoff_minute": 11580, "nodes": {"train": train, "station": station}, "edges": edge_count,
            "train_queries": sample["supervision"]["train"], "station_queries_per_primary_view": 3*station,
            "timeline_steps": timeline, "history_run_union": full_union,
            "fp32_bytes": {"current_x_and_edge_attr": sample["numerical_tensor_bytes"],
                           "raw_history_full_union": raw_union, "raw_history_current_axis": raw_dense,
                           "projected_history_current_axis": temporal_bytes,
                           "one_attention_edge_value_buffer": attention_one,
                           "one_attention_score_buffer": edges * config["shgt"]["heads"] * 4,
                           "one_activation_per_regular_layer_position": conv_one,
                           "parameter_weights": p*4, "parameter_gradients": p*4, "adamw_moments": p*8},
            "regular_tcn_forward_dense_mac": 2 * config["temporal"]["convolution_kernel_size"] * d*d *
                                               nodes * convolution_steps,
            "supervision_benchmark_ms": task6["runtime"]["supervision_retrieval_and_conversion"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write standalone Task 7 validation evidence")
    args = parser.parse_args()
    torch.set_num_threads(4)
    read_config = lambda name: yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
    design = read_config("model_design.yaml")
    training = read_config("training_initial.yaml")
    task6 = json_read(REPORTS / "task6_environment_report.json")
    integrity = frozen_integrity()
    parameters = shape_and_parameter_checks(design, training)
    checks = sparse_and_temporal_checks() | probability_checks(design) | hierarchy_and_dwell_checks()
    observed = history_and_coverage(design, task6)
    result = {"validation_kind": "read_only_release_and_standalone_mathematics",
              "specifications": {"architecture": "reports/learning/mathematical_design.md",
                                 "tensor_shapes": "reports/learning/model_tensor_shapes.md",
                                 "departure": "reports/learning/unified_dwell_specification.md",
                                 "protocol": "reports/learning/experimental_protocol.md",
                                 "feasibility": "reports/learning/complexity_and_feasibility.md"},
              "model_config": design, "training_config": training,
              "checks": checks, "parameters": parameters, "observed_availability": observed,
              "feasibility": feasibility(design, parameters, observed, task6), "integrity": integrity}
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS dimensions, numerical checks, {parameters['trainable_reported_delay']:,} RSTGCN parameters")
    print(f"PASS frozen table fingerprints {integrity['tables_by_stage']} and architecture {integrity['architecture_sha256']}")


if __name__ == "__main__":
    main()
