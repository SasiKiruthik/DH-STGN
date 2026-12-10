from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import yaml

from src.data_preparation.chronological_splitting import Grid, crossing_runs
from src.data_preparation.feature_normalization import FeatureFit, numeric_columns
from src.data_preparation.feature_validation import field_roles, read_json, verify_inputs
from src.data_preparation.station_features import context_columns, hourly_arrivals
from src.data_preparation.target_construction import severe_target, station_targets
from src.data_preparation.temporal_features import calendar
from src.data_preparation.train_features import delay_changes, history_events, train_statistics


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/feature_engineering.yaml").read_text(encoding="utf-8"))
GRID = Grid.from_config(CONFIG)


def test_task2_integrity_gate():
    actual = verify_inputs(ROOT, CONFIG)
    assert len(actual["raw"]) == 5 and len(actual["interim"]) == 4
    assert actual["preprocessing_manifest_sha256"] == CONFIG["task2_manifest_sha256"]
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        verify_inputs(ROOT, CONFIG | {"task2_manifest_sha256": "0" * 64})


def test_cutoff_extent_boundaries_and_horizons():
    cutoffs = GRID.cutoff_index()
    assert cutoffs.height == 720
    assert cutoffs.row(719) == (719, datetime(2024, 9, 30, 23), "test")
    assert cutoffs["split"].value_counts().sort("split")["count"].to_list() == [168, 112, 386, 54]
    intervals, purged = GRID.intervals()
    assert len(purged) == 9
    assert intervals.height == 3 * 552 - 9
    assert intervals.filter(pl.col("prediction_cutoff") == datetime(2024, 9, 24, 1))["horizon_hours"].to_list() == [1]
    assert intervals.filter((pl.col("prediction_cutoff") == datetime(2024, 9, 24, 2)) & (pl.col("horizon_hours") == 3))[
        "target_interval_start"].item() == datetime(2024, 9, 24, 4)


def test_cyclical_encodings_and_weekday_convention():
    frame = pl.DataFrame({"time": [datetime(2024, 9, 1, 6), datetime(2024, 9, 2, 12)]}).select(calendar("time"))
    assert frame["day_of_week"].to_list() == [6, 0]
    assert frame["weekend"].to_list() == [True, False]
    assert frame["hour_sin"].to_list() == pytest.approx([1, 0], abs=1e-12)
    assert frame["hour_cos"].to_list() == pytest.approx([0, -1], abs=1e-12)
    assert frame["day_sin"][1] == 0 and frame["day_cos"][1] == 1


def test_train_rolling_windows_are_left_closed_and_right_open():
    result = train_statistics(np.array([0, 1, 59, 60, 120]), np.array([0, 60, 10, 30, 1]),
                              np.array([np.nan] * 5), [1, 3], 60)
    # Cutoff 61 includes minutes 1, 59 and 60.
    assert result["rolling_1h_count"][3] == 3
    assert result["rolling_1h_mean_minutes"][3] == pytest.approx(100 / 3)
    assert result["rolling_1h_std_minutes"][3] == pytest.approx(np.std([60, 10, 30]))
    assert result["rolling_1h_max_minutes"][3] == 60
    assert result["rolling_1h_severe_ratio"][3] == pytest.approx(1 / 3)
    assert result["historical_median_minutes"][3] == 20
    assert np.isnan(result["previous_arrival_delay_minutes"][0])
    assert result["rolling_1h_count"][4] == 1


def test_station_lags_weighting_and_no_target_interval_input():
    sums = np.array([[10, 60, 0, 800]])
    counts = np.array([[1, 3, 0, 1]])
    ratios = np.zeros_like(sums, dtype=float)
    result = context_columns(sums, counts, sums, counts, counts, ratios, ratios, [1, 2], [3])
    assert result["lag_1h_mean_minutes"][0, 1] == 10
    assert result["lag_2h_mean_minutes"][0, 2] == 10
    assert np.isnan(result["lag_1h_mean_minutes"][0, 3])
    assert result["rolling_3h_mean_minutes"][0, 3] == pytest.approx(17.5)
    assert result["rolling_3h_valid_hours"][0, 3] == 2
    assert result["rolling_3h_count"][0, 3] == 4
    perturbed = sums.copy()
    perturbed[0, 3] = 99999
    changed = context_columns(perturbed, counts, perturbed, counts, counts, ratios, ratios, [1, 2], [3])
    for name in result:
        np.testing.assert_array_equal(result[name], changed[name])


def test_station_bucket_exact_boundary_and_distinct_train_runs():
    events = pl.DataFrame({"station_code": ["NAN"] * 4, "event_minute": [0, 59, 59, 60],
                           "delay": [0, 59, 60, 61], "candidate_run_id": ["a", "a", "b", "c"]})
    stats = hourly_arrivals(events, 60)
    assert stats["history_hour"].to_list() == [0, 1]
    assert stats["arrival_count"].to_list() == [3, 1]
    assert stats["train_run_count"].to_list() == [2, 1]
    assert stats["severe_ratio"].to_list() == pytest.approx([1 / 3, 1])


def test_severe_binary_threshold_with_missing_label():
    values = pl.DataFrame({"arrival_delay_minutes": [59, 60, 61, None], "valid_reported_arrival_label": [True, True, True, False]})
    assert values.select(severe_target(60)).to_series().to_list() == [0, 1, 1, None]


def test_delay_changes_require_consecutive_static_order_and_earlier_predecessor():
    events = pl.DataFrame({"candidate_run_id": ["A", "A", "A", "A", "B", "B"], "route_position": [1, 2, 4, 5, 1, 2],
                           "event_minute": [5, 6, 7, 6, 6, 7], "delay": [3, 8, 21, 15, 10, 8]})
    assert delay_changes(events)["delay_change"].to_list() == [None, 5, None, None, None, -2]


def test_future_stop_group_flags_cannot_revise_earlier_history():
    data = pl.DataFrame({
        "source_row_number": [1, 2], "train_number": ["00961"] * 2, "date_key_raw": ["2024-09-01"] * 2,
        "date_key": [date(2024, 9, 1)] * 2, "station_code": ["NAN", "BB"], "station_mapped": [True] * 2,
        "valid_station_identifier": [True] * 2, "valid_train_identifier": [True] * 2, "record_width_valid": [True] * 2,
        "matched_schedule_source_row": [11, 12], "arrival_delay_minutes": [2, 1], "departure_delay_minutes": [2, 1],
        "valid_reported_arrival_label": [True] * 2, "valid_reported_departure_label": [True] * 2,
        "reported_actual_arrival_clock_minute": [12, 61], "reported_actual_departure_clock_minute": [12, 62],
        "valid_route_alignment": [True, True], "candidate_chronology_consistent": [True, True],
    })
    route = pl.DataFrame({"schedule_row_number": [11, 12], "route_position": [1, 2], "candidate_arrival_offset_minutes": [10, 60]})
    changed = data.with_columns(pl.lit(False).alias("candidate_chronology_consistent"), pl.lit(False).alias("valid_route_alignment"),
                                pl.when(pl.col("source_row_number") == 2).then(500).otherwise(pl.col("arrival_delay_minutes"))
                                .alias("arrival_delay_minutes"))
    def prior(rows):
        return history_events(rows, route, GRID, "arrival").filter(pl.col("event_minute") < 30)
    assert prior(data).equals(prior(changed))
    assert prior(data).select("train_number", "station_code").row(0) == ("00961", "NAN")


def test_training_fit_ignores_later_values_unknown_and_zero_variance():
    allow = {"continuous": ["x"], "categorical": ["cat"]}
    rows = pa.record_batch({"x": [3.0, 3.0, 10.0, None], "cat": ["seen", "seen", "later", None]})
    other = pa.record_batch({"x": [3.0, 3.0, 9999.0, None], "cat": ["seen", "seen", "new", None]})
    selected = np.array([True, True, False, False])
    fit, repeat = FeatureFit(allow), FeatureFit(allow)
    fit.update(rows, selected)
    repeat.update(other, selected)
    assert fit.parameters() == repeat.parameters()
    result = dict(numeric_columns(other, allow, fit.parameters()))
    assert fit.parameters()["standardize"]["x"]["scale"] == 1
    assert fit.parameters()["standardize"]["x"]["zero_variance"]
    assert result["cat"].tolist() == [1, 1, 0, 0]
    assert result["x"].tolist() == [0, 0, 9996, 0]
    assert result["x__missing"].tolist() == [False, False, False, True]


def test_split_quarantine_includes_boundary_and_outside_group():
    rows = pl.DataFrame({"candidate_run_id": ["split", "split", "inside", "inside", "outside"],
                         "_actual_split": [1, 2, 1, 1, -1], "_scheduled_split": [1, 2, 1, 1, 3]})
    assert set(crossing_runs(rows)["candidate_run_id"]) == {"split", "outside"}


def test_targets_have_common_membership_and_empty_cells_masked():
    visits = pl.DataFrame({"target_candidate_eligible": [True, True, False], "station_code": ["NAN", "NAN", "TMA"],
                           "split": ["train"] * 3, "hour": pl.Series([168, 168, 168], dtype=pl.Int16),
                           "source_row_number": [1, 2, 3], "arrival_delay_minutes": [0, 20, 90]})
    target, membership = station_targets(visits, "hour", "actual")
    skeleton = pl.DataFrame({"station_code": ["NAN", "OTHER"], "target_hour": pl.Series([168, 168], dtype=pl.Int16)})
    materialized = skeleton.join(target, on=["station_code", "target_hour"], how="left").with_columns(
        pl.col("target_available").fill_null(False), pl.col("eligible_observation_count").fill_null(0))
    assert materialized["target_mean_minutes"].to_list() == [10.0, None]
    assert materialized["target_available"].to_list() == [True, False]
    assert materialized["eligible_observation_count"].to_list() == [2, 0]
    assert membership["source_row_number"].to_list() == [1, 2]


def test_contract_excludes_membership_targets_and_unverified_time():
    contract = read_json(ROOT / "configs/feature_schema.json")
    for name, spec in contract["tables"].items():
        all_fields = [x for fields in spec["allowlist"].values() for x in fields]
        assert not any("target_" in x or "verified_" in x or "membership" in x for x in all_fields)
        if spec["kind"] in ("target_index", "supervision"):
            assert not all_fields
        if all_fields:
            schema = pa.schema([(name, pa.int64()) for name in all_fields] + [("target_delay_minutes", pa.int64())])
            roles = field_roles(schema, spec)
            assert roles[-1]["model_input"] is False


def test_topology_distance_masks_preserve_original_release():
    edges = pl.read_parquet(ROOT / "data/interim/rstgcn_v1/railway_topology.parquet")
    invalid = edges.filter(~pl.col("valid_topology_distance"))
    assert invalid["distance_km"].sort().to_list() == [-624, 0, 0, 0, 0]
    assert invalid["released_connectivity_eligible"].all()
