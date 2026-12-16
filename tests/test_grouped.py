"""Grouped sufficient-statistics reductions (monet_stats.grouped)."""

import numpy as np
import pytest
import xarray as xr

from monet_stats.grouped import (
    build_composite_label,
    compute_grouped_metrics,
    derive_metrics_from_sums,
    format_lead_day_label,
    grouped_metrics_dataset,
    split_composite_label,
    split_group_dataset,
    supported_metrics,
)


def _paired():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(4, 3, 5))
    mod = obs + rng.normal(scale=0.1, size=obs.shape)
    obs[0, 0, 0] = np.nan
    return xr.Dataset(
        {"obs": (("time", "level", "x"), obs), "mod": (("time", "level", "x"), mod)},
        coords={"time": np.arange(4), "level": [1000, 850, 500], "x": np.arange(5)},
    )


def test_supported_metrics_split():
    derivable, unsupported = supported_metrics(["rmse", "bias", "fac2"])
    assert derivable == ["rmse", "bias"]
    assert unsupported == ["fac2"]


def test_grouped_metrics_match_direct():
    data = _paired()
    grouped = compute_grouped_metrics(data, data["level"], ["rmse", "mb", "n"], "obs", "mod")
    for level in (1000, 850, 500):
        sub = data.sel(level=level)
        valid = np.isfinite(sub["obs"].values) & np.isfinite(sub["mod"].values)
        expected_rmse = float(np.sqrt(np.nanmean((sub["mod"].values - sub["obs"].values) ** 2)))
        assert float(grouped["rmse"][str(level)]) == pytest.approx(expected_rmse)
        assert float(grouped["n"][str(level)]) == float(valid.sum())


def test_grouped_dataset_is_labeled_xarray():
    data = _paired()
    ds = grouped_metrics_dataset(data, data["level"], ["rmse", "n"], "obs", "mod")
    assert set(ds.data_vars) == {"rmse", "n"}
    assert set(ds["group"].values) == {"1000", "850", "500"}


def test_composite_label_round_trip_and_split():
    data = _paired()
    label = build_composite_label(data["level"], data["time"])
    parts = split_composite_label(label.values.flat[0])
    assert len(parts) == 2
    ds = grouped_metrics_dataset(data, label, ["rmse"], "obs", "mod")
    split = split_group_dataset(ds, ["level", "time"])
    assert set(split.dims) == {"level", "time"}
    assert "rmse" in split.data_vars


def test_derive_metrics_from_sums_empty_group_is_nan():
    sums = xr.Dataset(
        {
            "w": xr.DataArray([0.0], dims=("g",)),
            "wx": xr.DataArray([0.0], dims=("g",)),
            "wy": xr.DataArray([0.0], dims=("g",)),
            "wxx": xr.DataArray([0.0], dims=("g",)),
            "wyy": xr.DataArray([0.0], dims=("g",)),
            "wxy": xr.DataArray([0.0], dims=("g",)),
            "wad": xr.DataArray([0.0], dims=("g",)),
            "n": xr.DataArray([0.0], dims=("g",)),
        }
    )
    out = derive_metrics_from_sums(sums)
    assert np.isnan(float(out["rmse"].values[0]))


def test_format_lead_day_label():
    assert format_lead_day_label(0) == "D00"
    assert format_lead_day_label(10) == "D10"
    assert format_lead_day_label(-1) == "D-01"


def test_integer_code_path_matches_numeric_labels():
    """Integer-coded object labels reduce identically to numeric labels.

    ``compute_grouped_metrics`` converts object-dtype labels to internal
    integer codes (a 3.1 s -> 0.3 s probe at 2M samples) and decodes them
    back. The decoded result must equal grouping by the original numeric
    labels directly, so the optimization is invisible to callers.
    """
    data = _paired()
    numeric_labels = data["level"]
    string_labels = numeric_labels.astype(str)
    assert string_labels.dtype.kind in "OU"
    metrics = ["rmse", "mb", "mae", "n"]

    from_numeric = compute_grouped_metrics(data, numeric_labels, metrics, "obs", "mod")
    from_object = compute_grouped_metrics(data, string_labels, metrics, "obs", "mod")

    assert set(from_numeric) == set(from_object)
    for metric in metrics:
        numeric = from_numeric[metric]
        object_coded = from_object[metric]
        assert set(numeric) == set(object_coded)
        for label in numeric:
            assert float(object_coded[label]) == pytest.approx(
                float(numeric[label]), nan_ok=True
            )


def test_integer_code_path_preserves_labeled_dataset():
    """The labeled Dataset contract is unchanged by integer coding."""
    data = _paired()
    ds = grouped_metrics_dataset(data, data["level"].astype(str), ["rmse", "n"], "obs", "mod")
    assert set(ds.data_vars) == {"rmse", "n"}
    assert set(ds["group"].values) == {"1000", "850", "500"}
    assert ds["group"].dtype.kind in "OU"


def test_encode_group_codes_round_trip_and_missing():
    """Internal codes are sorted, decode to the caller's labels, and drop NaN."""
    from monet_stats.grouped import _decode_group_code, _encode_group_codes

    labels = xr.DataArray(["b", "a", None, "a"], dims=("site",))
    coded, decoded_labels = _encode_group_codes(labels)
    assert coded.dtype == "float64"
    # sorted-label order, matching groupby's output order
    assert decoded_labels == ["a", "b"]
    assert np.isnan(float(coded.values[2]))  # missing label stays NaN
    # each sample keeps its own label's code: "b"->1, "a"->0
    assert _decode_group_code(coded.values[0], decoded_labels) == "b"
    assert _decode_group_code(coded.values[1], decoded_labels) == "a"
    # numeric labels are already cheap and returned unchanged
    numeric = xr.DataArray([2, 1], dims=("site",))
    same, none = _encode_group_codes(numeric)
    assert none == []
    np.testing.assert_array_equal(same.values, numeric.values)


def test_composite_label_output_unchanged_by_coding():
    """build/split_composite_label output is independent of the code path."""
    data = _paired()
    label = build_composite_label(data["level"].astype(str), data["time"])
    first = label.values.flat[0]
    assert len(split_composite_label(first)) == 2
    ds = grouped_metrics_dataset(data, label, ["rmse"], "obs", "mod")
    assert "rmse" in ds.data_vars
    assert ds["group"].dtype.kind in "OU"
