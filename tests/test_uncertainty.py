"""Tests for uncertainty."""

import numpy as np
import pytest
import xarray as xr

from monet_stats.error_metrics import MAE
from monet_stats.uncertainty import block_bootstrap, paired_block_bootstrap, stack_for_block_bootstrap


def test_bootstrap_xarray_lazy():
    pytest.importorskip("dask.array")
    import dask.array as da

    obs_data = np.random.normal(0, 1, 100)
    mod_data = obs_data + np.random.normal(0, 0.1, 100)
    obs = xr.DataArray(da.from_array(obs_data, chunks=50), dims="time")
    mod = xr.DataArray(da.from_array(mod_data, chunks=50), dims="time")
    res = block_bootstrap(obs, mod, metric_func=MAE, n_boot=100)
    assert "mean" in res.data_vars
    assert hasattr(res["mean"].data, "chunks")
    val = res.compute()
    assert val["lower"] < val["mean"] < val["upper"]


def test_bootstrap_numpy():
    obs = np.random.normal(0, 1, 100)
    mod = obs + np.random.normal(0, 0.1, 100)
    res = block_bootstrap(obs, mod, metric_func=MAE, n_boot=100)
    assert "mean" in res
    assert res["lower"] < res["mean"] < res["upper"]


def test_paired_bootstrap_interval_reuses_resamples():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.arange(8.0), dims="time")
    mod = obs + 1
    result = paired_block_bootstrap(obs, mod, mod, metric="RMSE", n_boot=30, block_size=2, seed=3)
    np.testing.assert_allclose([result.difference, result.lower, result.upper], 0)
    result = paired_block_bootstrap(obs, mod, obs + 2, metric="MAE", n_boot=30, block_size=2, seed=3)
    np.testing.assert_allclose([result.difference, result.lower, result.upper], -1)
    assert result.paired_count == 8


def test_paired_bootstrap_is_chunk_invariant_for_a_fixed_seed():
    pytest.importorskip("dask.array")
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.arange(12.0).reshape(2, 6), dims=("lead", "time"))
    forecast = obs + xr.DataArray([1.0, 2.0, np.nan, 4.0, 5.0, 6.0], dims="time")
    control = obs + 2
    expected = paired_block_bootstrap(obs, forecast, control, seed=1, n_boot=20, block_size=2)
    actual = forecast.chunk(time=2).monet_stats.paired_block_bootstrap(
        obs.chunk(time=3), control.chunk(time=2), seed=1, n_boot=20, block_size=2
    )
    assert hasattr(actual.significance_strength.data, "chunks")
    assert actual.status.dims == ("lead",)
    xr.testing.assert_allclose(actual.compute(), expected)


def test_direction_adjusted_and_target_bootstrap_results():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.zeros(8), dims="time")
    forecast = xr.DataArray(np.ones(8) * 2, dims="time")
    control = xr.DataArray(np.ones(8), dims="time")
    lower = paired_block_bootstrap(obs, forecast, control, metric="MAE", n_boot=50, seed=4)
    higher = paired_block_bootstrap(obs, forecast, control, metric="MAE", direction="higher", n_boot=50, seed=4)
    target = paired_block_bootstrap(
        obs, forecast, control, metric="MB", direction="target", target=2.5, n_boot=50, seed=4
    )
    assert lower.loss_difference > 0
    assert higher.loss_difference < 0
    assert target.loss_difference < 0
    assert target.status == "available"


def test_comparison_status_unavailable_for_insufficient_pairs():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray([1.0, np.nan, np.nan], dims="time")
    result = paired_block_bootstrap(obs, obs + 1, obs, n_boot=20, min_pairs=2, seed=1)
    assert result.paired_count == 1
    assert result.status == "unavailable"
    assert result.availability_reason == "insufficient_pairs"


def test_paired_bootstrap_matches_manual_shared_resampling():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.zeros(4), dims="time")
    forecast = xr.DataArray([0.0, 0.0, 10.0, 10.0], dims="time")
    control = xr.DataArray([10.0, 10.0, 0.0, 0.0], dims="time")
    seed, n_boot = 3, 100
    result = paired_block_bootstrap(obs, forecast, control, metric="MAE", n_boot=n_boot, seed=seed)
    rng = np.random.default_rng(seed)
    starts = rng.integers(4, size=(n_boot, 4))
    differences = forecast.values[starts].mean(axis=1) - control.values[starts].mean(axis=1)
    np.testing.assert_allclose([result.lower, result.upper], np.quantile(differences, [0.025, 0.975]))


def test_paired_bootstrap_marks_one_valid_resample_unavailable():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.arange(4.0), dims="time")
    result = paired_block_bootstrap(obs, obs + 1, obs, n_boot=1, seed=2)
    assert result.status.item() == "unavailable"
    assert result.availability_reason.item() == "insufficient_valid_resamples"
    assert result.resample_count.item() == 1


def test_paired_bootstrap_marks_nonfinite_metric_resamples_unavailable():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.arange(6.0), dims="time")

    def invalid_metric(_obs, _forecast):
        return np.nan

    result = paired_block_bootstrap(obs, obs + 1, obs, metric=invalid_metric, n_boot=20, seed=2)
    assert result.paired_count.item() == 6
    assert result.resample_count.item() == 0
    assert result.status.item() == "unavailable"
    assert result.availability_reason.item() == "insufficient_valid_resamples"


def test_paired_bootstrap_significance_strength_tracks_directional_support():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.zeros(24), dims="time")
    control = obs + 1
    strong = paired_block_bootstrap(obs, obs + 3, control, metric="MAE", n_boot=200, seed=8)
    tied = paired_block_bootstrap(obs, control, control, metric="MAE", n_boot=200, seed=8)
    assert 0.95 < float(strong.significance_strength) < 1
    assert float(tied.significance_strength) == 0


def test_paired_bootstrap_common_pairs_and_seeded_repeatability():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray([1.0, 2.0, np.nan, 4.0, 5.0], dims="time", coords={"time": [0, 1, 2, 3, 4]})
    forecast = xr.DataArray([2.0, np.nan, 3.0, 5.0, 6.0], dims="time", coords={"time": [0, 1, 2, 3, 4]})
    control = obs + 1
    first = paired_block_bootstrap(obs, forecast, control, n_boot=50, seed=4)
    second = paired_block_bootstrap(obs, forecast, control, n_boot=50, seed=4)
    assert first.paired_count.item() == 3
    assert first.status.item() == "available"
    xr.testing.assert_equal(first, second)
    assert first.forecast_score.item() == pytest.approx(1)
    assert first.control_score.item() == pytest.approx(1)


def test_paired_bootstrap_coordinate_alignment_and_retained_dimensions():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.zeros((2, 4)), dims=("case", "time"), coords={"case": ["a", "b"], "time": [1, 2, 3, 4]})
    forecast = xr.DataArray(np.ones((2, 3)), dims=("case", "time"), coords={"case": ["a", "b"], "time": [2, 3, 4]})
    control = xr.zeros_like(forecast)
    result = paired_block_bootstrap(obs, forecast, control, metric="MAE", n_boot=30, seed=3)
    assert result.sizes == {"case": 2}
    np.testing.assert_array_equal(result.paired_count, [3, 3])
    np.testing.assert_allclose(result.forecast_score, [1, 1])


def test_paired_bootstrap_custom_metric_higher_and_target_direction():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.zeros(12), dims="time")
    forecast, control = obs + 3, obs + 1

    def metric(_obs, values):
        return np.mean(values)

    custom = paired_block_bootstrap(obs, forecast, control, metric=metric, n_boot=40, seed=2)
    higher = paired_block_bootstrap(obs, forecast, control, metric="MAE", direction="higher", n_boot=40, seed=2)
    target = paired_block_bootstrap(
        obs, forecast, control, metric="MB", direction="target", target=2.5, n_boot=40, seed=2
    )
    assert custom.forecast_score.item() == pytest.approx(3)
    assert custom.control_score.item() == pytest.approx(1)
    assert custom.loss_difference.item() == pytest.approx(2)
    assert higher.loss_difference.item() == pytest.approx(-2)
    assert target.loss_difference.item() == pytest.approx(-1)


def test_paired_bootstrap_identical_models_and_invalid_settings():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray(np.arange(8.0), dims="time")
    result = paired_block_bootstrap(obs, obs + 1, obs + 1, n_boot=40, seed=4)
    assert result.status.item() == "available"
    assert result.loss_difference.item() == pytest.approx(0)
    assert result.loss_lower.item() == pytest.approx(0)
    assert result.loss_upper.item() == pytest.approx(0)
    assert result.availability_reason.item() == "available"
    with pytest.raises(ValueError, match="confidence_level"):
        paired_block_bootstrap(obs, obs, obs, confidence_level=1)
    with pytest.raises(ValueError, match="block_size"):
        paired_block_bootstrap(obs, obs, obs, block_size=9)

    with pytest.raises(ValueError, match="target"):
        paired_block_bootstrap(obs, obs, obs, direction="target")


def test_paired_bootstrap_builtin_metric_uses_common_finite_triplets():
    from monet_stats.uncertainty import paired_block_bootstrap

    obs = xr.DataArray([1.0, 2.0, 3.0, 4.0], dims="time")
    forecast = xr.DataArray([2.0, np.nan, 8.0, 5.0], dims="time")
    control = xr.DataArray([1.0, 3.0, np.nan, 3.0], dims="time")

    result = paired_block_bootstrap(obs, forecast, control, metric="RMSE", n_boot=40, seed=7)

    assert result.paired_count.item() == 2
    assert result.forecast_score.item() == pytest.approx(1.0)
    assert result.control_score.item() == pytest.approx(np.sqrt(0.5))
    assert result.difference.item() == pytest.approx(1.0 - np.sqrt(0.5))


# Block stacking


def _field(dims, values=None):
    shape = tuple(len(n) for n in dims.values())
    data = np.arange(np.prod(shape), dtype=float).reshape(shape) if values is None else values
    return xr.DataArray(data, dims=tuple(dims), coords={name: list(vals) for name, vals in dims.items()})


def test_time_is_the_outer_dimension():
    """Time must vary slowest, so consecutive samples are temporally adjacent."""
    field = _field({"node": ["a", "b", "c"], "time": [0, 1]})
    stacked = stack_for_block_bootstrap(field)
    assert stacked.dims == ("sample",)
    assert stacked.sizes["sample"] == 6
    # Time-major: the first two samples are (t0, a) and (t0, b).
    assert field.sel(node="a", time=0).item() == stacked.values[0]
    assert field.sel(node="b", time=0).item() == stacked.values[1]
    assert field.sel(node="a", time=1).item() == stacked.values[3]


def test_values_are_reordered_not_altered():
    """Stacking changes order only; every value survives exactly once."""
    field = _field({"x": [0, 1, 2], "time": [0, 1, 2, 3]})
    stacked = stack_for_block_bootstrap(field)
    np.testing.assert_array_equal(np.sort(stacked.values), np.sort(np.asarray(field.values).ravel()))


def test_keep_preserves_the_named_dimension():
    """A dimension being iterated by the caller is not a sample axis."""
    field = _field({"model": ["a", "b"], "time": [0, 1], "node": ["p", "q"]})
    stacked = stack_for_block_bootstrap(field, keep=("model",))
    assert set(stacked.dims) == {"model", "sample"}
    assert stacked.sizes["sample"] == 4
    assert stacked.sizes["model"] == 2


def test_single_dimension_becomes_the_sample_axis():
    """A purely temporal array becomes ``sample``: that is what is resampled."""
    field = xr.DataArray(np.arange(4.0), dims="time", coords={"time": np.arange(4)})
    stacked = stack_for_block_bootstrap(field)
    assert stacked.dims == ("sample",)
    np.testing.assert_array_equal(stacked.values, field.values)


def test_array_reduced_to_keep_is_unchanged():
    """Nothing outside ``keep`` means nothing to stack."""
    field = xr.DataArray(np.arange(3.0), dims="model", coords={"model": ["a", "b", "c"]})
    stacked = stack_for_block_bootstrap(field, keep=("model",))
    assert stacked.dims == ("model",)
    np.testing.assert_array_equal(stacked.values, field.values)


def test_two_fields_from_the_same_grid_align():
    """Fields differing only in dimension ORDER must stack to the same layout.

    Otherwise ``xr.align`` would pair a station from one field with a different
    station of the other, corrupting the bootstrap without any error.
    """
    first = _field({"time": [0, 1, 2], "node": ["a", "b"]})
    # Same logical values, stored in the opposite dimension order.
    second = first.transpose("node", "time")
    assert first.dims != second.dims
    one = stack_for_block_bootstrap(first)
    two = stack_for_block_bootstrap(second)
    np.testing.assert_array_equal(one.values, two.values)


def test_custom_sample_and_time_names():
    """The axis names are configurable for non-CF inputs."""
    field = _field({"lead": [0, 1], "station": ["a", "b"]})
    stacked = stack_for_block_bootstrap(field, sample_dim="point", time_dim="lead")
    assert stacked.dims == ("point",)
    # lead is outermost, so the first two samples share lead=0.
    assert field.sel(station="a", lead=0).item() == stacked.values[0]
    assert field.sel(station="b", lead=0).item() == stacked.values[1]


def test_documented_example_runs():
    """The docstring example must actually execute."""
    field = _field({"model": ["a", "b"], "time": [0, 1], "node": ["p", "q"]})
    stacked = stack_for_block_bootstrap(field.sel(model="a"))
    assert "sample" in stacked.dims


# Bootstrap lazy

da = pytest.importorskip("dask.array")


def _lazy_triplet(n=240, nodes=6):
    rng = np.random.default_rng(3)
    obs = rng.normal(280.0, 5.0, (n, nodes))
    forecast = obs + rng.normal(0.5, 0.5, (n, nodes))
    control = obs + rng.normal(-0.2, 0.5, (n, nodes))
    fields = []
    for arr in (obs, forecast, control):
        fields.append(
            xr.DataArray(
                da.from_array(arr, chunks=(60, nodes)),
                dims=("time", "node"),
                coords={"time": np.arange(n), "node": np.arange(nodes)},
            )
        )
    return [stack_for_block_bootstrap(f) for f in fields]


def test_call_does_not_compute():
    """Building the result must not run the bootstrap."""
    obs, forecast, control = _lazy_triplet()
    result = paired_block_bootstrap(obs, forecast, control, metric="RMSE", dim="sample", n_boot=64, block_size=4)
    for name in ("loss_difference", "loss_lower", "loss_upper", "significance_strength"):
        assert hasattr(result[name].data, "dask"), f"{name} was eagerly computed"


def test_lazy_matches_eager():
    """Same seed, same answer, whether the inputs are Dask or NumPy."""
    obs, forecast, control = _lazy_triplet()
    lazy = paired_block_bootstrap(obs, forecast, control, metric="MAE", dim="sample", n_boot=128, block_size=4, seed=11)
    eager = paired_block_bootstrap(
        *(f.compute() for f in (obs, forecast, control)),
        metric="MAE",
        dim="sample",
        n_boot=128,
        block_size=4,
        seed=11,
    )
    computed = lazy.compute()
    for name in ("loss_difference", "loss_lower", "loss_upper", "significance_strength"):
        np.testing.assert_allclose(
            np.asarray(computed[name].values),
            np.asarray(eager[name].values),
            rtol=1e-10,
            atol=1e-12,
            err_msg=name,
        )


def test_target_mode_stays_lazy():
    """The |bias| comparison mode used for bias-improvement cells is lazy too."""
    obs, forecast, control = _lazy_triplet()
    result = paired_block_bootstrap(
        obs,
        forecast,
        control,
        metric="MB",
        dim="sample",
        n_boot=64,
        block_size=4,
        direction="target",
        target=0.0,
    )
    assert hasattr(result["loss_difference"].data, "dask")
    computed = result.compute()
    assert np.isfinite(float(computed["loss_difference"]))
