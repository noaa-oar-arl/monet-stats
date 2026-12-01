import numpy as np
import pytest
import xarray as xr

from monet_stats.error_metrics import MAE
from monet_stats.uncertainty import block_bootstrap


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


if __name__ == "__main__":
    test_bootstrap_numpy()
    try:
        test_bootstrap_xarray_lazy()
    except pytest.skip.Exception:
        pass
    print("Uncertainty metrics tests passed!")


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
