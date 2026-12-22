"""Parity and Dask lazy-graph tests for `monet_stats._core` against reference implementations."""

import numpy as np
import pytest
import xarray as xr

import monet_stats as ms
from monet_stats._engine import runtime
from monet_stats._engine.runtime import has_rust_core
from monet_stats._verification_legacy import _EVENT_SCORES, SUMMARY_METRICS
from monet_stats._verification_legacy import _build_scorecard as legacy_scorecard
from monet_stats.error_metrics import RMSPE


def _make_paired_dataset(dtype=np.float32, chunked: bool = True):
    rng = np.random.default_rng(1234)
    obs_np = np.abs(rng.normal(12.0, 4.0, size=(6, 4, 24, 32))).astype(dtype)
    mod_np = np.abs(obs_np + rng.normal(0.4, 1.8, size=(6, 4, 24, 32))).astype(dtype)
    obs_np[0, 0, :3, :3] = np.nan
    mod_np[1, 2, 4:7, 5:8] = np.nan
    w_np = (np.cos(np.linspace(-0.8, 0.8, 24))[:, None] * np.ones((1, 32))).astype(dtype)

    ds = xr.Dataset(
        {
            "Obs": (("cycle", "lead", "y", "x"), obs_np),
            "Mod": (("cycle", "lead", "y", "x"), mod_np),
        },
        coords={"lead": ["D00", "D01", "D02", "D03"]},
    )
    weights = xr.DataArray(w_np, dims=("y", "x"))
    if chunked:
        ds = ds.chunk({"cycle": 2, "lead": 2, "y": 12, "x": 16})
    return ds, weights


@pytest.mark.skipif(not has_rust_core(), reason="Requires compiled monet_stats._core")
@pytest.mark.parametrize("weighted", [False, True])
def test_scorecard_dask_parity_against_legacy(weighted: bool, monkeypatch):
    ds, w = _make_paired_dataset(dtype=np.float64, chunked=True)
    weights = w.where(w.y > 2, 0) if weighted else None
    metrics = [m for m in SUMMARY_METRICS if m != "MdnB"] + list(_EVENT_SCORES)

    new_ds = ds.monet_stats.stats(
        threshold=14.0, dim=("cycle", "y", "x"), weights=weights, metrics=metrics, lazy=True
    ).compute()

    monkeypatch.setattr(runtime, "_ENGINE", "python")
    leg_dict, _, _, _ = legacy_scorecard(
        ds["Obs"],
        ds["Mod"],
        axis=("cycle", "y", "x"),
        weights=weights,
        join="inner",
        threshold=14.0,
        metrics=metrics,
        defaults=SUMMARY_METRICS,
    )
    leg_ds = xr.Dataset(leg_dict).compute()

    xr.testing.assert_identical(new_ds.lead, leg_ds.lead)
    for name in metrics:
        np.testing.assert_allclose(
            new_ds[name].values,
            leg_ds[name].values,
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"Mismatch in scorecard metric {name} (weighted={weighted})",
        )


@pytest.mark.skipif(not has_rust_core(), reason="Requires compiled monet_stats._core")
def test_grouped_multi_key_and_bitmask_lazy():
    ds, w = _make_paired_dataset(dtype=np.float32, chunked=True)
    ds = ds.assign(weights=w)
    reg_mask = xr.DataArray(np.ones((24, 32), dtype=np.uint64) * 0b11, dims=("y", "x"))

    out = ms.grouped_metrics_dataset(
        ds,
        group={"lead": ds.coords["lead"]},
        metrics=["rmse", "mb", "mae", "corr", "nse", "kge", "ioa_m", "csi", "ets"],
        obs="Obs",
        mod="Mod",
        weights="weights",
        thresholds=[10.0, 15.0],
        region_bitmask=reg_mask,
        region_names=["DomainA", "DomainB"],
    )
    # Must remain lazy until .compute()!
    assert hasattr(out["rmse"].data, "chunks")
    comp = out.compute()
    assert comp["rmse"].dims == ("lead", "region")
    assert comp["csi"].dims == ("lead", "region", "threshold")
    np.testing.assert_allclose(comp["rmse"].sel(region="DomainA"), comp["rmse"].sel(region="DomainB"))


@pytest.mark.skipif(not has_rust_core(), reason="Requires compiled monet_stats._core")
def test_multiscale_fss_halo_dask_vs_eager():
    ds, _ = _make_paired_dataset(dtype=np.float32, chunked=True)
    ds_eager, _ = _make_paired_dataset(dtype=np.float32, chunked=False)

    fss_dask = ms.multiscale_fss(
        ds["Obs"], ds["Mod"], windows=[3, 5, 9], thresholds=[10.0, 15.0], dim=("y", "x"), boundary="valid"
    )
    assert hasattr(fss_dask.data, "chunks")
    fss_eager = ms.multiscale_fss(
        ds_eager["Obs"], ds_eager["Mod"], windows=[3, 5, 9], thresholds=[10.0, 15.0], dim=("y", "x"), boundary="valid"
    )
    np.testing.assert_allclose(fss_dask.compute().values, fss_eager.values, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not has_rust_core(), reason="Requires compiled monet_stats._core")
def test_paired_block_bootstrap_extended_metrics():
    rng = np.random.default_rng(7)
    obs = xr.DataArray(rng.normal(10.0, 2.0, size=(60, 5)), dims=("time", "site")).chunk({"site": 2})
    fcst = (obs + rng.normal(0.0, 0.4, size=(60, 5))).chunk({"site": 2})
    ctrl = (obs + rng.normal(0.0, 1.5, size=(60, 5))).chunk({"site": 2})

    boot_kge = ms.paired_block_bootstrap(
        obs, fcst, ctrl, metric="KGE", n_boot=300, block_size=5, seed=42, direction="higher"
    )
    comp = boot_kge.compute()
    assert np.all(comp["difference"].values > 0.0)
    assert np.all(comp["loss_upper"].values < 0.0)


def test_streaming_quantiles_preserve_scale_and_sign():
    obs = xr.DataArray([0.0, 0.0, 0.0], dims=["sample"])
    mod = xr.DataArray([-100.0, 0.0, 200.0], dims=["sample"])
    result = ms.streaming_quantile_metric(obs, mod, q=[0.0, 0.5, 1.0], dim="sample")
    np.testing.assert_allclose(result, mod, rtol=0.005, atol=1e-9)


def test_streaming_quantile_rejects_overflow():
    obs = xr.DataArray([0.0], dims=["sample"])
    mod = xr.DataArray([2e9], dims=["sample"])
    with pytest.raises(ValueError, match="exceeds"):
        ms.streaming_quantile_metric(obs, mod, dim="sample")


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_native_histogram_rejects_mismatched_bounds():
    from monet_stats_rust import _core

    with pytest.raises(ValueError, match="bounds"):
        _core.hist1d_f64(np.ones((2, 4)), np.zeros(1), np.ones(2), 5, False)


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_standalone_spatial_error_reduces_residuals_directly():
    # The residuals are small compared with the observations and vary along
    # both axes. The missing observation and zero weight must not contribute.
    obs = xr.DataArray(
        [[1e12, 1e12 + 100, np.nan], [1e12 - 100, 1e12, 1e12 + 100]],
        dims=("time", "station"),
    ).chunk({"time": 1, "station": 2})
    mod = obs + xr.DataArray([[1, 4, 2], [3, -2, 4]], dims=obs.dims)
    weights = xr.DataArray([2, 0, 1], dims="station")
    bias, rmse = (metric(obs, mod, axis="station", weights=weights) for metric in (ms.MB, ms.RMSE))
    assert bias.chunks is not None and rmse.chunks is not None
    np.testing.assert_allclose(bias.compute(), [1, 10 / 3])
    np.testing.assert_allclose(rmse.compute(), [1, np.sqrt(34 / 3)])
    assert "Weighted MB" in bias.attrs["history"]
    assert "Weighted RMSE" in rmse.attrs["history"]


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_chunked_bias_and_rmse_keep_the_grid_cell_map_on_xarray(monkeypatch):
    from monet_stats import _engine

    def unexpected_native_plan(*args, **kwargs):
        pytest.fail("A grid-cell map should use the Xarray reduction over the leading axis")

    monkeypatch.setattr(_engine, "execute_plan", unexpected_native_plan)
    obs = xr.DataArray([[1.0, np.nan], [3.0, 4.0]], dims=("time", "station")).chunk({"time": 1})
    mod = obs + xr.DataArray([[1.0, 2.0], [-1.0, 3.0]], dims=obs.dims)
    np.testing.assert_allclose(ms.MB(obs, mod, axis="time").compute(), [0, 3])
    np.testing.assert_allclose(ms.RMSE(obs, mod, axis="time").compute(), [1, 3])


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("block_size", [1, 7, 41, 63])
def test_bootstrap_overlapping_windows_match_python(block_size, monkeypatch):
    rng = np.random.default_rng(431)
    obs = xr.DataArray(rng.normal(10, 2, (3, 63)), dims=("site", "time"))
    forecast = obs + rng.normal(0.2, 0.8, obs.shape)
    control = obs + rng.normal(0.5, 1.2, obs.shape)
    forecast[0, 1::8] = np.nan
    control[2, 3::7] = np.nan
    options = {"n_boot": 53, "block_size": block_size, "seed": 5}
    native = ms.paired_block_bootstrap(obs, forecast, control, **options)
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    reference = ms.paired_block_bootstrap(obs, forecast, control, **options)
    xr.testing.assert_allclose(native, reference, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_native_threshold_vector_preserves_labels(monkeypatch):
    obs = xr.DataArray([0.0, 2.0, 1.0, np.nan], dims="time").chunk(2)
    mod = xr.DataArray([2.0, 0.0, 1.0, 3.0], dims="time").chunk(2)
    thresholds = xr.DataArray(
        [2.0, 0.0, 1.0],
        dims="threshold",
        coords={"threshold": ["high", "low", "middle"]},
    )
    native = ms.scores(obs, mod, minval=thresholds)
    assert all(count.chunks is not None for count in native)
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    for count, reference in zip(native, ms.scores(obs, mod, minval=thresholds), strict=True):
        xr.testing.assert_allclose(count.compute(), reference.compute())


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_sparse_multikey_grouping_preserves_empty_bins(monkeypatch):
    data = xr.Dataset(
        {"obs": ("time", [1.0, 2.0, 3.0]), "mod": ("time", [2.0, 3.0, 4.0])},
        coords={"time": [0, 1, 2]},
    ).chunk(1)
    groups = {
        "cycle": xr.DataArray([0, 1, 2], dims="time"),
        "season": xr.DataArray(["winter", "spring", "summer"], dims="time"),
    }
    regions = xr.DataArray(
        np.array([1, 3, 2], dtype=np.uint64),
        dims="time",
    )
    result = ms.grouped_metrics_dataset(
        data,
        groups,
        ["n", "rmse", "csi"],
        "obs",
        "mod",
        thresholds=[1, 3],
        region_bitmask=regions,
        region_names=["east", "west"],
    )
    assert result.rmse.chunks is not None
    assert result.n.sel(cycle=0, season="summer", region="east").compute() == 0
    assert np.isnan(result.rmse.sel(cycle=0, season="summer", region="east").compute())
    assert result.rmse.sel(cycle=1, season="spring", region="west").compute() == 1
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    reference = ms.grouped_metrics_dataset(
        data,
        groups,
        ["n", "rmse", "csi"],
        "obs",
        "mod",
        thresholds=[1, 3],
        region_bitmask=regions,
        region_names=["east", "west"],
    )
    xr.testing.assert_allclose(result.compute(), reference.compute())


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("method", ["min", "max"])
@pytest.mark.parametrize("window", [4, 15, 33])
def test_native_storm_windows_match_scipy(method, window):
    from monet_stats_rust import _core
    from scipy.ndimage import maximum_filter, minimum_filter

    rng = np.random.default_rng(53)
    field = rng.integers(-12, 13, size=(2, 11, 19)).astype(np.float64)
    is_min = method == "min"
    filters = minimum_filter if is_min else maximum_filter
    expected = filters(field, size=(1, window, window)) == field
    expected &= field <= 0 if is_min else field >= 0
    np.testing.assert_array_equal(
        _core.storm_centers_f64(field, window, is_min, 0, 0, False, 0.0),
        expected,
    )


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_native_storm_window_with_nan_excludes_candidates():
    from monet_stats_rust import _core

    field = np.arange(36.0).reshape(1, 6, 6)
    field[0, 2, 2] = np.nan
    expected = np.zeros_like(field, dtype=bool)
    expected[0, 0, 0] = True
    np.testing.assert_array_equal(_core.storm_centers_f64(field, 3, True, 0, 0, False, None), expected)


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("chunked", [False, True])
def test_whole_plane_storm_windows_preserve_labels_and_nan_behavior(chunked, monkeypatch):
    rng = np.random.default_rng(72)
    field = xr.DataArray(
        rng.normal(size=(24, 2, 35)),
        dims=("lat", "time", "lon"),
        coords={"time": [8, 9], "lon": np.arange(35)},
    )
    field[0, 1, 0] = np.nan
    if chunked:
        field = field.chunk({"lat": 12, "time": 1, "lon": 7})
    actual = ms.find_storm_centers(field, window_size=31, threshold=-1).compute()
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    expected = ms.find_storm_centers(field, window_size=31, threshold=-1).compute()
    xr.testing.assert_equal(actual, expected)


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_lazy_auxiliaries_keep_retained_labels():
    pytest.importorskip("dask.array")
    obs = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("slot", "time"),
        coords={"slot": ["A", "B"], "latitude": ("slot", [41.0, 42.0])},
    )
    mod = obs + xr.DataArray([[1.0, 4.0], [2.0, 1.0]], dims=obs.dims)
    weights = xr.DataArray([1.0, 3.0], dims="time").chunk(time=1)
    expected = xr.DataArray([3.25, 1.25], dims="slot", coords={"slot": obs.slot, "latitude": obs.latitude})
    dataset = xr.Dataset({"Obs": obs, "Mod": mod})
    results = (
        ms.MB(obs, mod, axis="time", weights=weights),
        dataset.monet_stats.stats(dim="time", metrics=["MB"], weights=weights, lazy=True).MB,
    )
    for result in results:
        assert result.chunks is not None
        xr.testing.assert_allclose(result.compute(), expected)
    empty = ms.MB(obs.isel(slot=slice(0, 0)), mod.isel(slot=slice(0, 0)), axis="time", weights=weights.compute())
    xr.testing.assert_allclose(empty, expected.isel(slot=slice(0, 0)))


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("chunked", [False, True])
def test_group_labels_outside_data_indexes(chunked):
    dataset = xr.Dataset(
        {"Obs": ("time", [1.0, 2.0, 3.0]), "Mod": ("time", [2.0, 4.0, 6.0])}, coords={"time": [0, 1, 2]}
    )
    labels = xr.DataArray(["a", "b", "b"], dims="time", coords={"time": [0, 1, 20]})
    regions = xr.DataArray(np.array([1, 1, 1], dtype=np.uint64), dims="time", coords={"time": [0, 2, 30]})
    if chunked:
        pytest.importorskip("dask.array")
        regions = regions.chunk(time=2)
    result = ms.grouped_metrics_dataset(
        dataset, labels, ["n", "mb"], "Obs", "Mod", region_bitmask=regions, region_names=["all"]
    ).compute()
    np.testing.assert_array_equal(result.n, [[1], [0]])
    np.testing.assert_allclose(result.mb, [[1.0], [np.nan]], equal_nan=True)


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("chunked", [False, True])
def test_relative_scores_preserve_zero_denominators(chunked, monkeypatch):
    obs = xr.DataArray([[0.0, 2.0, 5.0], [-2.0, 3.0, 0.0], [0.0, 2.0, 3.0]], dims=("case", "time"))
    mod = xr.DataArray([[1.0, 3.0, 5.0], [2.0, 4.0, 0.0], [0.0, 3.0, 4.0]], dims=obs.dims)
    if chunked:
        pytest.importorskip("dask.array")
        obs, mod = obs.chunk(time=1), mod.chunk(time=2)
    metrics = (ms.MNB, ms.MNE, ms.MAPE, RMSPE, ms.FB, ms.FE)
    actual = [metric(obs, mod, axis="time").compute() for metric in metrics]
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    for metric, result in zip(metrics, actual, strict=True):
        xr.testing.assert_allclose(result, metric(obs, mod, axis="time").compute())


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("chunked", [False, True])
def test_nse_variants_keep_observation_only_reference(chunked):
    obs = xr.DataArray([1.0, 2.0, np.nan, 4.0, 10.0, 5.0], dims="time")
    mod = xr.DataArray([1.0, np.nan, 6.0, 4.0, 5.0, 8.0], dims="time")
    if chunked:
        pytest.importorskip("dask.array")
        obs, mod = obs.chunk(time=2), mod.chunk(time=3)
    np.testing.assert_allclose(ms.mNSE(obs, mod).compute(), 0.3548387096774194)
    np.testing.assert_allclose(ms.rNSE(obs, mod).compute(), 0.9542660068975859)


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
def test_phase_error_keeps_global_offsets_across_ragged_chunks(monkeypatch):
    pytest.importorskip("dask.array")
    obs = xr.DataArray([[0.0, 1.0, 2.0, 7.0, 3.0, 4.0], [1.0, 8.0, 2.0, 8.0, 2.0, 0.0]], dims=("site", "time")).chunk(
        {"site": 1, "time": (2, 3, 1)}
    )
    mod = xr.DataArray([[0.0, 1.0, 2.0, 3.0, 4.0, 8.0], [1.0, 5.0, 6.0, 7.0, 8.0, 0.0]], dims=obs.dims).chunk(time=2)
    actual = ms.PhaseError(obs, mod, axis="time").compute()
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    xr.testing.assert_allclose(actual, ms.PhaseError(obs, mod, axis="time").compute())


@pytest.mark.skipif(not has_rust_core(), reason="Requires the Rust companion")
@pytest.mark.parametrize("metric", ["MB", "NMB", "CCC", "NSE"])
def test_bootstrap_preserves_ties_and_constant_series(metric, monkeypatch):
    rng = np.random.default_rng(501)
    obs = xr.DataArray(rng.integers(1, 7, (4, 32)).astype(float), dims=("site", "time"))
    forecast = obs + xr.DataArray(rng.integers(-1, 2, (4, 32)), dims=obs.dims)
    control = obs + xr.DataArray(rng.integers(-3, 4, (4, 32)), dims=obs.dims)
    if metric == "CCC":
        forecast = xr.full_like(obs, 3.0)
    if metric == "NSE":
        obs = forecast = xr.full_like(obs, 3.0)
    args = dict(metric=metric, seed=7, n_boot=50, block_size=7)
    actual = ms.paired_block_bootstrap(obs, forecast, control, **args)
    monkeypatch.setattr(runtime, "_ENGINE", "python")
    expected = ms.paired_block_bootstrap(obs, forecast, control, **args)
    for name in ("forecast_score", "control_score", "resample_count", "significance_strength"):
        xr.testing.assert_allclose(actual[name], expected[name])
