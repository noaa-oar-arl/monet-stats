"""Scaling / laziness tests: metrics must stay lazy and chunk-preserving on Dask.

These tests use odd chunk sizes (including a reduction axis split into many
chunks, and *different* chunking for obs vs mod) and compare against the
eager NumPy/eager-xarray reference. They guard against regressions that
force reduction dimensions into a single chunk or materialize ``.values``
for decomposable reductions.
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("dask.array")

from monet_stats import chunk_bytes, recommend_chunks  # noqa: E402
from monet_stats.analysis import peak_timing, percentile  # noqa: E402
from monet_stats.contingency_metrics import HSS  # noqa: E402
from monet_stats.correlation_metrics import kendalltau, pearsonr, spearmanr  # noqa: E402
from monet_stats.data_processing import normalize_data  # noqa: E402
from monet_stats.distribution_metrics import (  # noqa: E402
    JensenShannonDivergence,
    KLDivergence,
    MutualInformation,
)
from monet_stats.error_metrics import MB, RMSE, MdnB, MdnO  # noqa: E402
from monet_stats.relative_metrics import NMdnB  # noqa: E402
from monet_stats.spatial_ensemble_metrics import SAL, reliability_diagram  # noqa: E402
from monet_stats.utils_stats import ensure_single_chunk  # noqa: E402

DIMS = ["time", "lat", "lon"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    obs = rng.random((360, 12, 10)) + 0.5
    mod = obs + rng.normal(0, 0.15, obs.shape)
    obs[::101, 0, 0] = np.nan
    mod[::89, 1, 1] = np.nan
    coords = {"time": np.arange(360), "lat": np.arange(12), "lon": np.arange(10)}
    return obs, mod, coords


def _lazy(arr, coords, time_chunk):
    return xr.DataArray(arr, dims=DIMS, coords=coords).chunk({"time": time_chunk})


@pytest.mark.parametrize("time_chunk", [7, 50, 360])
def test_decomposable_metrics_lazy_and_correct(data, time_chunk):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, time_chunk)
    mod = _lazy(mod_np, coords, 31)  # deliberately different chunking

    for name, fn, np_fn in [("MB", MB, MB), ("RMSE", RMSE, RMSE)]:
        res = fn(obs, mod, axis="time")
        assert hasattr(res.data, "chunks"), name
        expected = np_fn(obs_np, mod_np, axis=0)
        np.testing.assert_allclose(res.compute().values, expected, rtol=1e-10, err_msg=name)


@pytest.mark.parametrize("time_chunk", [7, 50])
def test_quantile_metrics_do_not_force_single_chunk(data, time_chunk):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, time_chunk)
    mod = _lazy(mod_np, coords, 13)

    res = MdnB(obs, mod, axis="time")
    assert hasattr(res.data, "chunks")
    np.testing.assert_allclose(res.compute().values, MdnB(obs_np, mod_np, axis=0), rtol=1e-10)

    res_rel = NMdnB(obs, mod, axis="time")
    assert hasattr(res_rel.data, "chunks")
    np.testing.assert_allclose(res_rel.compute().values, NMdnB(obs_np, mod_np, axis=0), rtol=1e-10)


def test_partial_median_reduction_preserves_loop_chunks(data):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 50)
    mod = _lazy(mod_np, coords, 50)
    res = MdnO(obs, mod, axis=["lat", "lon"])
    assert res.dims == ("time",)
    # Non-reduction (loop) dimension keeps the input chunking.
    assert res.data.chunks[0] == obs.chunksizes["time"]
    np.testing.assert_allclose(res.compute().values, MdnO(obs_np, mod_np, axis=(1, 2)), rtol=1e-10)


def test_pearson_and_ranks_lazy_and_correct(data):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 40)
    mod = _lazy(mod_np, coords, 40)
    for fn in (pearsonr, spearmanr, kendalltau):
        res = fn(obs, mod, axis="time")
        assert hasattr(res.data, "chunks"), fn.__name__
        np.testing.assert_allclose(res.compute().values, fn(obs_np, mod_np, axis=0), rtol=1e-8, atol=1e-10)


def test_contingency_lazy_and_correct(data):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 40)
    mod = _lazy(mod_np, coords, 40)
    res = HSS(obs, mod, minval=1.0, axis="time")
    assert hasattr(res.data, "chunks")
    np.testing.assert_allclose(res.compute().values, HSS(obs_np, mod_np, minval=1.0, axis=0))


@pytest.mark.parametrize("bin_range", [None, (-1.0, 3.0)])
@pytest.mark.parametrize(
    "fn",
    [KLDivergence, JensenShannonDivergence, MutualInformation],
    ids=["KL", "JS", "MI"],
)
def test_distribution_metrics_chunk_parallel(data, fn, bin_range):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 37)
    mod = _lazy(mod_np, coords, 41)  # different chunking on reduction axis
    kwargs = {"bins": 8}
    if bin_range is not None:
        kwargs["bin_range"] = bin_range
    res = fn(obs, mod, dim="time", **kwargs)
    assert hasattr(res.data, "chunks"), fn.__name__
    expected = np.stack([fn(obs_np[:, i, j], mod_np[:, i, j], **kwargs) for i in range(12) for j in range(10)]).reshape(
        12, 10
    )
    np.testing.assert_allclose(res.compute().values, expected, rtol=1e-8, atol=1e-10)


def test_distribution_mismatched_noncore_chunks():
    """KL/JS/MI must work when obs/mod chunk non-core dims differently."""
    rng = np.random.default_rng(11)
    obs_np = rng.normal(0, 1, (120, 6))
    mod_np = rng.normal(0.4, 1.1, (120, 6))
    coords = {"t": np.arange(120), "x": np.arange(6)}
    obs = xr.DataArray(obs_np, dims=["t", "x"], coords=coords).chunk({"t": 30, "x": 4})
    mod = xr.DataArray(mod_np, dims=["t", "x"], coords=coords).chunk({"t": 17, "x": 2})
    for fn in (KLDivergence, JensenShannonDivergence, MutualInformation):
        for kwargs in ({}, {"bin_range": (-3.0, 3.0)}):
            res = fn(obs, mod, dim="t", bins=8, **kwargs)
            assert hasattr(res.data, "chunks"), fn.__name__
            expected = np.array([fn(obs_np[:, j], mod_np[:, j], bins=8, **kwargs) for j in range(6)])
            np.testing.assert_allclose(res.compute().values, expected, rtol=1e-8, atol=1e-10)


def test_stats_bundle_contingency_matches_individual_scores(data):
    """stats() derives contingency scores from one shared table; values must
    match the individual score functions.
    """
    import monet_stats as ms
    from monet_stats.contingency_metrics import CSI, ETS, FAR, FBI, HSS, POD, TSS

    obs_np, mod_np, coords = data
    ds = xr.Dataset(
        {"Obs": (["time", "lat", "lon"], obs_np), "Mod": (["time", "lat", "lon"], mod_np)},
        coords=coords,
    ).chunk({"time": 41})
    results = ms.stats(ds, obs_name="Obs", mod_name="Mod", threshold=1.0, axis="time")
    for key, fn in [("POD", POD), ("FAR", FAR), ("HSS", HSS), ("CSI", CSI), ("TSS", TSS), ("ETS", ETS), ("FBI", FBI)]:
        expected = fn(obs_np, mod_np, minval=1.0, axis=0)
        np.testing.assert_allclose(np.asarray(results[key]), expected, err_msg=key)


def test_reliability_diagram_chunk_parallel():
    rng = np.random.default_rng(7)
    obs_np = (rng.random((400, 5)) > 0.5).astype(float)
    prob_np = np.clip(obs_np + rng.normal(0, 0.3, obs_np.shape), 0, 1)
    prob_np[::97] = np.nan  # invalid probabilities are excluded (upstream semantics)
    dims = ["t", "x"]
    coords = {"t": np.arange(400), "x": np.arange(5)}
    obs = xr.DataArray(obs_np, dims=dims, coords=coords).chunk({"t": 33})
    prob = xr.DataArray(prob_np, dims=dims, coords=coords).chunk({"t": 39})

    res = reliability_diagram(obs, prob, dim="t", n_bins=10).compute()
    for j in range(5):
        expected = reliability_diagram(obs_np[:, j], prob_np[:, j], axis=0, n_bins=10)
        for key in expected:
            np.testing.assert_allclose(
                res[key].isel(x=j).values, np.asarray(expected[key]), equal_nan=True, err_msg=key
            )


def test_sal_spatial_multichunk_lazy():
    rng = np.random.default_rng(1)
    obs_np = rng.random((2, 18, 16))
    mod_np = obs_np + rng.normal(0, 0.1, obs_np.shape)
    dims = ["time", "lat", "lon"]
    obs = xr.DataArray(obs_np, dims=dims).chunk({"time": 1, "lat": 5, "lon": 7})
    mod = xr.DataArray(mod_np, dims=dims).chunk({"time": 1, "lat": 5, "lon": 7})
    s_lazy, a_lazy, l_lazy = SAL(obs, mod)
    assert hasattr(s_lazy.data, "chunks")
    s_eager, a_eager, l_eager = SAL(xr.DataArray(obs_np, dims=dims), xr.DataArray(mod_np, dims=dims))
    np.testing.assert_allclose(s_lazy.compute().values, s_eager.values)
    np.testing.assert_allclose(a_lazy.compute().values, a_eager.values)
    np.testing.assert_allclose(l_lazy.compute().values, l_eager.values)


def test_percentile_and_peak_timing_multichunk(data):
    obs_np, _, coords = data
    obs = _lazy(obs_np, coords, 29)
    pct = percentile(obs, q=90, dim="time")
    assert hasattr(pct.data, "chunks")
    np.testing.assert_allclose(pct.compute().values, np.nanpercentile(obs_np, 90, axis=0))

    da = obs.assign_coords(time=np.arange(360))
    peak = peak_timing(da, dim="time")
    assert hasattr(peak.data, "chunks")
    expected_idx = np.nanargmax(obs_np, axis=0)
    np.testing.assert_array_equal(peak.compute().values, expected_idx)


def test_normalize_robust_lazy(data):
    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 43)
    mod = _lazy(mod_np, coords, 43)
    obs_norm, mod_norm = normalize_data(obs, mod, method="robust", dim="time")
    assert hasattr(obs_norm.data, "chunks")
    exp_obs, exp_mod = normalize_data(
        xr.DataArray(obs_np, dims=DIMS, coords=coords),
        xr.DataArray(mod_np, dims=DIMS, coords=coords),
        method="robust",
        dim="time",
    )
    np.testing.assert_allclose(obs_norm.compute().values, exp_obs.values)
    np.testing.assert_allclose(mod_norm.compute().values, exp_mod.values)


def test_ensure_single_chunk_noop_and_warning(monkeypatch):
    import monet_stats.utils_stats as utils

    da = xr.DataArray(np.zeros((10, 4)), dims=["t", "x"]).chunk({"t": -1})
    assert ensure_single_chunk(da, "t") is da

    monkeypatch.setattr(utils, "_SINGLE_CHUNK_WARN_BYTES", 1)
    lazy = xr.DataArray(np.zeros((100, 4)), dims=["t", "x"]).chunk({"t": 10})
    with pytest.warns(UserWarning, match="single chunk"):
        ensure_single_chunk(lazy, "t")


def test_mixed_lazy_and_ndarray_inputs_stay_lazy(data):
    """Mixed (lazy DataArray, ndarray) pairs must not materialize or crash."""
    from monet_stats.contingency_metrics import HSS as _HSS

    obs_np, mod_np, coords = data
    obs_lazy = _lazy(obs_np, coords, 40)
    mod_lazy = _lazy(mod_np, coords, 40)
    cases = [
        (MB, {}, "axis"),
        (MdnB, {}, "axis"),
        (pearsonr, {}, "axis"),
        (NMdnB, {}, "axis"),
    ]
    for fn, kw, axname in cases:
        for a, b in [(obs_lazy, mod_np), (obs_np, mod_lazy)]:
            res = fn(a, b, **{axname: "time"}, **kw)
            assert hasattr(res.data, "chunks"), fn.__name__
            np.testing.assert_allclose(res.compute().values, fn(obs_np, mod_np, axis=0))
    # Contingency (attrs handling) and KL with mixed inputs
    for a, b in [(obs_lazy, mod_np), (obs_np, mod_lazy)]:
        res = _HSS(a, b, minval=1.0, axis="time")
        assert hasattr(res.data, "chunks")
        np.testing.assert_allclose(res.compute().values, _HSS(obs_np, mod_np, minval=1.0, axis=0))
        res = KLDivergence(a, b, dim="time", bins=8)
        assert hasattr(res.data, "chunks")


def test_mixed_ensemble_inputs_stay_lazy():
    from monet_stats.spatial_ensemble_metrics import CRPS, rank_histogram

    rng = np.random.default_rng(3)
    ens = rng.random((8, 60, 3))
    obs = rng.random((60, 3))
    ens_lazy = xr.DataArray(ens, dims=["member", "t", "x"]).chunk({"member": 3, "t": 11})
    obs_lazy = xr.DataArray(obs, dims=["t", "x"]).chunk({"t": 11})
    for fn, lazy_args, exp_args in [
        (CRPS, (ens_lazy, obs), (ens, obs)),
        (CRPS, (ens, obs_lazy), (ens, obs)),
        (rank_histogram, (ens_lazy, obs), (ens, obs)),
    ]:
        axis = "member" if isinstance(lazy_args[0], xr.DataArray) else 0
        res = fn(*lazy_args, axis=axis)
        assert hasattr(res.data, "chunks"), fn.__name__
        np.testing.assert_allclose(res.compute().values, fn(*exp_args, axis=0))


def test_single_input_metrics_mixed_str_axis(data):
    """MP/NO/NP (single-input metrics) accept str axes with mixed partners."""
    from monet_stats.error_metrics import MP, NO, NP

    obs_np, mod_np, coords = data
    obs_lazy = _lazy(obs_np, coords, 40)
    mod_lazy = _lazy(mod_np, coords, 40)
    np.testing.assert_allclose(MP(obs_lazy, mod_np, axis="time"), MP(obs_np, mod_np, axis=0))
    np.testing.assert_allclose(NO(obs_np, mod_lazy, axis="time"), NO(obs_np, mod_np, axis=0))
    np.testing.assert_allclose(NP(obs_lazy, mod_np, axis="time"), NP(obs_np, mod_np, axis=0))
    # And with the used input lazy, results stay lazy.
    assert hasattr(MP(obs_np, mod_lazy, axis="time").data, "chunks")
    assert hasattr(NO(obs_lazy, mod_np, axis="time").data, "chunks")


def test_spectral_and_detrend_dim_not_last():
    """FFT/Welch/detrend/KZ must reduce along `dim`, not the last axis."""
    from scipy.ndimage import convolve1d
    from scipy.signal import detrend as sp_detrend
    from scipy.signal import welch

    from monet_stats.analysis import detrend as analysis_detrend
    from monet_stats.analysis import fft_analysis, kz_filter, power_spectrum

    rng = np.random.default_rng(5)
    arr = rng.random((120, 6, 5))  # time is FIRST, not last
    eager = xr.DataArray(arr, dims=["time", "lat", "lon"])
    lazy = eager.chunk({"time": 17, "lat": 4, "lon": 3})

    for da in (eager, lazy):
        np.testing.assert_allclose(fft_analysis(da, dim="time", output="complex").values, np.fft.fft(arr, axis=0))
        np.testing.assert_allclose(analysis_detrend(da, dim="time").values, sp_detrend(arr, axis=0))
        _, exp_psd = welch(arr, axis=0, nperseg=120)
        # power_spectrum output dims are (lat, lon, frequency)
        np.testing.assert_allclose(power_spectrum(da, dim="time").values, np.transpose(exp_psd, (1, 2, 0)))
        box = np.ones(3) / 3
        kernel = np.convolve(np.convolve(box, box), box)
        np.testing.assert_allclose(
            kz_filter(da, m=3, k=3, dim="time").values,
            convolve1d(arr, kernel, axis=0, mode="constant", cval=np.nan),
        )


def test_find_storm_center_multichunk():
    from monet_stats.track_metrics import find_storm_center

    rng = np.random.default_rng(2)
    arr = rng.random((3, 30, 40))
    coords = {"time": [0, 1, 2], "lat": np.arange(30), "lon": np.arange(40)}
    eager = xr.DataArray(arr, dims=["time", "lat", "lon"], coords=coords)
    lazy = eager.chunk({"time": 2, "lat": 7, "lon": 9})
    for method in ("min", "max"):
        res = find_storm_center(lazy, method=method, dim="time")
        fn = np.argmin if method == "min" else np.argmax
        exp_lat = [np.unravel_index(fn(arr[t]), arr[t].shape)[0] for t in range(3)]
        exp_lon = [np.unravel_index(fn(arr[t]), arr[t].shape)[1] for t in range(3)]
        np.testing.assert_allclose(res["lat"].values, exp_lat)
        np.testing.assert_allclose(res["lon"].values, exp_lon)


def test_bootstrap_seeded_reproducible_across_chunking():
    from monet_stats.error_metrics import RMSE as _RMSE
    from monet_stats.uncertainty import block_bootstrap

    rng = np.random.default_rng(0)
    obs_np = rng.random((200, 4))
    mod_np = obs_np + rng.normal(0, 0.1, obs_np.shape)
    coords = {"time": np.arange(200), "x": np.arange(4)}
    results = []
    for chunk in (10, 77):
        obs = xr.DataArray(obs_np, dims=["time", "x"], coords=coords).chunk({"time": chunk})
        mod = xr.DataArray(mod_np, dims=["time", "x"], coords=coords).chunk({"time": chunk})
        results.append(block_bootstrap(obs, mod, _RMSE, n_boot=30, dim="time", seed=42).compute())
    for key in results[0].data_vars:
        np.testing.assert_allclose(results[0][key].values, results[1][key].values)


def test_chunk_recommendations_agree():
    from monet_stats.performance import get_chunk_recommendation

    da = xr.DataArray(np.zeros((500, 40, 30)), dims=["time", "lat", "lon"])
    assert recommend_chunks(da, target_bytes=1024 * 1024) == get_chunk_recommendation(da, target_mb=1.0)


def test_dataset_paths_lazy(data):
    """Dataset (not just DataArray) analysis/accessor paths stay lazy."""
    import pandas as pd

    from monet_stats.analysis import climatology, percentile, weighted_spatial_mean

    obs_np, _, _ = data
    times = pd.date_range("2021-01-01", periods=obs_np.shape[0], freq="h")
    ds = xr.Dataset(
        {"v": (["time", "lat", "lon"], obs_np), "w": (["time", "lat", "lon"], obs_np * 2)},
        coords={"time": times, "lat": np.arange(12), "lon": np.arange(10)},
    )
    ds_lazy = ds.chunk({"time": 31})
    for fn in (
        lambda d: percentile(d, q=50, dim="time"),
        lambda d: climatology(d),
        lambda d: weighted_spatial_mean(d),
    ):
        res = fn(ds_lazy)
        assert any(hasattr(v.data, "chunks") for v in res.data_vars.values())
        expected = fn(ds)
        for v in expected.data_vars:
            np.testing.assert_allclose(res[v].values, expected[v].values, equal_nan=True)


def test_lazy_pair_chunk_unification():
    """Coprime obs/mod chunking must not explode into a union partition."""
    from monet_stats.utils_stats import _align_mixed_pair

    rng = np.random.default_rng(0)
    obs_np = rng.random((1000, 4))
    mod_np = obs_np + 0.1
    obs = xr.DataArray(obs_np, dims=["t", "x"]).chunk({"t": 97})
    mod = xr.DataArray(mod_np, dims=["t", "x"]).chunk({"t": 31})
    _, mod_unified = _align_mixed_pair(obs, mod)
    assert mod_unified.chunksizes == obs.chunksizes

    res = MB(obs, mod, axis="t")
    assert hasattr(res.data, "chunks")
    np.testing.assert_allclose(res.compute().values, MB(obs_np, mod_np, axis=0))


def test_find_storm_centers_chunk_invariant():
    """Storm-center detection must not depend on loop-dim chunking."""
    from monet_stats.track_metrics import find_storm_centers

    rng = np.random.default_rng(0)
    field = rng.normal(1000, 20, (4, 24, 22))
    coords = {"time": [0, 1, 2, 3], "lat": np.arange(24.0), "lon": np.arange(22.0)}

    def mk(chunk=None):
        da = xr.DataArray(field.copy(), dims=["time", "lat", "lon"], coords=coords)
        return da.chunk(chunk) if chunk else da

    expected = find_storm_centers(mk(), window_size=5, method="min").values
    for chunk in ({"time": 1, "lat": 3, "lon": 4}, {"time": 2, "lat": 5, "lon": 7}):
        got = find_storm_centers(mk(chunk), window_size=5, method="min").compute().values
        np.testing.assert_array_equal(got, expected)


def test_peak_median_default_axis_lazy():
    """MdnPE with default axis (0-d intermediate) must work lazily."""
    from monet_stats.relative_metrics import MdnPE, NMdnPE

    rng = np.random.default_rng(2)
    obs_np = np.abs(rng.normal(10, 3, (60, 4))) + 1
    mod_np = obs_np + rng.normal(0, 1, (60, 4))
    coords = {"time": np.arange(60), "x": np.arange(4)}
    obs = xr.DataArray(obs_np, dims=["time", "x"], coords=coords).chunk({"time": 7})
    mod = xr.DataArray(mod_np, dims=["time", "x"], coords=coords).chunk({"time": 7})
    np.testing.assert_allclose(float(MdnPE(obs, mod).compute().values), float(MdnPE(obs_np, mod_np)))
    np.testing.assert_allclose(
        float(NMdnPE(obs, mod, paxis=["time", "x"]).compute().values), float(NMdnPE(obs_np, mod_np, paxis=(0, 1)))
    )


def test_threshold_sweep_blocked_matches_direct():
    """Blocked threshold sweeps (>64 thresholds) match per-threshold scores."""
    from monet_stats.contingency_metrics import HSS, HSS_max_threshold

    rng = np.random.default_rng(4)
    obs_np = rng.random(300) * 2
    mod_np = obs_np + rng.normal(0, 0.3, 300)
    thresholds = np.arange(0.0, 2.0, 0.01)  # 200 thresholds -> several blocks
    opt, best = HSS_max_threshold(obs_np, mod_np, 0.0, 2.0, 0.01)
    scores = [HSS(obs_np, mod_np, minval=t) for t in thresholds]
    idx = int(np.nanargmax(scores))
    np.testing.assert_allclose(float(opt), float(thresholds[idx]))
    np.testing.assert_allclose(float(best), float(scores[idx]))

    obs = xr.DataArray(obs_np, dims=["t"]).chunk({"t": 29})
    mod = xr.DataArray(mod_np, dims=["t"]).chunk({"t": 31})
    opt_lazy, best_lazy = HSS_max_threshold(obs, mod, 0.0, 2.0, 0.01)
    np.testing.assert_allclose(float(opt_lazy.compute().values), float(thresholds[idx]))
    np.testing.assert_allclose(float(best_lazy.compute().values), float(scores[idx]))


def test_calculate_grid_area_curvilinear_lazy():
    from monet_stats.analysis import calculate_grid_area

    rng = np.random.default_rng(6)
    lat_np = 45 + rng.normal(0, 0.1, (12, 14))
    lon_np = 7 + rng.normal(0, 0.1, (12, 14))
    ds = xr.Dataset({"lat": (("y", "x"), lat_np), "lon": (("y", "x"), lon_np), "v": (("y", "x"), rng.random((12, 14)))})
    lazy = ds.chunk({"y": 5})
    area_lazy = calculate_grid_area(lazy, lat_dim="lat", lon_dim="lon")
    assert hasattr(area_lazy.data, "chunks")
    np.testing.assert_allclose(area_lazy.compute().values, calculate_grid_area(ds, lat_dim="lat", lon_dim="lon").values)


def test_translation_speed_mixed_inputs():
    from monet_stats.track_metrics import translation_speed

    rng = np.random.default_rng(8)
    lat_np = np.cumsum(rng.normal(0, 0.1, 30))
    lon_np = np.cumsum(rng.normal(0, 0.1, 30))
    time = np.arange(30, dtype=float)
    lon_lazy = xr.DataArray(lon_np, dims=["time"]).chunk({"time": 7})
    res = translation_speed(lat=lat_np, lon=lon_lazy, time=time)
    assert hasattr(res.data, "chunks")
    np.testing.assert_allclose(res.compute().values, translation_speed(lat=lat_np, lon=lon_np, time=time))


def test_paired_moment_metrics_lazy_matches_eager(data):
    """pearsonr/R2/KGE/taylor/CCC/AC/WDAC via the two-pass moment kernel."""
    from monet_stats.correlation_metrics import AC, CCC, KGE, R2, WDAC, pearsonr, taylor_skill

    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 25)
    mod = _lazy(mod_np, coords, 31)
    obs_e = xr.DataArray(obs_np, dims=DIMS, coords=coords)
    mod_e = xr.DataArray(mod_np, dims=DIMS, coords=coords)
    for fn in (pearsonr, R2, KGE, taylor_skill, CCC, AC, WDAC):
        res = fn(obs, mod, axis="time")
        assert hasattr(res.data, "chunks"), fn.__name__
        np.testing.assert_allclose(res.compute().values, fn(obs_e, mod_e, axis="time").values, equal_nan=True)


def test_anomaly_and_bss_kernels_lazy_matches_eager(data):
    from monet_stats.contingency_metrics import BSS_binary
    from monet_stats.correlation_metrics import anomaly_correlation
    from monet_stats.spatial_ensemble_metrics import BSS

    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 29)
    mod = _lazy(mod_np, coords, 37)
    obs_e = xr.DataArray(obs_np, dims=DIMS, coords=coords)
    mod_e = xr.DataArray(mod_np, dims=DIMS, coords=coords)
    clim = xr.DataArray(np.full_like(obs_np, 0.7), dims=DIMS, coords=coords).chunk({"time": 41})
    clim_e = xr.DataArray(np.full_like(obs_np, 0.7), dims=DIMS, coords=coords)
    for centered in (False, True):
        res = anomaly_correlation(obs, mod, clim, dim="time", centered=centered)
        assert hasattr(res.data, "chunks")
        np.testing.assert_allclose(
            res.compute().values, anomaly_correlation(obs_e, mod_e, clim_e, dim="time", centered=centered).values
        )
    prob = xr.DataArray(np.clip(mod_np, 0, 1.2), dims=DIMS, coords=coords).chunk({"time": 19})
    prob_e = xr.DataArray(np.clip(mod_np, 0, 1.2), dims=DIMS, coords=coords)
    for kwargs_lazy, kwargs_eager in [
        ({}, {}),
        ({"reference": 0.3}, {"reference": 0.3}),
        ({"reference": prob}, {"reference": prob_e}),
    ]:
        res = BSS(obs, prob, dim="time", **kwargs_lazy)
        assert hasattr(res.data, "chunks")
        np.testing.assert_allclose(
            res.compute().values, BSS(obs_e, prob_e, dim="time", **kwargs_eager).values, equal_nan=True
        )
    res = BSS_binary(obs, mod, threshold=1.0, axis="time")
    assert hasattr(res.data, "chunks")
    np.testing.assert_allclose(
        res.compute().values, BSS_binary(obs_e, mod_e, threshold=1.0, axis="time").values, equal_nan=True
    )


def test_vectorized_histogram_kernel_many_sites():
    """Exercise the >=256-row vectorized histogram path with tied data."""
    rng = np.random.default_rng(7)
    obs_np = rng.integers(0, 8, size=(200, 300)).astype(float) * 0.5
    mod_np = obs_np + rng.integers(-1, 2, size=obs_np.shape) * 0.5
    obs_np[:, 0] = 2.0
    mod_np[:, 0] = 2.0
    obs_np[::37, :] = np.nan
    coords = {"t": np.arange(200), "x": np.arange(300)}
    obs = xr.DataArray(obs_np, dims=["t", "x"], coords=coords).chunk({"t": 37, "x": 64})
    mod = xr.DataArray(mod_np, dims=["t", "x"], coords=coords).chunk({"t": 41, "x": 48})
    for fn in (KLDivergence, JensenShannonDivergence, MutualInformation):
        for kwargs in ({}, {"bin_range": (0.0, 3.5)}):
            res = fn(obs, mod, dim="t", bins=10, **kwargs)
            assert hasattr(res.data, "chunks"), fn.__name__
            expected = np.array([fn(obs_np[:, j], mod_np[:, j], bins=10, **kwargs) for j in range(300)])
            np.testing.assert_allclose(res.compute().values, expected, equal_nan=True, atol=1e-12)


def test_reliability_vectorized_kernel_many_sites():
    rng = np.random.default_rng(3)
    obs_np = (rng.random((240, 300)) > 0.5).astype(float)
    prob_np = np.clip(obs_np + rng.normal(0, 0.3, obs_np.shape), 0, 1)
    prob_np[::29, :] = np.nan
    coords = {"t": np.arange(240), "x": np.arange(300)}
    obs = xr.DataArray(obs_np, dims=["t", "x"], coords=coords).chunk({"t": 31, "x": 64})
    prob = xr.DataArray(prob_np, dims=["t", "x"], coords=coords).chunk({"t": 31, "x": 48})
    res = reliability_diagram(obs, prob, dim="t", n_bins=10).compute()
    for j in (0, 1, 17, 299):
        expected = reliability_diagram(obs_np[:, j], prob_np[:, j], axis=0, n_bins=10)
        for key in expected:
            np.testing.assert_allclose(res[key].isel(x=j).values, np.asarray(expected[key]), equal_nan=True)


def test_eager_lazy_consistency_asymmetric_nan():
    """Eager NumPy and xarray paths must agree under asymmetric NaNs."""
    from monet_stats.correlation_metrics import (
        AC,
        CCC,
        E1,
        KGE,
        WDAC,
        WDIOA,
        E1_prime,
        IOA_prime,
        WDIOA_m,
        d1,
        taylor_skill,
    )
    from monet_stats.error_metrics import (
        CORR_INDEX,
        IOA,
        MASE,
        NMSE,
        NO,
        NP,
        VOLUMETRIC_ERROR,
        MAE_norm,
        MedAE,
        NMdnGE,
        NSE_beta,
        RMSE_norm,
    )
    from monet_stats.relative_metrics import MPE, NMdnB

    rng = np.random.default_rng(0)
    obs_np = rng.random((7, 5)) * 360
    mod_np = obs_np + rng.normal(0, 20, obs_np.shape)
    obs_np[1, 2] = np.nan
    mod_np[2, 2] = np.nan
    obs = xr.DataArray(obs_np, dims=["t", "x"])
    mod = xr.DataArray(mod_np, dims=["t", "x"])
    fns = [
        IOA,
        NMSE,
        NSE_beta,
        RMSE_norm,
        MAE_norm,
        VOLUMETRIC_ERROR,
        MASE,
        MedAE,
        NMdnGE,
        NP,
        NO,
        CORR_INDEX,
        NMdnB,
        MPE,
        CCC,
        KGE,
        AC,
        WDAC,
        taylor_skill,
        d1,
        E1,
        E1_prime,
        IOA_prime,
        WDIOA,
        WDIOA_m,
    ]
    for fn in fns:
        for kwargs_lazy, kwargs_eager in [({}, {}), ({"axis": "t"}, {"axis": 0})]:
            lazy = fn(obs, mod, **kwargs_lazy)
            eager = fn(obs_np, mod_np, **kwargs_eager)
            np.testing.assert_allclose(
                np.asarray(lazy.values if hasattr(lazy, "values") else lazy, dtype=float),
                np.asarray(eager, dtype=float),
                equal_nan=True,
                err_msg=fn.__name__,
            )


def test_ioa_family_kernels_lazy_matches_eager(data):
    from monet_stats.correlation_metrics import E1, WDIOA, E1_prime, IOA_prime, WDIOA_m, d1
    from monet_stats.error_metrics import IOA

    obs_np, mod_np, coords = data
    obs = _lazy(obs_np, coords, 40)
    mod = _lazy(mod_np, coords, 40)
    obs_e = xr.DataArray(obs_np, dims=DIMS, coords=coords)
    mod_e = xr.DataArray(mod_np, dims=DIMS, coords=coords)
    for fn in (IOA, IOA_prime, d1, E1, E1_prime, WDIOA, WDIOA_m):
        res = fn(obs, mod, axis="time")
        assert hasattr(res.data, "chunks"), fn.__name__
        np.testing.assert_allclose(res.compute().values, fn(obs_e, mod_e, axis="time").values, equal_nan=True)


def test_spread_error_fss_lazy_matches_eager():
    from monet_stats.spatial_ensemble_metrics import spread_error
    from monet_stats.spatial_skill_metrics import FSS

    rng = np.random.default_rng(2)
    ens = rng.random((8, 120, 6))
    obs = rng.random((120, 6))
    ens_d = xr.DataArray(ens, dims=["member", "t", "x"]).chunk({"member": 3, "t": 29})
    obs_d = xr.DataArray(obs, dims=["t", "x"]).chunk({"t": 31})
    s_lazy, e_lazy = spread_error(ens_d, obs_d, axis="member", dim="t")
    s_eager, e_eager = spread_error(
        xr.DataArray(ens, dims=["member", "t", "x"]), xr.DataArray(obs, dims=["t", "x"]), axis="member", dim="t"
    )
    np.testing.assert_allclose(s_lazy.compute().values, s_eager.values, equal_nan=True)
    np.testing.assert_allclose(e_lazy.compute().values, e_eager.values, equal_nan=True)

    field_o = rng.random((60, 14, 13))
    field_m = field_o + rng.normal(0, 0.1, field_o.shape)
    fo_d = xr.DataArray(field_o, dims=["t", "lat", "lon"]).chunk({"t": 13, "lat": 5})
    fm_d = xr.DataArray(field_m, dims=["t", "lat", "lon"]).chunk({"t": 17, "lon": 6})
    fo_e = xr.DataArray(field_o, dims=["t", "lat", "lon"])
    fm_e = xr.DataArray(field_m, dims=["t", "lat", "lon"])
    for kwargs in ({}, {"boundary": "valid"}, {"boundary": "periodic"}):
        res = FSS(fo_d, fm_d, window_size=3, threshold=0.5, dim=["lat", "lon"], **kwargs)
        assert hasattr(res.data, "chunks")
        np.testing.assert_allclose(
            res.compute().values, FSS(fo_e, fm_e, window_size=3, threshold=0.5, dim=["lat", "lon"], **kwargs).values
        )


def test_coe_coordinate_units_contract():
    from monet_stats.error_metrics import COE

    obs_np = np.zeros((5, 5))
    obs_np[2, 2] = 1.0
    mod_np = np.zeros((5, 5))
    mod_np[3, 3] = 1.0
    # NumPy path: dimensionless indices.
    np.testing.assert_allclose(COE(obs_np, mod_np), np.sqrt(2))
    # Xarray path with numeric coordinates: coordinate units (spacing 10).
    coords = {"y": np.arange(5) * 10.0, "x": np.arange(5) * 10.0}
    obs = xr.DataArray(obs_np, dims=["y", "x"], coords=coords)
    mod = xr.DataArray(mod_np, dims=["y", "x"], coords=coords)
    np.testing.assert_allclose(float(COE(obs, mod).values), np.sqrt(200.0))


def test_mixed_eager_dask_histogram(data):
    obs_np, mod_np, coords = data
    obs_lazy = _lazy(obs_np, coords, 40)
    mod_eager = xr.DataArray(mod_np, dims=DIMS, coords=coords)
    res = KLDivergence(obs_lazy, mod_eager, dim="time", bins=8)
    assert hasattr(res.data, "chunks")
    expected = np.array(
        [KLDivergence(obs_np[:, i, j], mod_np[:, i, j], bins=8) for i in range(12) for j in range(10)]
    ).reshape(12, 10)
    np.testing.assert_allclose(res.compute().values, expected, equal_nan=True)


def test_rectilinear_bounds_lazy_construction():
    from monet_stats.analysis import calculate_grid_area

    lat = np.array([0.0, 10, 20, 30])
    lon = np.array([0.0, 10, 20, 30])
    lat_b = np.stack([lat - 5, lat + 5], axis=-1)
    lon_b = np.stack([lon - 5, lon + 5], axis=-1)
    ds = xr.Dataset(
        {"v": (("lat", "lon"), np.ones((4, 4)))},
        coords={
            "lat": ("lat", lat, {"bounds": "lat_bnds"}),
            "lon": ("lon", lon, {"bounds": "lon_bnds"}),
            "lat_bnds": (("lat", "bounds"), lat_b),
            "lon_bnds": (("lon", "bounds"), lon_b),
        },
    )
    area_lazy = calculate_grid_area(ds.chunk({"lat": 2, "lon": 2}))
    assert hasattr(area_lazy.data, "chunks")
    np.testing.assert_allclose(area_lazy.compute().values, calculate_grid_area(ds).values)


def test_recommend_chunks_targets_bytes():
    import dask.array as da

    arr = xr.DataArray(da.zeros((100_000, 200, 200), chunks=(1000, 200, 200)), dims=["time", "lat", "lon"])
    chunks = recommend_chunks(arr)
    assert chunk_bytes(arr, chunks) <= 128 * 1024 * 1024
    assert set(chunks) == {"time", "lat", "lon"}
    assert all(v >= 1 for v in chunks.values())

    small = xr.DataArray(np.zeros((5, 4)), dims=["t", "x"])
    assert recommend_chunks(small) == {"t": 5, "x": 4}
    assert chunk_bytes(small) == 5 * 4 * small.dtype.itemsize

    with pytest.raises(ValueError):
        recommend_chunks(small, target_bytes=0)
