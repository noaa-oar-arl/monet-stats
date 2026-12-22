"""Tests for distribution metrics."""

import numpy as np
import pytest
import xarray as xr

from monet_stats.distribution_metrics import (
    EnergyDistance,
    JensenShannonDivergence,
    KLDivergence,
    MutualInformation,
    SinkhornDistance,
    WassersteinDistance,
)


def test_wasserstein_xarray_lazy():
    pytest.importorskip("dask.array")
    import dask.array as da

    obs = xr.DataArray(da.from_array(np.array([1, 2, 3]), chunks=3), dims="x")
    mod = xr.DataArray(da.from_array(np.array([2, 3, 4]), chunks=3), dims="x")
    res = WassersteinDistance(obs, mod)
    assert hasattr(res.data, "chunks")
    assert np.isclose(res.compute(), 1.0)


def test_kl_xarray_lazy():
    pytest.importorskip("dask.array")
    import dask.array as da

    obs_data = np.random.normal(0, 1, 1000)
    mod_data = np.random.normal(0.5, 1, 1000)
    obs = xr.DataArray(da.from_array(obs_data, chunks=500), dims="x")
    mod = xr.DataArray(da.from_array(mod_data, chunks=500), dims="x")
    res = KLDivergence(obs, mod, bins=10)
    assert hasattr(res.data, "chunks")
    val = res.compute()
    assert val > 0


def test_wasserstein_numpy():
    obs = np.array([1, 2, 3])
    mod = np.array([2, 3, 4])
    # Wasserstein distance between [1,2,3] and [2,3,4] is 1.0
    res = WassersteinDistance(obs, mod)
    assert np.isclose(res, 1.0)


def test_kl_numpy():
    obs = np.random.normal(0, 1, 1000)
    mod = np.random.normal(0, 1, 1000)
    res = KLDivergence(obs, mod, bins=10)
    # KL divergence of identical distributions should be small
    assert res < 0.1


# Distribution metrics expanded


def test_js_divergence_numpy():
    obs = np.random.normal(0, 1, 1000)
    mod = np.random.normal(0, 1, 1000)
    res = JensenShannonDivergence(obs, mod, bins=10)
    # JS divergence is symmetric and bounded [0, 1]
    assert 0 <= res <= 1.0

    # Same distribution should have small JS divergence
    res_same = JensenShannonDivergence(obs, obs, bins=10)
    assert res_same < 0.05


def test_energy_distance_numpy():
    obs = np.array([1, 2, 3])
    mod = np.array([1, 2, 3])
    res = EnergyDistance(obs, mod)
    assert np.isclose(res, 0.0)

    mod2 = np.array([2, 3, 4])
    res2 = EnergyDistance(obs, mod2)
    assert res2 > 0


def test_sinkhorn_distance_numpy():
    obs = np.array([1.0, 2.0])
    mod = np.array([1.0, 2.0])
    # For identical distributions, Sinkhorn should be small (depending on epsilon)
    res = SinkhornDistance(obs, mod, epsilon=0.1)
    assert res < 0.1

    mod2 = np.array([2.0, 3.0])
    res2 = SinkhornDistance(obs, mod2, epsilon=0.1)
    assert res2 > 0


def test_distribution_metrics_xarray_eager():
    obs = xr.DataArray(np.random.normal(0, 1, 100), dims="x")
    mod = xr.DataArray(np.random.normal(0.5, 1, 100), dims="x")

    js = JensenShannonDivergence(obs, mod, bins=10)
    energy = EnergyDistance(obs, mod)
    sinkhorn = SinkhornDistance(obs, mod)

    assert isinstance(js, xr.DataArray)
    assert isinstance(energy, xr.DataArray)
    assert isinstance(sinkhorn, xr.DataArray)

    assert "history" in js.attrs
    assert "history" in energy.attrs
    assert "history" in sinkhorn.attrs


def test_distribution_metrics_xarray_lazy():
    pytest.importorskip("dask.array")
    import dask.array as da

    obs_data = np.random.normal(0, 1, 100)
    mod_data = np.random.normal(0.5, 1, 100)
    obs = xr.DataArray(da.from_array(obs_data, chunks=50), dims="x")
    mod = xr.DataArray(da.from_array(mod_data, chunks=50), dims="x")

    js = JensenShannonDivergence(obs, mod, bins=10)
    energy = EnergyDistance(obs, mod)
    sinkhorn = SinkhornDistance(obs, mod)

    # Verify laziness
    assert hasattr(js.data, "chunks")
    assert hasattr(energy.data, "chunks")
    assert hasattr(sinkhorn.data, "chunks")

    # Compute and verify
    assert js.compute() >= 0
    assert energy.compute() >= 0
    assert sinkhorn.compute() >= 0


def test_accessor_distribution_metrics():
    obs = xr.DataArray(np.random.normal(0, 1, 100), dims="x")
    mod = xr.DataArray(np.random.normal(0.5, 1, 100), dims="x")

    js = mod.monet_stats.jensenshannon_divergence(obs, bins=10)
    energy = mod.monet_stats.energy_distance(obs)
    sinkhorn = mod.monet_stats.sinkhorn_distance(obs)

    assert isinstance(js, xr.DataArray)
    assert js >= 0
    assert energy >= 0
    assert sinkhorn >= 0


def test_multi_dim_numpy():
    obs = np.random.normal(0, 1, (2, 100))
    mod = np.random.normal(0.5, 1, (2, 100))

    # Test reduction along axis 1
    js = JensenShannonDivergence(obs, mod, axis=1, bins=10)
    energy = EnergyDistance(obs, mod, axis=1)
    sinkhorn = SinkhornDistance(obs, mod, axis=1)

    assert js.shape == (2,)
    assert energy.shape == (2,)
    assert sinkhorn.shape == (2,)


def test_quantile_bias_uses_a_matched_sample():
    from monet_stats.distribution_metrics import quantile_bias

    obs = xr.DataArray([0.0, 2.0, 100.0], dims="time")
    mod = xr.DataArray([3.0, 5.0, np.nan], dims="time")
    result = quantile_bias(obs, mod, q=[0.5, 0.95], dim="time")
    assert result.dims == ("quantile",)
    np.testing.assert_allclose(result, [3, 3])


# Mutual information


def test_mutual_information_numpy():
    # Independent variables should have MI close to 0
    np.random.seed(42)
    obs = np.random.normal(0, 1, 1000)
    mod = np.random.normal(0, 1, 1000)
    mi_indep = MutualInformation(obs, mod, bins=10)
    assert mi_indep < 0.1

    # Perfectly correlated variables should have high MI
    mi_perf = MutualInformation(obs, obs, bins=10)
    assert mi_perf > 1.0
    assert mi_perf > mi_indep


def test_mutual_information_numpy_multidim():
    # Test multi-dimensional numpy with axis
    np.random.seed(42)
    obs = np.random.normal(0, 1, (10, 100))
    mod = obs + np.random.normal(0, 0.1, (10, 100))

    # Reduce along last axis
    mi = MutualInformation(obs, mod, axis=1, bins=10)
    assert mi.shape == (10,)
    assert (mi > 0.5).all()

    # Check consistency with 1D
    mi_single = MutualInformation(obs[0], mod[0], bins=10)
    assert np.allclose(mi[0], mi_single)


def test_mutual_information_xarray():
    # Test with xarray DataArrays
    obs = xr.DataArray(np.random.normal(0, 1, (10, 10)), dims=("lat", "lon"))
    mod = xr.DataArray(np.random.normal(0, 1, (10, 10)), dims=("lat", "lon"))

    # Global MI
    mi_global = MutualInformation(obs, mod, bins=5)
    assert isinstance(mi_global, xr.DataArray)
    assert mi_global.ndim == 0

    # MI along a dimension
    mi_lat = MutualInformation(obs, mod, dim="lon", bins=5)
    assert isinstance(mi_lat, xr.DataArray)
    assert mi_lat.dims == ("lat",)
    assert len(mi_lat) == 10


def test_mutual_information_dask():
    # Test laziness and correctness with Dask
    pytest.importorskip("dask")

    obs = xr.DataArray(np.random.normal(0, 1, (20, 20)), dims=("x", "y")).chunk({"x": 10})
    mod = xr.DataArray(np.random.normal(0, 1, (20, 20)), dims=("x", "y")).chunk({"x": 10})

    mi = MutualInformation(obs, mod, dim="y", bins=5)

    # Check it's still lazy
    assert hasattr(mi.data, "dask")

    # Compute and check
    res = mi.compute()
    assert res.dims == ("x",)
    assert not np.isnan(res).all()


def test_mutual_information_provenance():
    obs = xr.DataArray([1.0, 2.0, 3.0], dims="t")
    mod = xr.DataArray([1.1, 1.9, 3.2], dims="t")

    mi = MutualInformation(obs, mod)
    assert "Mutual Information" in mi.attrs.get("history", "")


def test_mutual_information_nan_handling():
    obs = np.array([1, 2, np.nan, 4])
    mod = np.array([1.1, np.nan, 2.9, 4.1])

    # Should handle NaNs by ignoring them in joint histogram
    mi = MutualInformation(obs, mod, bins=5)
    assert not np.isnan(mi)

    # All NaN should return NaN
    mi_all_nan = MutualInformation(np.array([np.nan]), np.array([np.nan]))
    assert np.isnan(mi_all_nan)


def test_accessor_mutual_information():
    obs = xr.DataArray(np.random.rand(100), dims="time")
    mod = xr.DataArray(np.random.rand(100), dims="time")

    # Test via accessor
    mi = mod.monet_stats.mutual_information(obs, bins=5)
    assert isinstance(mi, xr.DataArray)
    assert mi.ndim == 0
