"""Aero Protocol: paired_block_bootstrap stays lazy on Dask inputs.

monet-stats must handle dask/xarray natively: calling the bootstrap builds a
graph, and nothing executes until .compute(). This is what lets a workflow
submit ONE Dask task per (region, lead) cell and have the cluster run them in
parallel, instead of each call eagerly computing inside a single worker.
"""

import numpy as np
import pytest
import xarray as xr

da = pytest.importorskip("dask.array")

from monet_stats.uncertainty import (  # noqa: E402  (importorskip must run first)
    paired_block_bootstrap,
    stack_for_block_bootstrap,
)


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
