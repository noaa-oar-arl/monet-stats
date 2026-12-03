"""Time-major stacking for block bootstraps.

A block bootstrap resamples consecutive observations, so the flattened order must
keep temporal neighbours together. Verification arrays are multi-dimensional
(``time`` x station), and flattening in native array order can interleave times —
which silently turns a block bootstrap into an i.i.d. one.
"""

import numpy as np
import xarray as xr

from monet_stats.uncertainty import stack_for_block_bootstrap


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
