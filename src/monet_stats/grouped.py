"""Grouped sufficient-statistics reductions (one flox pass per metric set).

Why this exists
---------------
Per-region analyses used to run a full metric computation for every region and
every metric. With 58 IPCC AR6 regions and 5 metrics that is 290 passes over the
data, and each metric re-derives the same sums. This module collapses the work
into a small number of *grouped* reductions: one pass collects the sufficient
statistics (Σw, Σwx, Σwy, Σwx², Σwy², Σwxy, Σw|y-x|) for **all** groups at
once, and every derivable metric is then arithmetic on those sums.

xarray routes `groupby(...).sum()` through `flox` when it is installed, which
turns the grouped reduction into a single fused pass. `flox` is optional: the
same code runs through xarray's built-in groupby when it is absent, just
without the fused-kernel speedup.

Scope
-----
Only metrics expressible from sums (+ weighted means) are handled:

``rmse``, ``mb``/``bias``, ``mae``, ``r2``, ``corr``/``r``, ``ioa_m``, ``nse``

Metrics that need the raw distribution (e.g. ``fac2``, ``wasserstein``,
``fss``, ``vets``, ``d1``, ``e1``, ``ac``) are reported as unsupported so the
caller can fall back to the per-group path for exactly those.

Results stay xarray-native: :func:`grouped_metrics_dataset` returns one
labeled Dataset (one variable per metric over the group dimension), and
:func:`split_group_dataset` expands a composite group coordinate into one
dimension per key. No nested dicts or string-encoded keys cross this API.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, cast

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

#: Metrics derivable from grouped sums of obs/model (and their products).
DERIVABLE_METRICS = frozenset({"rmse", "mb", "bias", "mbiass", "mae", "r2", "corr", "r", "ioa_m", "nse", "msess", "n"})

_ALIASES = {
    "bias": "mb",
    "mbiass": "mb",
    "r": "corr",
}


def supported_metrics(metrics: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split requested metrics into (derivable, unsupported) names."""
    derivable: list[str] = []
    unsupported: list[str] = []
    for metric in metrics:
        key = _ALIASES.get(str(metric).lower(), str(metric).lower())
        (derivable if key in DERIVABLE_METRICS else unsupported).append(str(metric))
    return derivable, unsupported


def _grouped_sums(data: xr.Dataset, group: Any, obs: str, mod: str, weights: str | None) -> xr.Dataset:
    """Collect weighted sufficient statistics for every group in one pass.

    Returns a Dataset indexed by the group coordinate with variables
    ``w, wx, wy, wxx, wyy, wxy, wad`` (weights, Σw·obs, Σw·mod, ..., and
    Σw|mod-obs| used for MAE).
    """
    group = _materialize_labels(group)
    obs_da = data[obs]
    mod_da = data[mod]
    if weights is not None:
        w = data[weights]
    else:
        w = xr.ones_like(obs_da)
    diff = mod_da - obs_da
    fields = xr.Dataset(
        {
            "w": w,
            "wx": w * obs_da,
            "wy": w * mod_da,
            "wxx": w * obs_da**2,
            "wyy": w * mod_da**2,
            "wxy": w * obs_da * mod_da,
            "wad": w * abs(diff),
            # Count of valid (non-NaN) observation/model pairs.
            "n": xr.where(np.isfinite(obs_da) & np.isfinite(mod_da), 1, 0),
        }
    )
    # NOTE: pairs are only meaningful where BOTH sides are finite; masking here
    # keeps sums consistent with the count (no silent half-pairs).
    valid = np.isfinite(obs_da) & np.isfinite(mod_da)
    fields = fields.where(valid, 0)
    return _sum_over_all_but_group(fields, group)


def _materialize_labels(group: Any) -> Any:
    """Return the group label array as an in-memory object.

    ``flox`` (used by ``xarray`` for chunked groupby) refuses to group by a
    chunked label array unless explicit ``labels`` are supplied. Region masks
    are integer labels — one byte per cell, orders of magnitude smaller than
    the float64 fields being reduced — so loading the label array costs almost
    nothing and keeps grouping valid for lazy inputs.
    """
    data = getattr(group, "data", None)
    if data is not None and hasattr(data, "compute") and hasattr(data, "chunks"):
        logger.debug("Loading group labels for grouped statistics.")
        return group.compute(scheduler="threads")
    return group


def _is_missing_label(value: Any) -> bool:
    """True for None/NaN labels (unassigned samples are dropped by groupby)."""
    if value is None:
        return True
    try:
        return bool(value != value)  # NaN, including numpy float NaN
    except Exception:
        return False


def _encode_group_codes(group: Any) -> tuple[xr.DataArray, list[str]]:
    """Replace object-dtype labels with integer codes (identity-preserving).

    Grouping thousands of chunks by object-dtype strings makes ``flox``/pandas
    hash every label element per reduction; a 2M-sample probe measured 3.1 s
    for the object path against 0.3 s for integer codes. Codes are assigned in
    sorted-label order, which is the order ``groupby`` produces anyway, and
    are decoded back to the original labels by :func:`_decode_group_code`. Per
    sample, missing labels stay NaN so unassigned points are still dropped.

    Returns ``(coded, labels)`` where ``labels[code]`` is the caller's label.
    Numeric labels (e.g. integer region masks) are already cheap and are
    returned unchanged with an empty label list.
    """
    values = np.asarray(group.values)
    if values.dtype.kind not in "OUS":
        return group, []
    flat = values.reshape(-1)
    missing = np.fromiter((_is_missing_label(item) for item in flat), dtype=bool, count=flat.size)
    codes = np.full(flat.size, np.nan, dtype="float64")
    present = flat[~missing]
    if present.size:
        uniques, inverse = np.unique(present, return_inverse=True)
        codes[~missing] = inverse.reshape(-1)
        labels = [str(item) for item in uniques]
    else:
        labels = []
    coded = xr.DataArray(codes.reshape(values.shape), dims=group.dims, name=group.name)
    return coded, labels


def _decode_group_code(code: Any, labels: list[str]) -> str:
    """Map an internal integer code back to its caller-visible label."""
    if not labels:
        return str(code)
    try:
        position = int(code)
    except (TypeError, ValueError):
        return str(code)
    if 0 <= position < len(labels):
        return labels[position]
    return str(code)


def _sum_over_all_but_group(fields: xr.Dataset, group: Any) -> xr.Dataset:
    """Reduce a grouped dataset to exactly one value per group.

    ``groupby(...).sum()`` reduces only the dimensions the group coordinate
    spans. When the label is a 1-D coordinate over sites/nodes, other
    dimensions (typically ``time``) survive and the "sum" becomes a per-time
    statistic — wrong for a regional score. Sums are additive, so collapsing
    the surviving dimensions afterwards yields the true total per group.
    """
    group = _materialize_labels(group)
    # Strip the label's own coordinates and name. On a gridded (y, x) mask,
    # xarray flattens the label with ``stack(..., create_index=True)``, which
    # fails whenever the dataset already carries more than one index along the
    # stacked dimensions (a regridded pairing keeps both ``latitude``/``longitude``
    # and ``y``/``x``). The label values are all that matter here.
    if isinstance(group, xr.DataArray):
        group = xr.DataArray(np.asarray(group.values), dims=group.dims)
    # Same hazard on the data side: auxiliary (non-dimension) coordinates that
    # span the grouped dimensions make the internal stack ambiguous. They carry
    # no information for a sum, so drop them before grouping.
    aux = [name for name in fields.coords if name not in fields.dims]
    if aux:
        fields = fields.drop_vars(aux)
    grouped = fields.groupby(group).sum()
    gname = group.name if group.name is not None else "group"
    leftovers = [dim for dim in grouped.dims if dim != gname]
    if leftovers:
        grouped = grouped.sum(dim=leftovers)
    return grouped


def _map_group_mean(obsbar: xr.DataArray, group: xr.DataArray) -> xr.DataArray:
    """Look up each sample's group mean, tolerating labels the mean lacks.

    ``groupby`` drops unassigned (NaN) samples, so the reduced mean carries only
    the groups that actually had data. A direct ``sel`` on the sample labels then
    fails with *not all values found in index* — which is exactly what happens
    for points outside every region mask. Missing labels become NaN here and are
    removed downstream by the finite-value mask.
    """
    labels = np.asarray(_materialize_labels(group).values)
    obsbar = _materialize_labels(obsbar)
    index = xr.DataArray(obsbar[obsbar.dims[0]].values).to_index()
    positions = index.get_indexer(xr.DataArray(labels.reshape(-1)).to_index())
    values = np.asarray(obsbar.values).reshape(-1)
    mapped = np.where(positions >= 0, values[np.clip(positions, 0, None)], np.nan)
    return xr.DataArray(mapped.reshape(labels.shape), dims=group.dims, coords=group.coords)


def _second_pass_terms(data: xr.Dataset, group: Any, obs: str, mod: str, weights: str | None, obsbar: xr.DataArray) -> xr.Dataset:
    """Second grouped pass for terms needing the group mean of observations.

    ``ioa_m`` and ``nse`` both average squared deviations from the observed
    group mean, which is only known after the first pass. Mapping the group
    mean back onto the grid and reducing once more yields those sums for every
    group in a single additional pass.
    """
    group = _materialize_labels(group)
    obs_da = data[obs]
    mod_da = data[mod]
    w = data[weights] if weights is not None else xr.ones_like(obs_da)
    # Broadcast the per-group observed mean back onto the data grid. The
    # grouped reduction dimension is named after the group coordinate, so a
    # pointwise select maps means onto the original (time, lat, lon) grid.
    mean_on_grid = _map_group_mean(obsbar, group)
    valid = np.isfinite(obs_da) & np.isfinite(mod_da)
    a = abs(mod_da - mean_on_grid)
    b = abs(obs_da - mean_on_grid)
    fields = xr.Dataset({"ioa_den": w * (a + b) ** 2, "nse_den": w * (obs_da - mean_on_grid) ** 2})
    fields = fields.where(valid, 0)
    return _sum_over_all_but_group(fields, group)


#: First-pass metrics derivable from the schema-v1 sufficient-stats sums.
#: Single source of truth for the formulas — the grouped backend AND segment
#: combiners both derive through this table, which is what makes combined
#: segments equal a continuous run by construction.
FIRST_PASS_METRICS = ("rmse", "mb", "mae", "r2", "corr", "n")


def derive_metrics_from_sums(sums: xr.Dataset) -> dict[str, xr.DataArray]:
    """Derive first-pass metrics from sufficient-statistics sums.

    Works elementwise on DataArray fields, so the same formulas serve grouped
    reductions (one value per group) and scalar merges of segment artifacts.
    Empty groups (zero weight/count) yield NaN metrics, never 0/0 crashes.
    """
    wsum = sums["w"]
    safe_w = wsum.where(wsum != 0)
    obs_mean = sums["wx"] / safe_w
    mod_mean = sums["wy"] / safe_w
    var_obs = sums["wxx"] / safe_w - obs_mean**2
    var_mod = sums["wyy"] / safe_w - mod_mean**2
    cov = sums["wxy"] / safe_w - obs_mean * mod_mean
    mse = (sums["wyy"] + sums["wxx"] - 2.0 * sums["wxy"]) / safe_w
    return {
        # numpy's stubs type np.sqrt(DataArray) as ndarray; at runtime the
        # __array_ufunc protocol returns a DataArray, so state that here.
        "rmse": cast(xr.DataArray, np.sqrt(mse)),
        "mb": mod_mean - obs_mean,
        "mae": sums["wad"] / safe_w,
        "r2": (cov**2) / (var_obs * var_mod),
        "corr": cov / np.sqrt(var_obs * var_mod),
        "n": sums["n"],
    }


def compute_grouped_metrics(
    data: xr.Dataset,
    group: Any,
    metrics: Iterable[str],
    obs: str,
    mod: str,
    weights: str | None = None,
) -> dict[str, dict[str, xr.DataArray]]:
    """Compute derivable metrics for every group in few passes.

    Parameters
    ----------
    data : xarray.Dataset
        Paired data containing ``obs`` and ``mod`` (and optionally a weights
        variable), plus the ``group`` coordinate (e.g. an AR6 region label).
    group : xarray.DataArray
        1-D coordinate (or 2-D label field) defining the groups.
    metrics : iterable of str
        Requested metric names. Unsupported names are omitted from the result
        (use :func:`supported_metrics` to check first).
    obs, mod : str
        Variable names of the observation and model fields.
    weights : str, optional
        Variable name of area weights. Defaults to equal weighting.

    Returns
    -------
    dict
        ``{metric: {group_label: value}}`` with ``DataArray`` values.

    Notes
    -----
    ``mae`` uses Σw|mod-obs| captured in the first pass. ``ioa_m`` and ``nse``
    require one extra grouped pass for the observed-mean deviation terms.
    """
    wanted, unsupported = supported_metrics(metrics)
    if unsupported:
        logger.debug("Grouped backend skips non-derivable metric(s): %s", unsupported)
    if not wanted:
        return {}

    # T013: group by integer codes, not object-dtype label strings. Outputs are
    # decoded back to the caller's labels below, so public behavior is
    # unchanged (build_composite_label/split_composite_label untouched).
    group, group_labels = _encode_group_codes(_materialize_labels(group))

    sums = _grouped_sums(data, group, obs, mod, weights)
    safe_w = sums["w"].where(sums["w"] != 0)
    obs_mean = (sums["wx"] / safe_w).rename("obs_mean")

    derived = derive_metrics_from_sums(sums)
    out: dict[str, xr.DataArray] = {}
    for metric in wanted:
        key = _ALIASES.get(metric.lower(), metric.lower())
        if key in derived:
            out[metric] = derived[key]
        # ioa_m / nse are filled after the second pass below.

    needs_second = {m for m in wanted if _ALIASES.get(m.lower(), m.lower()) in {"ioa_m", "nse"}}
    if needs_second:
        extra = _second_pass_terms(data, group, obs, mod, weights, obs_mean)
        sse = sums["wyy"] + sums["wxx"] - 2.0 * sums["wxy"]
        for metric in needs_second:
            key = _ALIASES.get(metric.lower(), metric.lower())
            if key == "ioa_m":
                # Willmott's index of agreement (modified form).
                den = extra["ioa_den"].where(extra["ioa_den"] != 0)
                out[metric] = 1.0 - sse / den
            elif key == "nse":
                den = extra["nse_den"].where(extra["nse_den"] != 0)
                out[metric] = 1.0 - sse / den

    # Reshape to {metric: {group_label: DataArray}}.
    result: dict[str, dict[str, xr.DataArray]] = {}
    for metric, values in out.items():
        per_group: dict[str, xr.DataArray] = {}
        dim = values.dims[0] if values.dims else None
        if dim is not None:
            for label in np.atleast_1d(values[dim].values):
                per_group[_decode_group_code(label, group_labels)] = values.sel({dim: label})
        else:
            per_group["all"] = values
        result[metric] = per_group
    return result


def grouped_metrics_dataset(
    data: xr.Dataset,
    group: Any,
    metrics: Iterable[str],
    obs: str,
    mod: str,
    weights: str | None = None,
) -> xr.Dataset:
    """Grouped metrics as ONE labeled Dataset.

    Same single flox pass as :func:`compute_grouped_metrics`, but the
    result stays xarray: one variable per metric over the group
    dimension, with the group labels as its coordinate. Callers that
    need per-key tiers (level/cycle/lead_day) split the composite
    coordinate into real dimensions via :func:`split_group_dataset`
    instead of round-tripping through nested dicts and string keys.
    """
    grouped = compute_grouped_metrics(data, group, metrics, obs, mod, weights=weights)
    if not grouped:
        return xr.Dataset()
    variables = {}
    coords: dict[str, Any] = {}
    for metric, per_group in grouped.items():
        labels = list(per_group)
        values = xr.DataArray([per_group[label] for label in labels], dims=("group",))
        # Per-group selections over a lazy groupby stay lazy; materialize the
        # tiny per-group result here (threads scheduler) so downstream
        # .values access never submits a nested distributed graph from
        # inside a worker (scheduler wedge, MDT job 224511361).
        if getattr(values.data, "chunks", None) is not None:
            values = values.compute(scheduler="threads")
        variables[metric] = values
        coords["group"] = ("group", np.asarray(labels, dtype=object))
    return xr.Dataset(variables, coords=coords)


def split_group_dataset(
    grouped: xr.Dataset,
    keys: list[str],
    *,
    lead_day_key: str = "lead_day",
) -> xr.Dataset:
    """Split a composite ``group`` coordinate into one dimension per key.

    ``grouped`` comes from :func:`grouped_metrics_dataset` over a
    composite label built by :func:`build_composite_label`. Each metric
    variable gains one dimension per key (named after the key), with
    the split values as coordinates; ``lead_day`` values are rendered
    in canonical ``D00`` form. The result is a plain labeled Dataset
    that ``to_dataframe``/scorecard builders consume directly — no
    string-key parsing anywhere downstream.
    """
    if "group" not in grouped.coords:
        return grouped
    labels = [str(v) for v in grouped["group"].values]
    parts = [split_composite_label(label) for label in labels]
    if any(len(row) != len(keys) for row in parts):
        raise ValueError(f"Composite group labels {labels[:3]} do not split into {len(keys)} parts.")
    columns: dict[str, list[str]] = {key: [] for key in keys}
    for row in parts:
        for key, part in zip(keys, row, strict=True):
            columns[key].append(format_lead_day_label(part) if key == lead_day_key else part)
    variables = {}
    coords: dict[str, Any] = {}
    uniques: dict[str, list[str]] = {}
    for key in keys:
        uniques[key] = list(dict.fromkeys(columns[key]))
        coords[key] = (key, np.asarray(uniques[key], dtype=object))
    for name, var in grouped.data_vars.items():
        # Reindex the flat group axis onto the Cartesian product of tiers.
        # The grouped result may still be lazy (per-group selections over a
        # dask groupby); materialize with the threads scheduler so .values
        # never submits a nested distributed graph from inside a worker
        # (scheduler wedge, MDT job 224511361).
        flat = var.compute(scheduler="threads").values if getattr(var.data, "chunks", None) is not None else var.values
        grids = np.full([len(uniques[key]) for key in keys], np.nan, dtype=float)
        for pos, row in enumerate(parts):
            cell = tuple(
                uniques[key].index(format_lead_day_label(part) if key == lead_day_key else part)
                for key, part in zip(keys, row, strict=True)
            )
            grids[cell] = flat[pos]
        variables[name] = (tuple(keys), grids)
    return xr.Dataset(variables, coords=coords)


# ---------------------------------------------------------------------------
# Composite group labels (multi-key grouping in one reduction)
# ---------------------------------------------------------------------------

#: Separator between the parts of a composite label. The ASCII unit separator
#: cannot appear in a region acronym or a day label, so splitting is unambiguous
#: where a printable separator (``|``, ``_``) could collide.
COMPOSITE_SEPARATOR = "\x1f"


def format_lead_day_label(value: Any) -> str:
    """Return the canonical forecast-day label, e.g. ``0`` -> ``"D00"``.

    Zero padding is deliberate: the scorecard's header ordering preserves
    first-appearance order, so ``D00``…``D10`` must sort lexically the same as
    numerically (research R3). Negative values (a forecast initialized after the
    valid time, which should not happen) keep their sign.
    """
    day = int(np.rint(float(value)))
    return f"D{day:02d}" if day >= 0 else f"D-{abs(day):02d}"


def build_composite_label(*parts: Any) -> xr.DataArray:
    """Combine several label arrays into one group label per sample.

    Multi-key grouping must stay a SINGLE grouped reduction so cost tracks data
    size rather than group count. Flox reduces one label array,
    so the keys are joined here and split again by :func:`split_composite_label`.

    Parameters
    ----------
    *parts
        Label arrays (or scalars) to join, in outer-to-inner order. Arrays are
        broadcast together and stringified so mixed dtypes (region names, day
        numbers) combine without a common dtype requirement.

    Returns
    -------
    xarray.DataArray
        Object-dtype label array named ``"group"``.
    """
    if not parts:
        raise ValueError("build_composite_label requires at least one label array.")
    arrays = [xr.DataArray(part) if not isinstance(part, xr.DataArray) else part for part in parts]
    # Labels are tiny; materialize lazy parts with the threads scheduler so
    # .values never submits a nested distributed graph from inside a worker
    # (scheduler wedge, MDT job 224507389).
    arrays = [
        arr.compute(scheduler="threads")
        if getattr(arr.data, "chunks", None) is not None
        else arr
        for arr in arrays
    ]
    broadcast = xr.broadcast(*arrays)
    joined = np.char.add(np.asarray(broadcast[0].values).astype(str), "")
    for extra in broadcast[1:]:
        joined = np.char.add(joined, COMPOSITE_SEPARATOR)
        joined = np.char.add(joined, np.asarray(extra.values).astype(str))
    first = broadcast[0]
    return xr.DataArray(joined.astype(object), dims=first.dims, coords=first.coords, name="group")


def split_composite_label(label: Any) -> list[str]:
    """Split a composite group label back into its parts.

    Parameters
    ----------
    label
        A value produced by :func:`build_composite_label`.

    Returns
    -------
    list of str
        One entry per original key, outer-to-inner.
    """
    return str(label).split(COMPOSITE_SEPARATOR)
