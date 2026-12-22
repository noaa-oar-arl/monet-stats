"""Grouped sufficient-statistics reductions backed by monet_stats._core."""

from __future__ import annotations

import logging
from math import prod
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import xarray as xr

from ._engine import execute_plan, has_rust_core
from ._grouped_legacy import (
    COMPOSITE_SEPARATOR,
    build_composite_label,
    derive_metrics_from_sums,
    format_lead_day_label,
    split_composite_label,
)
from ._verification_legacy import _CATEGORICAL, _build_scorecard

logger = logging.getLogger(__name__)

FIRST_PASS_METRICS = (
    "rmse",
    "mb",
    "mae",
    "r2",
    "corr",
    "n",
    "nse",
    "msess",
    "crmse",
    "kge",
    "ccc",
    "nmse",
    "nmb",
    "nme",
    "mnb",
    "mne",
    "fac2",
    "mg",
    "vg",
)
_CATEGORICAL_GROUP_METRICS = frozenset({"pod", "far", "csi", "ets", "hss", "tss", "fbi", "bss_binary", "eds"})
DERIVABLE_METRICS = frozenset({*FIRST_PASS_METRICS, "bias", "mbiass", "r", "ioa_m", *_CATEGORICAL_GROUP_METRICS})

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


def _materialize_labels(group: Any) -> xr.DataArray:
    if not isinstance(group, xr.DataArray):
        group = xr.DataArray(group)
    data = getattr(group, "data", None)
    if data is not None and hasattr(data, "compute") and hasattr(data, "chunks"):
        raise ValueError("Compute group labels before calling grouped_metrics_dataset.")
    return group


def _is_missing_label(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(value != value)
    except Exception:
        return False


def _factorize_labels(group: xr.DataArray) -> tuple[xr.DataArray, list[Any]]:
    group = _materialize_labels(group)
    raw = np.asarray(group.values)
    flat = raw.reshape(-1)
    if raw.dtype.kind in "OUS":
        missing = np.fromiter((_is_missing_label(v) for v in flat), dtype=bool, count=flat.size)
    elif np.issubdtype(raw.dtype, np.floating):
        missing = np.isnan(flat)
    else:
        missing = np.zeros(flat.size, dtype=bool)

    codes = np.full(flat.size, -1, dtype=np.int32)
    present = flat[~missing]
    if present.size == 0:
        return xr.DataArray(codes.reshape(raw.shape), dims=group.dims, coords=group.coords), []

    if raw.dtype.kind in "OUS":
        present_str = np.asarray([str(v) for v in present])
        uniques, inv = np.unique(present_str, return_inverse=True)
        labels: list[Any] = [str(u) for u in uniques]
    else:
        uniques, inv = np.unique(present, return_inverse=True)
        labels = uniques.tolist()

    codes[~missing] = inv.astype(np.int32)
    return xr.DataArray(codes.reshape(raw.shape), dims=group.dims, coords=group.coords), labels


def _factorize_multi_keys(keys_map: Mapping[str, Any]) -> tuple[xr.DataArray, dict[str, list[Any]]]:
    per_key_codes: list[xr.DataArray] = []
    coord_labels: dict[str, list[Any]] = {}
    radices: list[int] = []
    for kname, arr in keys_map.items():
        coded, labels = _factorize_labels(_materialize_labels(arr))
        per_key_codes.append(coded)
        coord_labels[kname] = labels
        radices.append(len(labels))

    if any(r == 0 for r in radices):
        first = per_key_codes[0]
        return xr.DataArray(
            np.full(first.shape, -1, dtype=np.int32), dims=first.dims, coords=first.coords
        ), coord_labels

    if prod(radices) > np.iinfo(np.int32).max:
        raise ValueError("The group key product exceeds the supported group code range.")
    bcast = xr.broadcast(*xr.align(*per_key_codes, join="exact", copy=False))
    acc = np.zeros(bcast[0].shape, dtype=np.int32)
    valid = np.ones(bcast[0].shape, dtype=bool)
    for coded, radix in zip(bcast, radices, strict=True):
        vals = coded.values
        valid &= vals >= 0
        acc = acc * np.int32(radix) + np.where(vals >= 0, vals, 0).astype(np.int32)
    acc = np.where(valid, acc, np.int32(-1))
    return xr.DataArray(acc, dims=bcast[0].dims, coords=bcast[0].coords), coord_labels


def _reference_grouped_plan(
    obs,
    mod,
    *,
    metrics,
    dim,
    weights,
    thresholds,
    group_codes,
    n_groups,
    region_bitmask,
    n_regions,
    weight_contingency,
    weight_ioa,
):
    """Compute labeled groups lazily with existing Python metrics."""
    from . import efficiency_metrics

    aliases = {"nop": "paired_count", "corr": "R", "bss_binary": "BSS_binary"}
    names = {key: aliases.get(key, key.upper()) for key in metrics}
    special = {"ioa_m", "msess"}
    buckets = []
    for group_id in range(n_groups):
        for region in range(n_regions):
            mask = group_codes == group_id
            if region_bitmask is not None:
                mask = mask & ((region_bitmask & np.uint64(1 << region)) != 0)
            o, m = obs.where(mask), mod.where(mask)
            scores, _, _, _ = _build_scorecard(
                o,
                m,
                axis=dim,
                weights=weights,
                join="inner",
                threshold=None,
                metrics=[names[k] for k in metrics if k not in _CATEGORICAL_GROUP_METRICS and k not in special],
                defaults=(),
            )
            if "ioa_m" in metrics:
                valid = np.isfinite(o) & np.isfinite(m)
                w = weights.where(valid, 0).fillna(0) if weights is not None and weight_ioa else valid
                total_weight = w.sum(dim)
                center = (o * w).sum(dim) / total_weight.where(total_weight > 0)
                denominator = ((abs(m - center) + abs(o - center)) ** 2 * w).sum(dim)
                scores["IOA_M"] = 1 - (((m - o) ** 2 * w).sum(dim) / denominator.where(denominator > 0))
            if "msess" in metrics:
                scores["MSESS"] = efficiency_metrics.NSE(o, m, axis=dim, weights=weights)
            if any(k in _CATEGORICAL_GROUP_METRICS for k in metrics):
                w = 1 if weights is None or not weight_contingency else weights.fillna(0)
                valid = np.isfinite(o) & np.isfinite(m)
                counts = []
                for threshold in thresholds:
                    oe, me = o >= threshold, m >= threshold
                    values = [
                        (w * (valid & case)).sum(dim)
                        for case in (
                            oe & me,
                            oe & ~me,
                            ~oe & me,
                            ~oe & ~me,
                        )
                    ]
                    a, b, c, d = values
                    row = {name: fn(o, *values) for name, fn in _CATEGORICAL.items()}
                    total = a + b + c + d
                    row["EDS"] = xr.where(a > 0, np.log(a / total) / np.log((a + b) * (a + c) / total**2), np.nan)
                    counts.append(xr.Dataset(row))
                combined = xr.concat(counts, dim=xr.IndexVariable("threshold", thresholds))
                scores.update(combined.data_vars)
            buckets.append(xr.Dataset({key: scores[names[key]] for key in metrics}))
    merged = xr.concat(buckets, dim="_bucket")
    return dict(merged.data_vars)


def grouped_metrics_dataset(
    data: xr.Dataset,
    group: Any,
    metrics: Iterable[str],
    obs: str,
    mod: str,
    weights: str | None = None,
    *,
    thresholds: Sequence[float] = (),
    region_bitmask: xr.DataArray | None = None,
    region_names: Sequence[str] | None = None,
) -> xr.Dataset:
    """Compute grouped metrics in a single lazy Rust pass, returning a labeled xr.Dataset."""
    run_plan = execute_plan if has_rust_core() else _reference_grouped_plan

    wanted, unsupported = supported_metrics(metrics)
    if unsupported:
        logger.debug("Grouped backend skips non-derivable metric(s): %s", unsupported)
    if not wanted:
        return xr.Dataset()

    if any(m.lower() in _CATEGORICAL_GROUP_METRICS for m in wanted) and not len(thresholds):
        raise ValueError("Grouped categorical scores require at least one threshold.")
    if region_names is not None and not 1 <= len(region_names) <= 64:
        raise ValueError("Provide between 1 and 64 region names.")
    if region_bitmask is not None and region_bitmask.dtype != np.uint64:
        raise TypeError("region_bitmask must contain unsigned 64-bit integers.")

    plan_names = [_ALIASES.get(m.lower(), m.lower()) for m in wanted]
    # Map 'n' in grouped context to paired_count ('nop') matching _grouped_sums valid pair count
    engine_names = ["nop" if p == "n" else p for p in plan_names]
    w_da = data[weights] if weights is not None else None
    n_regions = len(region_names) if region_names is not None else 1

    if isinstance(group, Mapping):
        codes_da, coord_map = _factorize_multi_keys(group)
        shape = [len(v) for v in coord_map.values()]
        n_groups = prod(shape) if shape else 0
        if n_groups == 0:
            return xr.Dataset()
        # A Cartesian result can be much larger than the set of observed
        # combinations. Keep only observed groups in each reduction partial.
        observed = None
        if n_groups > codes_da.size:
            keys = np.unique(codes_da.values)
            keys = keys[keys >= 0]
            if keys.size:
                observed = keys
                codes_da = codes_da.copy(
                    data=np.where(codes_da.values >= 0, np.searchsorted(keys, codes_da.values), -1).astype(np.int32)
                )
        raw = run_plan(
            data[obs],
            data[mod],
            metrics=engine_names,
            dim=list(data[obs].dims),
            weights=w_da,
            thresholds=list(thresholds),
            weight_contingency=True,
            weight_ioa=True,
            group_codes=codes_da,
            n_groups=n_groups if observed is None else len(observed),
            region_bitmask=region_bitmask,
            n_regions=n_regions,
        )
        coords = {
            k: (k, np.asarray(v, dtype=object if any(isinstance(x, str) for x in v) else None))
            for k, v in coord_map.items()
        }
        target_dims = [*coord_map.keys(), *(["region"] if region_names is not None else [])]
        target_shape = [*shape, *([n_regions] if region_names is not None else [])]
        if region_names is not None:
            coords["region"] = ("region", np.asarray(list(region_names), dtype=object))

        ds_vars = {}
        for orig_m, eng_m in zip(wanted, engine_names, strict=True):
            var = raw[eng_m]
            if observed is not None:
                positions = (observed.astype(np.intp)[:, None] * n_regions + np.arange(n_regions)).ravel()
                var = var.assign_coords(_bucket=positions).reindex(
                    _bucket=np.arange(n_groups * n_regions),
                    fill_value=0 if eng_m == "nop" else np.nan,
                )
            extra_dims = [d for d in var.dims if d != "_bucket"]
            extra_shape = [var.sizes[d] for d in extra_dims]
            ds_vars[orig_m] = xr.DataArray(
                var.data.reshape(*target_shape, *extra_shape),
                dims=[*target_dims, *extra_dims],
                coords={**coords, **{d: var.coords[d] for d in extra_dims if d in var.coords}},
            )
        return xr.Dataset(ds_vars, coords=coords)

    codes_da, labels = _factorize_labels(_materialize_labels(group))
    if not labels:
        return xr.Dataset()
    raw = run_plan(
        data[obs],
        data[mod],
        metrics=engine_names,
        dim=list(data[obs].dims),
        weights=w_da,
        thresholds=list(thresholds),
        weight_contingency=True,
        weight_ioa=True,
        group_codes=codes_da,
        n_groups=len(labels),
        region_bitmask=region_bitmask,
        n_regions=n_regions,
    )
    g_coord = np.asarray(labels, dtype=object if isinstance(labels[0], str) else None)
    if region_names is None:
        return xr.Dataset(
            {
                orig_m: raw[eng_m].rename(_bucket="group").assign_coords(group=g_coord)
                for orig_m, eng_m in zip(wanted, engine_names, strict=True)
            }
        )

    coords = {
        "group": ("group", g_coord),
        "region": ("region", np.asarray(list(region_names), dtype=object)),
    }
    ds_vars = {}
    for orig_m, eng_m in zip(wanted, engine_names, strict=True):
        var = raw[eng_m]
        extra_dims = [d for d in var.dims if d != "_bucket"]
        extra_shape = [var.sizes[d] for d in extra_dims]
        ds_vars[orig_m] = xr.DataArray(
            var.data.reshape(len(labels), n_regions, *extra_shape),
            dims=["group", "region", *extra_dims],
            coords={**coords, **{d: var.coords[d] for d in extra_dims if d in var.coords}},
        )
    return xr.Dataset(ds_vars, coords=coords)


def compute_grouped_metrics(
    data: xr.Dataset,
    group: Any,
    metrics: Iterable[str],
    obs: str,
    mod: str,
    weights: str | None = None,
) -> dict[str, dict[str, xr.DataArray]]:
    """Compute derivable metrics for every group and return `{metric: {group_label: DataArray}}`."""
    ds = grouped_metrics_dataset(data, group, metrics, obs, mod, weights=weights)
    if not ds.data_vars:
        return {}
    labels = [str(v) for v in ds["group"].values]
    return {m: {lbl: ds[m].isel(group=i, drop=True) for i, lbl in enumerate(labels)} for m in ds.data_vars}


def split_group_dataset(
    grouped: xr.Dataset,
    keys: list[str],
    *,
    lead_day_key: str = "lead_day",
) -> xr.Dataset:
    """Lazily split a composite `group` coordinate onto N-D key dimensions (zero hidden `.compute()`)."""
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

    uniques: dict[str, list[str]] = {}
    index_maps: dict[str, dict[str, int]] = {}
    coords: dict[str, Any] = {}
    for key in keys:
        u = list(dict.fromkeys(columns[key]))
        uniques[key] = u
        index_maps[key] = {val: idx for idx, val in enumerate(u)}
        coords[key] = (key, np.asarray(u, dtype=object))

    grid_shape = [len(uniques[k]) for k in keys]
    gather_idx = np.zeros(grid_shape, dtype=np.intp)
    present_mask = np.zeros(grid_shape, dtype=bool)
    for pos, row in enumerate(parts):
        cell = tuple(
            index_maps[key][format_lead_day_label(part) if key == lead_day_key else part]
            for key, part in zip(keys, row, strict=True)
        )
        gather_idx[cell] = pos
        present_mask[cell] = True

    idx_da = xr.DataArray(gather_idx, dims=tuple(keys), coords=coords)
    mask_da = xr.DataArray(present_mask, dims=tuple(keys), coords=coords)

    return xr.Dataset(
        {name: var.isel(group=idx_da).where(mask_da) for name, var in grouped.data_vars.items()},
        coords=coords,
    )


__all__ = [
    "COMPOSITE_SEPARATOR",
    "DERIVABLE_METRICS",
    "FIRST_PASS_METRICS",
    "build_composite_label",
    "compute_grouped_metrics",
    "derive_metrics_from_sums",
    "format_lead_day_label",
    "grouped_metrics_dataset",
    "split_composite_label",
    "split_group_dataset",
    "supported_metrics",
]
