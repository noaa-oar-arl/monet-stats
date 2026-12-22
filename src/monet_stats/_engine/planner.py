"""Declarative MetricPlan routing Xarray/Dask & eager reductions through `monet_stats._core`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import xarray as xr

from ..utils_stats import _align_mixed_pair, _is_dask_backed, _prepare_weights, _resolve_axis_to_dim
from .runtime import allow_rayon_in_task, has_rust_core, rust_core

# Bitflags matching `crates/monet-stats-core/src/slots.rs`
FLAG_BASE = 1 << 0
FLAG_EXTREMA = 1 << 1
FLAG_REL_RATIO = 1 << 2
FLAG_GEOMETRIC = 1 << 3
FLAG_VOL_TOL = 1 << 4
FLAG_CIRCULAR = 1 << 5
FLAG_THRESHOLDS = 1 << 6
FLAG_RANGE_THRESH = 1 << 7
FLAG_LOG_ERROR = 1 << 8
FLAG_RMSLE = 1 << 9
FLAG_NSELOG = 1 << 10
FLAG_BIAS_RATIOS = 1 << 11
FLAG_ERROR_SUM = 1 << 12
FLAG_SQUARED_SUM = 1 << 13
FLAG_ABSOLUTE_SUM = 1 << 14
FLAG_COUNTS_ONLY = 1 << 15
STANDALONE_ERRORS = {
    "MB": FLAG_ERROR_SUM,
    "MAE": FLAG_ABSOLUTE_SUM,
    "MSE": FLAG_SQUARED_SUM,
    "RMSE": FLAG_SQUARED_SUM,
}
LOG_FLAGS = FLAG_GEOMETRIC | FLAG_LOG_ERROR | FLAG_RMSLE | FLAG_NSELOG

P2_IOA_SQ = 1 << 0
P2_IOA_ABS = 1 << 1
P2_OBS_ABS = 1 << 2
P2_RNSE = 1 << 3
P2_CIRC_IOA = 1 << 4
P2_WDAC_SIN = 1 << 5

BASE_LEN = 18
EXT_LEN = 8
REL_LEN = 11
LOG_LEN = 10
VOL_LEN = 5
CIRC_LEN = 6

CATEGORICAL_NAMES = frozenset({"POD", "FAR", "HSS", "CSI", "TSS", "ETS", "FBI", "BSS_BINARY", "EDS", "SCORES"})

SINGLE_PASS_SUPPORTED = frozenset(
    {
        "N",
        "NO",
        "NP",
        "NOP",
        "OBSERVATION_COUNT",
        "PAIRED_COUNT",
        "VALID_WEIGHT",
        "OBS",
        "MOD",
        "MP",
        "MB",
        "MO",
        "BIAS",
        "MAE",
        "ME",
        "MSE",
        "RMSE",
        "RM",
        "CRMSE",
        "STDO",
        "STDP",
        "R",
        "PEARSONR",
        "CORR",
        "AC",
        "CORR_INDEX",
        "R2",
        "CCC",
        "KGE",
        "TAYLOR_SKILL",
        "RMSES",
        "RMSEU",
        "NSE",
        "NSC",
        "NSEM",
        "MSESS",
        "NSE_ALPHA",
        "NSE_BETA",
        "NMSE",
        "BIAS_FRACTION",
        "NMB",
        "NMB_ABS",
        "VOLUMETRIC_ERROR",
        "NME",
        "NME_M",
        "NME_M_ABS",
        "MNB",
        "MNE",
        "MAPE",
        "MAPEM",
        "MAPE_MOD",
        "RMSPE",
        "SMAPE",
        "SMAPEM",
        "FB",
        "FE",
        "MG",
        "VG",
        "LOG_ERROR",
        "RMSLE",
        "NSELOG",
        "VETS",
        "FAC2",
        "PC",
        "NRMSE",
        "RMSE_NORM",
        "MAE_NORM",
        "USUTPB",
        "USUTPE",
        "PHASE_ERROR",
        "WDMB",
        "WDMB_M",
        "WDME",
        "WDME_M",
        "WDRMSE",
        "WDRMSE_M",
        "WDNMB_M",
        *CATEGORICAL_NAMES,
    }
)

PASS2_SUPPORTED = frozenset(
    {
        "IOA",
        "IOA_M",
        "IOA_PRIME",
        "D1",
        "E1",
        "E1_PRIME",
        "MNSE",
        "RNSE",
        "WDIOA",
        "WDIOA_M",
        "WDAC",
    }
)

ALL_RUST_PLAN_METRICS = SINGLE_PASS_SUPPORTED | PASS2_SUPPORTED


@dataclass(frozen=True)
class CompiledLayout:
    """Compiled offsets and flags for a metric reduction plan."""

    flags: int
    p2_flags: int
    ext_off: int
    rel_off: int
    log_off: int
    vol_off: int
    circ_off: int
    thr_off: int
    n_thresholds: int
    total_slots: int
    p2_offsets: dict[int, int]
    p2_total_slots: int


def compile_layout(
    metrics: Iterable[str],
    n_thresholds: int = 0,
    has_range_thresholds: bool = False,
    standalone_error: str | None = None,
) -> CompiledLayout:
    """Compile requested metric names into compact Pass-1 and Pass-2 bitmasks and slot offsets."""
    up = {m.upper() for m in metrics}
    flags = FLAG_BASE | STANDALONE_ERRORS.get(standalone_error, 0)
    p2 = 0

    if up & {"NRMSE", "RMSE_NORM", "MAE_NORM", "USUTPB", "USUTPE", "PHASE_ERROR"}:
        flags |= FLAG_EXTREMA
    if up & {"MAPE", "MAPEM", "MAPE_MOD", "RMSPE", "SMAPE", "SMAPEM", "FB", "FE"}:
        flags |= FLAG_REL_RATIO
    elif up & {"MNB", "MNE"}:
        flags |= FLAG_BIAS_RATIOS
    if up & {"MG", "VG"}:
        flags |= FLAG_GEOMETRIC
    if "LOG_ERROR" in up:
        flags |= FLAG_LOG_ERROR
    if "RMSLE" in up:
        flags |= FLAG_RMSLE
    if "NSELOG" in up:
        flags |= FLAG_NSELOG
    if up & {"VETS", "NME", "NME_M", "NME_M_ABS", "FAC2", "PC"}:
        flags |= FLAG_VOL_TOL
    if up & {"WDMB", "WDMB_M", "WDME", "WDME_M", "WDRMSE", "WDRMSE_M", "WDNMB_M", "WDAC"}:
        flags |= FLAG_CIRCULAR
    if n_thresholds > 0 and (up & CATEGORICAL_NAMES):
        flags |= FLAG_RANGE_THRESH if has_range_thresholds else FLAG_THRESHOLDS

    if up & {"IOA", "IOA_M", "IOA_PRIME"}:
        p2 |= P2_IOA_SQ
    if "D1" in up:
        p2 |= P2_IOA_ABS
    if up & {"E1", "E1_PRIME", "MNSE"}:
        p2 |= P2_OBS_ABS
    if "RNSE" in up:
        p2 |= P2_RNSE
    if up & {"WDIOA", "WDIOA_M"}:
        p2 |= P2_CIRC_IOA
    if "WDAC" in up:
        p2 |= P2_WDAC_SIN

    cur = 2 if standalone_error else BASE_LEN

    def _next(bit: int, length: int) -> int:
        nonlocal cur
        off = cur
        if flags & bit:
            cur += length
        return off

    ext_off = _next(FLAG_EXTREMA, EXT_LEN)
    rel_off = _next(FLAG_REL_RATIO | FLAG_BIAS_RATIOS, REL_LEN)
    log_off = _next(LOG_FLAGS, LOG_LEN)
    vol_off = _next(FLAG_VOL_TOL, VOL_LEN)
    circ_off = _next(FLAG_CIRCULAR, CIRC_LEN)
    has_thr = bool(flags & (FLAG_THRESHOLDS | FLAG_RANGE_THRESH)) and n_thresholds > 0
    thr_off = cur
    if has_thr:
        cur += 3 * n_thresholds

    p2_cur = 0
    p2_offsets: dict[int, int] = {}
    for bit, width in (
        (P2_IOA_SQ, 1),
        (P2_IOA_ABS, 1),
        (P2_OBS_ABS, 1),
        (P2_RNSE, 2),
        (P2_CIRC_IOA, 2),
        (P2_WDAC_SIN, 3),
    ):
        p2_offsets[bit] = p2_cur
        if p2 & bit:
            p2_cur += width

    return CompiledLayout(
        flags=flags,
        p2_flags=p2,
        ext_off=ext_off,
        rel_off=rel_off,
        log_off=log_off,
        vol_off=vol_off,
        circ_off=circ_off,
        thr_off=thr_off,
        n_thresholds=n_thresholds if has_thr else 0,
        total_slots=cur,
        p2_offsets=p2_offsets,
        p2_total_slots=p2_cur,
    )


def align_weight_lazy(weights: Any, template: xr.DataArray, join: str = "inner") -> xr.DataArray | None:
    """Align weights lazily without inserting an eager validation `apply_ufunc` layer."""
    if weights is None:
        return None
    if not isinstance(weights, xr.DataArray):
        return _prepare_weights(weights, template, join=join)
    if not set(weights.dims).issubset(template.dims):
        raise ValueError("Weight dimensions must be a subset of the paired input dimensions.")
    if join == "inner":
        shared = weights.indexes.keys() & template.indexes.keys() & set(weights.dims)
        try:
            weights = weights.sel({name: template.indexes[name] for name in shared})
        except KeyError as exc:
            raise ValueError("Labeled weights must cover all aligned sample coordinates.") from exc
    weights, _ = xr.align(weights, template, join="exact", copy=False)
    return weights


def _broadcast_labels(labels, template, order, fill_value):
    """Match indexed labels to the paired data before any positional broadcast."""
    shared = labels.indexes.keys() & template.indexes.keys() & set(labels.dims)
    labels = labels.reindex({dim: template.indexes[dim] for dim in shared}, fill_value=fill_value)
    return labels.broadcast_like(template).transpose(*order)


def _unique_names(occupied, candidates):
    names = []
    for name in candidates:
        while name in occupied:
            name = "_" + name
        names.append(name)
        occupied.add(name)
    return names


def execute_plan(
    obs: xr.DataArray,
    mod: xr.DataArray,
    *,
    metrics: Sequence[str],
    dim: Any = None,
    weights: Any = None,
    join: str = "inner",
    thresholds: Sequence[float] = (),
    maxvals: Sequence[float] = (),
    minval: float | None = None,
    maxval: float | None = None,
    pc_tol: float = 0.1,
    weight_contingency: bool = False,
    weight_ioa: bool = False,
    group_codes: xr.DataArray | None = None,
    n_groups: int = 1,
    region_bitmask: xr.DataArray | None = None,
    n_regions: int = 1,
    split_every: int = 8,
    finalize_scorecard: bool = False,
    standalone_error: str | None = None,
) -> dict[str, xr.DataArray]:
    """
    Execute Pass 1 (and optional Pass 2) over Dask-backed or eager Xarray DataArrays.

    Returns a dictionary mapping each requested metric name to its lazy or eager DataArray.
    """
    if not has_rust_core():
        raise RuntimeError("The selected execution plan requires the optional MONET-Stats Rust companion.")

    obs_a, mod_a = xr.align(obs, mod, join=join, copy=False)
    obs_b, mod_b = xr.broadcast(obs_a, mod_a)
    resolved_dim = _resolve_axis_to_dim(obs_b, dim)
    dims_list = (
        list(obs_b.dims)
        if resolved_dim is None
        else ([resolved_dim] if isinstance(resolved_dim, str) else list(resolved_dim))
    )
    w_aligned = align_weight_lazy(weights, obs_b, join=join)

    raw_thr = np.asarray(thresholds, dtype=np.float64).reshape(-1)
    raw_max = np.asarray(maxvals, dtype=np.float64).reshape(-1)
    has_range = raw_max.size > 0
    if raw_thr.size > 0 and not has_range:
        sort_order = np.argsort(raw_thr)
        inv_order = np.argsort(sort_order)
        thr_sorted = np.ascontiguousarray(raw_thr[sort_order], dtype=np.float64)
        max_sorted = np.empty(0, dtype=np.float64)
    else:
        inv_order = None
        thr_sorted = np.ascontiguousarray(raw_thr, dtype=np.float64)

        max_sorted = np.ascontiguousarray(raw_max, dtype=np.float64)

    layout = compile_layout(
        metrics, n_thresholds=thr_sorted.size, has_range_thresholds=has_range, standalone_error=standalone_error
    )
    n_buckets = n_groups * n_regions

    noncore = [d for d in obs_b.dims if d not in dims_list]
    order = [*noncore, *dims_list]
    o_t = obs_b.transpose(*order)
    m_t = mod_b.transpose(*order)
    n_non, n_core = len(noncore), len(dims_list)
    coords = {
        name: coord for name, coord in o_t.coords.merge(m_t.coords).coords.items() if set(coord.dims).issubset(noncore)
    }
    bucket_dim, slot_dim, p2_dim, component_dim = _unique_names(
        set(coords) | set(noncore), ("_bucket", "slot", "p2_slot", "_mcomp")
    )

    has_w = w_aligned is not None
    w_core_only = has_w and set(w_aligned.dims).issubset(dims_list)
    r_core_only = region_bitmask is not None and set(region_bitmask.dims).issubset(dims_list)
    if w_core_only or r_core_only:
        # Construct an indexed template without selecting from possibly empty retained dimensions.
        core_template = xr.DataArray(
            np.broadcast_to(0, tuple(o_t.sizes[d] for d in dims_list)),
            dims=dims_list,
            coords={d: o_t.coords[d] for d in dims_list if d in o_t.indexes},
        )
    if has_w:
        w_t = (
            w_aligned.broadcast_like(core_template).transpose(*dims_list)
            if w_core_only
            else w_aligned.broadcast_like(o_t).transpose(*order)
        )
    else:
        w_t = None

    g_t = _broadcast_labels(group_codes, o_t, order, -1).astype(np.int32) if group_codes is not None else None
    if region_bitmask is not None:
        r_t = (
            _broadcast_labels(region_bitmask, core_template, dims_list, 0).astype(np.uint64)
            if r_core_only
            else _broadcast_labels(region_bitmask, o_t, order, 0).astype(np.uint64)
        )
    else:
        r_t = None

    is_dask = (
        _is_dask_backed(o_t)
        or _is_dask_backed(m_t)
        or (w_t is not None and _is_dask_backed(w_t))
        or (r_t is not None and _is_dask_backed(r_t))
        or (g_t is not None and _is_dask_backed(g_t))
    )

    if is_dask:
        import dask.array as da

        if not (_is_dask_backed(o_t) or _is_dask_backed(m_t)):
            chunks = {}
            for auxiliary in (w_t, g_t, r_t):
                if auxiliary is not None and _is_dask_backed(auxiliary):
                    for dim_name, sizes in auxiliary.chunksizes.items():
                        chunks.setdefault(dim_name, sizes)
            o_t = o_t.chunk({dim: chunks.get(dim, "auto") for dim in order})
        if not _is_dask_backed(o_t):
            o_t = o_t.chunk(m_t.chunksizes)
        o_t, m_t = _align_mixed_pair(o_t, m_t)
        if not _is_dask_backed(m_t):
            m_t = m_t.chunk(o_t.chunksizes)
        use_f32 = o_t.dtype == np.float32 and m_t.dtype == np.float32 and (w_t is None or w_t.dtype == np.float32)
        dt = np.float32 if use_f32 else np.float64
        data_ind = tuple(range(n_non + n_core))
        core_ind = tuple(range(n_non, n_non + n_core))

        if not has_w:
            w_da, w_ind = da.empty((0,), chunks=(0,), dtype=dt), (-1,)
        elif w_core_only:
            w_da = w_t.chunk({d: o_t.chunksizes[d] for d in dims_list}).astype(dt).data
            w_ind = core_ind
        else:
            w_da = w_t.chunk({d: o_t.chunksizes[d] for d in order}).astype(dt).data
            w_ind = data_ind

        if g_t is None:
            g_da, g_ind = da.from_array(np.array([0], dtype=np.int32), chunks=(1,)), (-2,)
        else:
            g_da = g_t.chunk({d: o_t.chunksizes[d] for d in order}).data
            g_ind = data_ind

        if r_t is None:
            r_da, r_ind = da.from_array(np.array([1], dtype=np.uint64), chunks=(1,)), (-3,)
        elif r_core_only:
            r_da = r_t.chunk({d: o_t.chunksizes[d] for d in dims_list}).data
            r_ind = core_ind
        else:
            r_da = r_t.chunk({d: o_t.chunksizes[d] for d in order}).data
            r_ind = data_ind

        # Optional 1D global index offset for exact single-axis PhaseError / argmax
        if n_core == 1 and any(metric.upper() == "PHASE_ERROR" for metric in metrics):
            c_sizes = o_t.chunksizes[dims_list[0]]
            starts = np.concatenate([[0], np.cumsum(c_sizes)[:-1]]).astype(np.int64)
            off_da = da.from_array(starts, chunks=1)
            off_ind = (n_non,)
        else:
            off_da = da.from_array(np.array([0], dtype=np.int64), chunks=(1,))
            off_ind = (-4,)

        def _map_p1(ob, mb, wb, gb, rb, off_b):
            nb_s = ob.shape[:n_non]
            n_out = int(np.prod(nb_s, dtype=int)) if n_non else 1
            c_len = int(np.prod(ob.shape[n_non:], dtype=int)) if n_core else 1
            fn = rust_core.accumulate_grouped_f32 if use_f32 else rust_core.accumulate_grouped_f64
            st = fn(
                np.ascontiguousarray(ob, dtype=dt).reshape(n_out, c_len),
                np.ascontiguousarray(mb, dtype=dt).reshape(n_out, c_len),
                np.ascontiguousarray(wb, dtype=dt).reshape(-1),
                has_w,
                np.ascontiguousarray(gb, dtype=np.int32).reshape(-1),
                np.ascontiguousarray(rb, dtype=np.uint64).reshape(-1),
                thr_sorted,
                max_sorted,
                layout.flags,
                n_groups,
                n_regions,
                allow_rayon_in_task(True),
                minval,
                maxval,
                pc_tol,
                int(np.asarray(off_b).ravel()[0]),
                weight_contingency,
            )
            return st.reshape(*nb_s, *([1] * n_core), n_buckets, layout.total_slots)

        def _merge_p1(xb, axis, keepdims):
            nb_s = xb.shape[: xb.ndim - len(axis) - 2]
            n_out = int(np.prod(nb_s, dtype=int)) if nb_s else 1
            n_k = int(np.prod([xb.shape[a] for a in axis], dtype=int))
            m = rust_core.merge_states(
                np.ascontiguousarray(xb, dtype=np.float64).reshape(n_out, n_k, n_buckets, layout.total_slots),
                layout.flags,
                layout.n_thresholds,
            )
            if keepdims:
                return m.reshape(*nb_s, *([1] * len(axis)), n_buckets, layout.total_slots)
            return m.reshape(*nb_s, n_buckets, layout.total_slots)

        bkt_ax, sl_ax = n_non + n_core, n_non + n_core + 1
        partials = da.blockwise(
            _map_p1,
            (*data_ind, bkt_ax, sl_ax),
            o_t.data,
            data_ind,
            m_t.data,
            data_ind,
            w_da,
            w_ind,
            g_da,
            g_ind,
            r_da,
            r_ind,
            off_da,
            off_ind,
            adjust_chunks={ax: 1 for ax in core_ind},
            new_axes={bkt_ax: n_buckets, sl_ax: layout.total_slots},
            # Inputs share chunk boundaries. The offset input has one value per core block.
            align_arrays=False,
            concatenate=True,
            dtype=np.float64,
            meta=np.empty(0, dtype=np.float64),
        )
        reduced = da.reduction(
            partials,
            chunk=lambda x, axis, keepdims: x if keepdims else np.squeeze(x, axis=axis),
            combine=_merge_p1,
            aggregate=_merge_p1,
            axis=core_ind,
            keepdims=False,
            dtype=np.float64,
            split_every=split_every,
            meta=np.empty(0, dtype=np.float64),
        )
        state = xr.DataArray(reduced, dims=[*noncore, bucket_dim, slot_dim], coords=coords)
    else:
        nb_s = tuple(o_t.sizes[d] for d in noncore)
        n_out = int(np.prod(nb_s, dtype=int)) if n_non else 1
        c_len = int(np.prod([o_t.sizes[d] for d in dims_list], dtype=int)) if n_core else 1
        use_f32 = o_t.dtype == np.float32 and m_t.dtype == np.float32 and (w_t is None or w_t.dtype == np.float32)
        dt = np.float32 if use_f32 else np.float64
        fn = rust_core.accumulate_grouped_f32 if use_f32 else rust_core.accumulate_grouped_f64
        st = fn(
            np.ascontiguousarray(o_t.values, dtype=dt).reshape(n_out, c_len),
            np.ascontiguousarray(m_t.values, dtype=dt).reshape(n_out, c_len),
            np.ascontiguousarray(w_t.values, dtype=dt).reshape(-1) if has_w else np.empty(0, dtype=dt),
            has_w,
            np.ascontiguousarray(g_t.values, dtype=np.int32).reshape(-1)
            if g_t is not None
            else np.array([0], dtype=np.int32),
            np.ascontiguousarray(r_t.values, dtype=np.uint64).reshape(-1)
            if r_t is not None
            else np.array([1], dtype=np.uint64),
            thr_sorted,
            max_sorted,
            layout.flags,
            n_groups,
            n_regions,
            True,
            minval,
            maxval,
            pc_tol,
            0,
            weight_contingency,
        )

        state = xr.DataArray(
            st.reshape(*nb_s, n_buckets, layout.total_slots),
            dims=[*noncore, bucket_dim, slot_dim],
            coords=coords,
        )

    # Optional Pass 2 (only executed when IOA / d1 / E1 / mNSE / rNSE / WDIOA / WDAC requested)
    p2_state: xr.DataArray | None = None
    if layout.p2_total_slots > 0:
        u_cnt_s = state.isel({slot_dim: 5}, drop=True)
        w_sum_s = state.isel({slot_dim: 6}, drop=True)
        mo_u = state.isel({slot_dim: 13}, drop=True).where(u_cnt_s > 0)
        mo_w = state.isel({slot_dim: 7}, drop=True).where(w_sum_s > 0)
        if layout.flags & FLAG_CIRCULAR:
            obs_c = state.isel({slot_dim: 0}, drop=True)
            mod_c = state.isel({slot_dim: 1}, drop=True)
            mo_rad = state.isel({slot_dim: layout.circ_off + 4}, drop=True) / obs_c.where(obs_c > 0)
            mm_rad = state.isel({slot_dim: layout.circ_off + 5}, drop=True) / mod_c.where(mod_c > 0)
        else:
            mo_rad = xr.zeros_like(mo_u)
            mm_rad = xr.zeros_like(mo_u)

        means_4 = xr.concat([mo_u, mo_w, mo_rad, mm_rad], dim=component_dim).transpose(
            *noncore, bucket_dim, component_dim
        )

        if is_dask:
            import dask.array as da

            mn_da = means_4.data
            if noncore:
                mn_da = mn_da.rechunk((*tuple(o_t.chunksizes[d] for d in noncore), (n_buckets,), (4,)))
            else:
                mn_da = mn_da.rechunk(((n_buckets,), (4,)))
            for _ in range(n_core):
                mn_da = da.expand_dims(mn_da, axis=n_non)

            def _map_p2(ob, mb, wb, gb, rb, mnb):
                nb_s = ob.shape[:n_non]
                n_out = int(np.prod(nb_s, dtype=int)) if n_non else 1
                c_len = int(np.prod(ob.shape[n_non:], dtype=int)) if n_core else 1
                fn2 = rust_core.accumulate_pass2_f32 if use_f32 else rust_core.accumulate_pass2_f64
                p2_res = fn2(
                    np.ascontiguousarray(ob, dtype=dt).reshape(n_out, c_len),
                    np.ascontiguousarray(mb, dtype=dt).reshape(n_out, c_len),
                    np.ascontiguousarray(wb, dtype=dt).reshape(-1),
                    has_w,
                    weight_ioa,
                    np.ascontiguousarray(gb, dtype=np.int32).reshape(-1),
                    np.ascontiguousarray(rb, dtype=np.uint64).reshape(-1),
                    np.ascontiguousarray(mnb, dtype=np.float64).reshape(n_out, n_buckets, 4),
                    layout.p2_flags,
                    n_groups,
                    n_regions,
                    allow_rayon_in_task(True),
                    minval,
                    maxval,
                )
                return p2_res.reshape(*nb_s, *([1] * n_core), n_buckets, layout.p2_total_slots)

            mcomp_ax = n_non + n_core + 2
            p2_part = da.blockwise(
                _map_p2,
                (*data_ind, bkt_ax, sl_ax),
                o_t.data,
                data_ind,
                m_t.data,
                data_ind,
                w_da,
                w_ind,
                g_da,
                g_ind,
                r_da,
                r_ind,
                mn_da,
                (*data_ind, bkt_ax, mcomp_ax),
                adjust_chunks={ax: 1 for ax in core_ind},
                new_axes={sl_ax: layout.p2_total_slots},
                align_arrays=True,
                concatenate=True,
                dtype=np.float64,
                meta=np.empty(0, dtype=np.float64),
            ).sum(axis=core_ind)
            p2_state = xr.DataArray(p2_part, dims=[*noncore, bucket_dim, p2_dim], coords=coords)
        else:
            fn2 = rust_core.accumulate_pass2_f32 if use_f32 else rust_core.accumulate_pass2_f64
            p2_res = fn2(
                np.ascontiguousarray(o_t.values, dtype=dt).reshape(n_out, c_len),
                np.ascontiguousarray(m_t.values, dtype=dt).reshape(n_out, c_len),
                np.ascontiguousarray(w_t.values, dtype=dt).reshape(-1) if has_w else np.empty(0, dtype=dt),
                has_w,
                weight_ioa,
                np.ascontiguousarray(g_t.values, dtype=np.int32).reshape(-1)
                if g_t is not None
                else np.array([0], dtype=np.int32),
                np.ascontiguousarray(r_t.values, dtype=np.uint64).reshape(-1)
                if r_t is not None
                else np.array([1], dtype=np.uint64),
                np.ascontiguousarray(means_4.values, dtype=np.float64).reshape(n_out, n_buckets, 4),
                layout.p2_flags,
                n_groups,
                n_regions,
                True,
                minval,
                maxval,
            )
            p2_state = xr.DataArray(
                p2_res.reshape(*nb_s, n_buckets, layout.p2_total_slots),
                dims=[*noncore, bucket_dim, p2_dim],
                coords=coords,
            )

    if n_buckets == 1 and group_codes is None and region_bitmask is None:
        state = state.isel({bucket_dim: 0}, drop=True)
        if p2_state is not None:
            p2_state = p2_state.isel({bucket_dim: 0}, drop=True)

    elif bucket_dim != "_bucket":
        # Grouped results expose this dimension to the grouped API. All input
        # dimensions are reduced there, so the public bucket name is free.
        state = state.drop_vars("_bucket", errors="ignore").rename({bucket_dim: "_bucket"})
        if p2_state is not None:
            p2_state = p2_state.drop_vars("_bucket", errors="ignore").rename({bucket_dim: "_bucket"})

    if standalone_error:
        weight_sum = state.isel({slot_dim: 1}, drop=True)
        mean = state.isel({slot_dim: 0}, drop=True) / weight_sum.where(weight_sum > 0)
        return {standalone_error: np.sqrt(mean) if standalone_error == "RMSE" else mean}

    options = {
        "metrics": metrics,
        "layout": layout,
        "obs_template": xr.DataArray(attrs=obs.attrs) if finalize_scorecard else obs,
        "thresholds_sorted": thr_sorted,
        "inv_threshold_order": inv_order,
        "squeeze_single_threshold": (
            len(thresholds) == 1 and not isinstance(thresholds, (list, np.ndarray, xr.DataArray))
        ),
        "weight_contingency": weight_contingency,
        "weight_ioa": weight_ioa,
    }
    if is_dask and finalize_scorecard and state.ndim > 1:
        return _finalize_scorecard_blocks(state, p2_state, options)
    return finalize_from_states(state, p2_state, **options)


def _finalize_scorecard_blocks(state, p2_state, options):
    """Derive all scalar scores for each retained chunk in a single task."""
    occupied = set(state.dims) | set(state.coords)
    if p2_state is not None:
        occupied.update(p2_state.dims)
    state_key, pass2_key = _unique_names(occupied, ("state", "pass2"))
    states = xr.Dataset({state_key: state})
    if p2_state is not None:
        states[pass2_key] = p2_state

    def finalize_block(block, options):
        with np.errstate(divide="ignore", invalid="ignore"):
            return xr.Dataset(finalize_from_states(block[state_key], block.get(pass2_key), **options))

    slot_dim = state.dims[-1]
    example = xr.Dataset({state_key: xr.DataArray(np.zeros(state.sizes[slot_dim]), dims=slot_dim)})
    if p2_state is not None:
        p2_dim = p2_state.dims[-1]
        example[pass2_key] = xr.DataArray(np.zeros(p2_state.sizes[p2_dim]), dims=p2_dim)
    prototype = finalize_block(example, options)
    sample = state.isel({slot_dim: 0}, drop=True)
    template = xr.Dataset(
        {
            name: xr.zeros_like(sample, dtype=value.dtype).assign_attrs(value.attrs)
            for name, value in prototype.data_vars.items()
        }
    )
    return dict(xr.map_blocks(finalize_block, states, kwargs={"options": options}, template=template).data_vars)


def finalize_from_states(
    state: xr.DataArray,
    p2_state: xr.DataArray | None,
    *,
    metrics: Sequence[str],
    layout: CompiledLayout,
    obs_template: xr.DataArray,
    thresholds_sorted: np.ndarray,
    inv_threshold_order: np.ndarray | None,
    squeeze_single_threshold: bool,
    weight_contingency: bool,
    weight_ioa: bool,
) -> dict[str, xr.DataArray]:
    """Derive requested scores lazily from the reduced state tensor."""
    slot_dim = state.dims[-1]

    def s(idx):
        return state.isel({slot_dim: idx}, drop=True)

    obs_cnt, mod_cnt, mod_sum_all = s(0), s(1), s(2)
    pair_cnt, val_w, u_cnt, w_sum = s(3), s(4), s(5), s(6)
    w_mo, w_mm, w_m2o, w_m2m, w_cov, w_abs = s(7), s(8), s(9), s(10), s(11), s(12)
    u_mo, u_mm, u_m2o, u_m2m, u_cov = s(13), s(14), s(15), s(16), s(17)

    safe_w = w_sum.where(w_sum > 0)
    safe_u = u_cnt.where(u_cnt > 0)

    w_bias = w_mm - w_mo
    w_crmse2 = (w_m2m + w_m2o - 2.0 * w_cov).clip(min=0.0) / safe_w
    w_sse = (w_m2m + w_m2o - 2.0 * w_cov).clip(min=0.0) + safe_w * (w_bias**2)
    w_mse = w_sse / safe_w
    w_vo, w_vm, w_cv = w_m2o / safe_w, w_m2m / safe_w, w_cov / safe_w
    w_sd = np.sqrt(w_vo * w_vm)
    w_r = (w_cv / w_sd.where(w_sd > 0)).clip(-1.0, 1.0)

    u_bias = u_mm - u_mo
    u_sse = (u_m2m + u_m2o - 2.0 * u_cov).clip(min=0.0) + safe_u * (u_bias**2)
    u_mse = u_sse / safe_u
    u_vo = u_m2o / safe_u

    out: dict[str, xr.DataArray] = {}
    for raw_name in metrics:
        up = raw_name.upper()
        if up in ("N", "OBSERVATION_COUNT", "NO"):
            out[raw_name] = obs_cnt
        elif up == "NP":
            out[raw_name] = mod_cnt
        elif up == "MP":
            out[raw_name] = mod_sum_all / mod_cnt.where(mod_cnt > 0)
        elif up in ("NOP", "PAIRED_COUNT"):
            out[raw_name] = pair_cnt
        elif up == "VALID_WEIGHT":
            out[raw_name] = val_w
        elif up == "OBS":
            out[raw_name] = w_mo.where(w_sum > 0)
        elif up == "MOD":
            out[raw_name] = w_mm.where(w_sum > 0)
        elif up in ("MB", "MO", "BIAS"):
            out[raw_name] = w_bias.where(w_sum > 0)
        elif up in ("MAE", "ME"):
            out[raw_name] = w_abs / safe_w
        elif up == "MSE":
            out[raw_name] = w_mse
        elif up in ("RMSE", "RM"):
            out[raw_name] = np.sqrt(w_mse)
        elif up in ("CRMSE", "STDO", "STDP"):
            out[raw_name] = np.sqrt(w_crmse2)
        elif up in ("R", "PEARSONR", "CORR", "AC", "CORR_INDEX"):
            out[raw_name] = w_r
        elif up == "R2":
            out[raw_name] = w_r**2
        elif up == "CCC":
            den = w_vo + w_vm + w_bias**2
            out[raw_name] = (2.0 * w_cv) / den.where(den > 0)
        elif up == "KGE":
            alpha = np.sqrt(w_vm / w_vo.where(w_vo > 0))
            beta = w_mm / w_mo.where(w_mo != 0)
            out[raw_name] = 1.0 - np.sqrt((w_r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
        elif up == "TAYLOR_SKILL":
            nstd = np.sqrt(w_vm) / np.sqrt(w_vo).where(w_vo > 0)
            out[raw_name] = (4.0 * (w_r + 1.0)) / (((nstd + 1.0 / nstd) ** 2) * 2.0)
        elif up == "RMSES":
            slope = xr.where(u_m2o != 0, u_cov / u_m2o, 0.0)
            sse_reg = ((slope - 1.0) ** 2) * u_m2o + safe_u * (u_bias**2)
            out[raw_name] = np.sqrt(sse_reg.clip(min=0.0) / safe_u)
        elif up == "RMSEU":
            rss = xr.where(u_m2o != 0, u_m2m - (u_cov**2) / u_m2o, u_m2m)
            out[raw_name] = np.sqrt(rss.clip(min=0.0) / safe_u)
        elif up in ("NSE", "NSC", "NSEM", "MSESS"):
            res = 1.0 - w_sse / w_m2o.where(w_m2o != 0)
            res = xr.where((w_sse == 0) & (w_m2o == 0) & (w_sum > 0), 1.0, res)
            res = xr.where((w_sse != 0) & (w_m2o == 0) & (w_sum > 0), -np.inf, res)
            out[raw_name] = res
        elif up == "NSE_ALPHA":
            out[raw_name] = np.sqrt(w_vm) / np.sqrt(w_vo).where(w_vo > 0)
        elif up == "NSE_BETA":
            out[raw_name] = w_mm / w_mo.where(w_mo != 0)
        elif up == "NMSE":
            out[raw_name] = xr.where(u_vo == 0, 0.0, u_mse / u_vo).where(u_cnt > 0)
        elif up == "BIAS_FRACTION":
            out[raw_name] = xr.where(w_mse == 0, 0.0, (w_bias**2) / w_mse).where(w_sum > 0)
        elif up == "NMB":
            out[raw_name] = 100.0 * w_bias / w_mo.where(w_mo != 0)
        elif up == "NMB_ABS":
            out[raw_name] = 100.0 * w_bias / abs(w_mo).where(w_mo != 0)
        elif up == "VOLUMETRIC_ERROR":
            out[raw_name] = abs(w_bias) / abs(w_mo).where(w_mo != 0)
        elif up in ("NME", "NME_M"):
            u_ad = s(layout.vol_off + 1)
            u_so = (safe_u * u_mo).where((safe_u * u_mo) != 0)
            out[raw_name] = (u_ad / u_so) * 100.0
        elif up == "NME_M_ABS":
            u_ad = s(layout.vol_off + 1)
            u_so = abs(safe_u * u_mo).where((safe_u * u_mo) != 0)
            out[raw_name] = (u_ad / u_so) * 100.0
        elif up in ("MNB", "MNE", "MAPE", "MAPEM", "MAPE_MOD", "RMSPE", "FB", "FE", "SMAPE", "SMAPEM"):
            rl = layout.rel_off
            nz = s(rl).where(s(rl) > 0)
            if up == "MNB":
                out[raw_name] = (s(rl + 1) / nz) * 100.0
            elif up == "MNE":
                out[raw_name] = (s(rl + 2) / nz) * 100.0
            elif up in ("MAPE", "MAPEM"):
                out[raw_name] = (s(rl + 3) / nz) * 100.0
            elif up == "RMSPE":
                out[raw_name] = 100.0 * np.sqrt(s(rl + 4) / nz)
            elif up == "MAPE_MOD":
                out[raw_name] = (s(rl + 5) / safe_u) * 100.0
            elif up == "FB":
                out[raw_name] = (s(rl + 7) / s(rl + 6).where(s(rl + 6) > 0)) * 200.0
            elif up == "FE":
                out[raw_name] = (s(rl + 8) / s(rl + 6).where(s(rl + 6) > 0)) * 200.0
            else:
                out[raw_name] = (s(rl + 10) / s(rl + 9).where(s(rl + 9) > 0)) * 200.0
        elif up in ("MG", "VG", "LOG_ERROR", "RMSLE", "NSELOG"):
            lg = layout.log_off
            lw = s(lg).where(s(lg) > 0)
            if up == "MG":
                out[raw_name] = np.exp(s(lg + 1) / lw)
            elif up == "VG":
                out[raw_name] = np.exp(s(lg + 2) / lw)
            elif up == "LOG_ERROR":
                out[raw_name] = np.sqrt(s(lg + 3) / safe_u)
            elif up == "RMSLE":
                out[raw_name] = np.sqrt(s(lg + 4) / safe_u)
            else:
                lw6 = s(lg + 5)
                m2_l = s(lg + 8)
                sse_l = s(lg + 9)
                res = 1.0 - sse_l / m2_l.where(m2_l != 0)
                res = xr.where((sse_l == 0) & (m2_l == 0) & (lw6 > 0), 1.0, res)
                res = xr.where((sse_l != 0) & (m2_l == 0) & (lw6 > 0), -np.inf, res)
                out[raw_name] = res.where(lw6 > 0)
        elif up in ("VETS", "FAC2", "PC"):
            vl = layout.vol_off
            if up == "VETS":
                hits_v = s(vl)
                so, sm = safe_w * w_mo, safe_w * w_mm
                union_v = so + sm - hits_v
                hrand = (so * sm) / union_v.where(union_v != 0)
                den = union_v - hrand
                out[raw_name] = xr.where(den == 0, 1.0, (hits_v - hrand) / den).where(w_sum > 0)
            elif up == "FAC2":
                out[raw_name] = s(vl + 3) / safe_u
            else:
                out[raw_name] = (s(vl + 4) / safe_u) * 100.0
        elif up in ("NRMSE", "RMSE_NORM", "MAE_NORM", "USUTPB", "USUTPE", "PHASE_ERROR"):
            e = layout.ext_off
            min_o, max_o, max_m = s(e), s(e + 1), s(e + 3)
            rng_o = (max_o - min_o).where(u_cnt > 0)
            if up == "NRMSE":
                rmse_v = np.sqrt(u_mse)
                out[raw_name] = xr.where(rng_o == 0, 0.0, rmse_v / rng_o).where(u_cnt > 0)
            elif up == "RMSE_NORM":
                rmse_v = np.sqrt(u_mse)
                out[raw_name] = xr.where(rng_o == 0, rmse_v, rmse_v / rng_o).where(u_cnt > 0)
            elif up == "MAE_NORM":
                mae_v = w_abs / safe_w
                out[raw_name] = xr.where(rng_o == 0, mae_v, mae_v / rng_o).where(u_cnt > 0)
            elif up == "USUTPB":
                out[raw_name] = ((max_m - max_o) / max_o.where(max_o != 0)) * 100.0
            elif up == "USUTPE":
                out[raw_name] = (abs(max_m - max_o) / max_o.where(max_o != 0)) * 100.0
            else:
                io_idx, im_idx = s(e + 5), s(e + 7)
                out[raw_name] = (im_idx - io_idx).where((io_idx >= 0) & (im_idx >= 0))
        elif up in ("WDMB", "WDMB_M", "WDME", "WDME_M", "WDRMSE", "WDRMSE_M", "WDNMB_M"):
            c = layout.circ_off
            nc = s(c).where(s(c) > 0)
            if up in ("WDMB", "WDMB_M"):
                out[raw_name] = s(c + 1) / nc
            elif up in ("WDME", "WDME_M"):
                out[raw_name] = s(c + 2) / nc
            elif up in ("WDRMSE", "WDRMSE_M"):
                out[raw_name] = np.sqrt(s(c + 3) / nc)
            else:
                u_so = (safe_u * u_mo).where((safe_u * u_mo) != 0)
                out[raw_name] = (s(c + 1) / u_so) * 100.0
        elif up in CATEGORICAL_NAMES and layout.n_thresholds > 0:
            from .. import contingency_metrics as cat

            th = layout.thr_off
            hits = state.isel({slot_dim: slice(th, th + 3 * layout.n_thresholds, 3)}).rename({slot_dim: "threshold"})
            obs_ev = state.isel({slot_dim: slice(th + 1, th + 3 * layout.n_thresholds, 3)}).rename(
                {slot_dim: "threshold"}
            )
            mod_ev = state.isel({slot_dim: slice(th + 2, th + 3 * layout.n_thresholds, 3)}).rename(
                {slot_dim: "threshold"}
            )
            if inv_threshold_order is not None:
                hits = hits.isel(threshold=inv_threshold_order)
                obs_ev = obs_ev.isel(threshold=inv_threshold_order)
                mod_ev = mod_ev.isel(threshold=inv_threshold_order)
                th_vals = thresholds_sorted[inv_threshold_order]
            else:
                th_vals = thresholds_sorted
            hits = hits.assign_coords(threshold=th_vals)
            obs_ev = obs_ev.assign_coords(threshold=th_vals)
            mod_ev = mod_ev.assign_coords(threshold=th_vals)
            if squeeze_single_threshold and layout.n_thresholds == 1:
                hits = hits.isel(threshold=0, drop=True)
                obs_ev = obs_ev.isel(threshold=0, drop=True)
                mod_ev = mod_ev.isel(threshold=0, drop=True)

            tot_c = safe_w if weight_contingency else safe_u
            misses = obs_ev - hits
            fa = mod_ev - hits
            cn = tot_c - hits - misses - fa

            if up == "POD":
                out[raw_name] = cat._pod_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "FAR":
                out[raw_name] = cat._far_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "HSS":
                out[raw_name] = cat._hss_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "CSI":
                out[raw_name] = cat._csi_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "TSS":
                out[raw_name] = cat._tss_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "ETS":
                out[raw_name] = cat._ets_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "FBI":
                out[raw_name] = cat._fbi_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "BSS_BINARY":
                out[raw_name] = cat._bss_binary_from_counts(obs_template, hits, misses, fa, cn)
            elif up == "EDS":
                valid_eds = (hits > 0) & (obs_ev > 0) & (mod_ev > 0) & (tot_c > 0)
                out[raw_name] = xr.where(
                    valid_eds,
                    np.log(hits / tot_c) / np.log((obs_ev / tot_c) * (mod_ev / tot_c)),
                    np.nan,
                )
        elif up in PASS2_SUPPORTED and p2_state is not None:

            def p2(idx):
                return p2_state.isel({p2_state.dims[-1]: idx}, drop=True)

            if up in ("IOA", "IOA_M", "IOA_PRIME"):
                den = p2(layout.p2_offsets[P2_IOA_SQ])
                num = w_sse if weight_ioa else u_sse
                res = 1.0 - num / den.where(den != 0)
                if up == "IOA_PRIME":
                    res = xr.where((num == 0) & (den == 0) & (u_cnt > 0), 1.0, res)
                    res = xr.where((num != 0) & (den == 0) & (u_cnt > 0), -np.inf, res)
                out[raw_name] = res
            elif up == "D1":
                den = p2(layout.p2_offsets[P2_IOA_ABS])
                num = w_abs
                res = 1.0 - num / den.where(den != 0)
                res = xr.where((num == 0) & (den == 0) & (u_cnt > 0), 1.0, res)
                res = xr.where((num != 0) & (den == 0) & (u_cnt > 0), -np.inf, res)
                out[raw_name] = res
            elif up in ("E1", "E1_PRIME", "MNSE"):
                den = p2(layout.p2_offsets[P2_OBS_ABS])
                num = w_abs
                res = 1.0 - num / den.where(den != 0)
                res = xr.where((num == 0) & (den == 0) & (w_sum > 0), 1.0, res)
                res = xr.where((num != 0) & (den == 0) & (w_sum > 0), -np.inf, res)
                out[raw_name] = res
            elif up == "RNSE":
                off = layout.p2_offsets[P2_RNSE]
                num, den = p2(off), p2(off + 1)
                res = 1.0 - num / den.where(den != 0)
                res = xr.where((num == 0) & (den == 0) & (w_sum > 0), 1.0, res)
                res = xr.where((num != 0) & (den == 0) & (w_sum > 0), -np.inf, res)
                out[raw_name] = res
            elif up in ("WDIOA", "WDIOA_M"):
                off = layout.p2_offsets[P2_CIRC_IOA]
                num, den = p2(off), p2(off + 1)
                out[raw_name] = xr.where(den == 0, 1.0, 1.0 - num / den).where(u_cnt > 0)
            elif up == "WDAC":
                off = layout.p2_offsets[P2_WDAC_SIN]
                ab, a2, b2 = p2(off), p2(off + 1), p2(off + 2)
                out[raw_name] = ab / np.sqrt((a2 * b2).where(a2 * b2 > 0))

    return out
