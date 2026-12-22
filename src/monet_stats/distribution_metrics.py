"""
Distributional metrics for model evaluation (Aero Protocol Compliant).
"""

from typing import Iterable, Optional, Union

import numpy as np
import xarray as xr
from scipy.stats import energy_distance, entropy, wasserstein_distance

from ._engine.runtime import has_rust_core as _hrc
from .utils_stats import _align_mixed_pair, _is_dask_backed, _resolve_axis_to_dim, _update_history, ensure_single_chunk


def _block_rows(blk: np.ndarray, perm: list, n_noncore: int):
    """Transpose a block to (noncore..., core...) and flatten to slice rows."""
    t = np.transpose(blk, perm)
    nb_shape = t.shape[:n_noncore]
    core_size = int(np.prod(t.shape[n_noncore:], dtype=int)) if t.size else 0
    return t.reshape(-1, core_size), nb_shape


# Blocks with at least this many slice rows use the vectorized (flat
# bincount) histogram kernel; smaller blocks keep the per-row loop, which
# is faster there and avoids large temporary index arrays.
_VEC_ROW_THRESHOLD = 0 if _hrc() else 256


def _bin_index(rows: np.ndarray, lo: np.ndarray, hi: np.ndarray, bins: int):
    """
    Vectorized ``np.histogram`` bin indices with exact edge semantics.

    ``lo``/``hi`` are per-row effective edges (already degenerate-expanded).
    Arithmetic binning is corrected against materialized edges (two passes)
    so values exactly on edges land in the same bins as ``np.histogram``,
    including the closed last bin.
    """
    n_rows = rows.shape[0]
    lo = np.broadcast_to(np.asarray(lo, dtype=float).reshape(-1), (n_rows,))
    hi = np.broadcast_to(np.asarray(hi, dtype=float).reshape(-1), (n_rows,))
    has_data = ~np.isnan(rows).all(axis=1) if rows.shape[1] else np.zeros(n_rows, dtype=bool)
    if np.any(has_data & ~(np.isfinite(lo) & np.isfinite(hi))):
        raise ValueError("range parameter must be finite")
    width = (hi - lo) / bins
    edges = lo[:, None] + width[:, None] * np.arange(bins + 1)[None, :]
    edges[:, -1] = hi
    valid = ~np.isnan(rows) & (rows >= lo[:, None]) & (rows <= hi[:, None])
    x = np.where(valid, rows, lo[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = np.floor((x - lo[:, None]) / width[:, None]).astype(int)
    idx = np.clip(idx, 0, bins - 1)
    row_idx = np.arange(n_rows)[:, None]
    for _ in range(2):
        idx = np.where(valid & (idx < bins - 1) & (x >= edges[row_idx, idx + 1]), idx + 1, idx)
        idx = np.where(valid & (idx > 0) & (x < edges[row_idx, idx]), idx - 1, idx)
    return idx, valid


def _effective_edges(lo: np.ndarray, hi: np.ndarray):
    """Expand degenerate (constant-slice) ranges like ``np.histogram``."""
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    degenerate = ~(hi > lo)
    return np.where(degenerate, lo - 0.5, lo), np.where(degenerate, hi + 0.5, hi)


def _hist_rows_vec(rows: np.ndarray, lo: np.ndarray, hi: np.ndarray, bins: int) -> np.ndarray:
    from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

    if has_rust_core():
        return rust_core.hist1d_f64(
            np.ascontiguousarray(rows, dtype=np.float64),
            np.ascontiguousarray(lo, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(hi, dtype=np.float64).reshape(-1),
            int(bins),
            allow_rayon_in_task(True),
        )
    """Vectorized per-row 1D histogram counts for a (rows × core) block."""
    idx, valid = _bin_index(rows, lo, hi, bins)
    flat = (np.arange(rows.shape[0])[:, None] * bins + idx)[valid]
    return np.bincount(flat, minlength=rows.shape[0] * bins).reshape(rows.shape[0], bins).astype(float)


def _hist2_rows_vec(orows, mrows, lo_o, hi_o, lo_m, hi_m, bins: int) -> np.ndarray:
    from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

    if has_rust_core():
        return rust_core.hist2d_f64(
            np.ascontiguousarray(orows, dtype=np.float64),
            np.ascontiguousarray(mrows, dtype=np.float64),
            np.ascontiguousarray(lo_o, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(hi_o, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(lo_m, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(hi_m, dtype=np.float64).reshape(-1),
            int(bins),
            allow_rayon_in_task(True),
        )
    """Vectorized per-row joint 2D histogram counts for a block."""
    idx_o, valid_o = _bin_index(orows, lo_o, hi_o, bins)
    idx_m, valid_m = _bin_index(mrows, lo_m, hi_m, bins)
    valid = valid_o & valid_m
    flat = ((np.arange(orows.shape[0])[:, None] * bins + idx_o) * bins + idx_m)[valid]
    return np.bincount(flat, minlength=orows.shape[0] * bins * bins).reshape(orows.shape[0], bins, bins).astype(float)


def _chunked_histograms(obs, mod, core_dims, bins, bin_range, joint=False, paired_range=False):
    """
    Per-chunk histogram counts summed over ``core_dims`` (Dask-backed xarray only).

    Each Dask block contributes a partial histogram (core axes retained as
    singleton axes, then summed over the core dimensions), so tasks stay
    bounded by the input chunk size instead of gathering the full reduction
    slice into one chunk. When ``bin_range`` is None, bin edges are the
    per-slice combined (obs, mod) min/max — computed by a fused per-block
    range pass — preserving the legacy per-slice semantics of the
    single-chunk ``apply_ufunc`` path.

    Returns
    -------
    tuple
        ``(counts_obs, counts_mod, width)`` for ``joint=False`` where counts
        have dims ``noncore + ["bin"]`` and ``width`` is a per-slice array or
        scalar bin width; ``(joint_counts,)`` for ``joint=True`` with dims
        ``noncore + ["bin_obs", "bin_mod"]``.
    """
    # Align mod axis order with obs so block permutations match.
    if set(mod.dims) == set(obs.dims) and mod.dims != obs.dims:
        mod = mod.transpose(*obs.dims)
    obs, mod = xr.broadcast(obs, mod)

    noncore = [d for d in obs.dims if d not in core_dims]
    n_noncore = len(noncore)
    n_core = len(core_dims)
    order = [*noncore, *core_dims]
    o_t = obs.transpose(*order)
    m_t = mod.transpose(*order)
    # Mixed pairs: wrap the eager partner as a lazily-chunked Dask array
    # (references the in-memory array; no computation) so the chunk-parallel
    # path applies whenever either input is Dask-backed.
    if _is_dask_backed(o_t) != _is_dask_backed(m_t):
        import dask.array as _da

        if not _is_dask_backed(o_t):
            o_t = xr.DataArray(
                _da.from_array(o_t.data, chunks=tuple(m_t.chunksizes[d][0] for d in order)),
                dims=order,
                coords=o_t.coords,
            )
        if not _is_dask_backed(m_t):
            m_t = xr.DataArray(
                _da.from_array(m_t.data, chunks=tuple(o_t.chunksizes[d][0] for d in order)),
                dims=order,
                coords=m_t.coords,
            )
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
    core_axes_t = tuple(range(n_noncore, n_noncore + n_core))

    def _singleton_chunks(da):
        return tuple((1,) * len(da.chunksizes[d]) if d in core_dims else tuple(da.chunksizes[d]) for d in order)

    def _wrap_counts(counts_da, new_dims):
        cd = dict(coords)
        for name in new_dims:
            cd[name] = np.arange(bins)
        return xr.DataArray(counts_da, dims=[*noncore, *new_dims], coords=cd)

    if bin_range is None and not any(o_t.sizes[d] == 0 for d in core_dims):
        # Fused range: one per-block partials pass [min_o, max_o, min_m, max_m],
        # then a single fan-in aggregation over the (tiny) partials.
        if tuple(m_t.chunksizes[d] for d in order) != tuple(o_t.chunksizes[d] for d in order):
            m_t = m_t.chunk({d: o_t.chunksizes[d] for d in order})

        def _range_partial(o_blk, m_blk):
            o = np.asarray(o_blk, dtype=np.float64)
            m = np.asarray(m_blk, dtype=np.float64)
            o_rows = o.reshape(-1, int(np.prod(o.shape[n_noncore:], dtype=int)) if o.ndim > n_noncore else 1)
            m_rows = m.reshape(-1, int(np.prod(m.shape[n_noncore:], dtype=int)) if m.ndim > n_noncore else 1)
            if o_rows.shape[0] == 0 or o_rows.shape[1] == 0:
                return np.zeros((*o.shape[:n_noncore], *([1] * n_core), 4))
            if paired_range:
                vo = ~np.isnan(o_rows) & ~np.isnan(m_rows)
                vm = vo
            else:
                vo = ~np.isnan(o_rows)
                vm = ~np.isnan(m_rows)
            omin = np.where(vo.any(axis=1), np.where(vo, o_rows, np.inf).min(axis=1), np.nan)
            omax = np.where(vo.any(axis=1), np.where(vo, o_rows, -np.inf).max(axis=1), np.nan)
            mmin = np.where(vm.any(axis=1), np.where(vm, m_rows, np.inf).min(axis=1), np.nan)
            mmax = np.where(vm.any(axis=1), np.where(vm, m_rows, -np.inf).max(axis=1), np.nan)
            partial = np.stack([omin, omax, mmin, mmax], axis=-1)

            return partial.reshape(*o.shape[:n_noncore], *([1] * n_core), 4)

        range_partials_da = o_t.data.map_blocks(
            _range_partial,
            m_t.data,
            dtype=float,
            new_axis=[len(order)],
            chunks=_singleton_chunks(o_t) + ((4,),),
        )
        range_partials = xr.DataArray(
            range_partials_da,
            dims=[*order, "range"],
            coords={**coords, "range": np.arange(4)},
        )

        def _range_agg(blk):
            arr = np.asarray(blk, dtype=np.float64)
            if arr.size == 0:
                return np.zeros((*arr.shape[:n_noncore], 2))
            import warnings as _warnings

            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore", category=RuntimeWarning)
                omin = np.nanmin(arr[..., 0], axis=core_axes_t)
                omax = np.nanmax(arr[..., 1], axis=core_axes_t)
                mmin = np.nanmin(arr[..., 2], axis=core_axes_t)
                mmax = np.nanmax(arr[..., 3], axis=core_axes_t)
            mn = np.where(omin < mmin, omin, mmin)
            mx = np.where(omax > mmax, omax, mmax)
            return np.stack([mn, mx], axis=-1)

        # Fan-in aggregation gathers all core-block partials into one task per
        # non-core block; bound that with tree reductions when the core block
        # count is very large (partials are tiny, so trees stay cheap).
        _n_core_blocks = int(np.prod([len(range_partials.chunksizes[d]) for d in core_dims], dtype=int))
        if _n_core_blocks <= 4096:
            agg_da = range_partials.data.map_blocks(
                _range_agg,
                dtype=float,
                drop_axis=[*core_axes_t, len(order)],
                new_axis=[n_noncore],
                chunks=tuple(tuple(o_t.chunksizes[d]) for d in noncore) + ((2,),),
            )
            agg = xr.DataArray(agg_da, dims=[*noncore, "range"], coords={**coords, "range": np.arange(2)})
            mn = agg.isel(range=0).drop_vars("range", errors="ignore")
            mx = agg.isel(range=1).drop_vars("range", errors="ignore")
        else:
            _omin = range_partials.isel(range=0).min(core_dims)
            _omax = range_partials.isel(range=1).max(core_dims)
            _mmin = range_partials.isel(range=2).min(core_dims)
            _mmax = range_partials.isel(range=3).max(core_dims)
            mn = xr.where(_omin < _mmin, _omin, _mmin)
            mx = xr.where(_omax > _mmax, _omax, _mmax)
        fixed_edges = None
        width = (mx - mn) / bins
    elif bin_range is None:
        # Empty core: preserve legacy reduction error behavior.
        if paired_range:
            _valid = obs.notnull() & mod.notnull()
            o_min, m_min = obs.where(_valid).min(core_dims), mod.where(_valid).min(core_dims)
            o_max, m_max = obs.where(_valid).max(core_dims), mod.where(_valid).max(core_dims)
        else:
            o_min, m_min = obs.min(core_dims), mod.min(core_dims)
            o_max, m_max = obs.max(core_dims), mod.max(core_dims)
        mn = xr.where(o_min < m_min, o_min, m_min)
        mx = xr.where(o_max > m_max, o_max, m_max)
        fixed_edges = None
        width = (mx - mn) / bins
    else:
        mn = mx = None
        width = None  # computed per-branch below
        if joint:
            r = [bin_range, bin_range] if isinstance(bin_range, tuple) else list(bin_range)
            fixed_edges = (
                np.linspace(r[0][0], r[0][1], bins + 1),
                np.linspace(r[1][0], r[1][1], bins + 1),
            )
        else:
            fixed_edges = np.linspace(bin_range[0], bin_range[1], bins + 1)
            width = float((bin_range[1] - bin_range[0]) / bins)

    # Edge arrays expanded to full ndim (transposed order) with singleton
    # core axes so blockwise alignment matches the data block grid.
    if fixed_edges is None:

        def _edges_for(da_t):
            def _expand(arr):
                out = arr
                for _ in range(n_core):
                    out = out[..., None]
                return out

            if not noncore:
                return (_expand(mn.data), _expand(mx.data))
            spec = {d: int(da_t.chunksizes[d][0]) for d in noncore}
            return (_expand(mn.chunk(spec).data), _expand(mx.chunk(spec).data))

        edge_args_obs = _edges_for(o_t)
        edge_args_mod = _edges_for(m_t)
    else:
        edge_args_obs = edge_args_mod = ()

    def _rows_of(blk):
        arr = np.asarray(blk)
        if arr.ndim == n_noncore:
            return arr.reshape(-1, 1), arr.shape
        return arr.reshape(-1, int(np.prod(arr.shape[n_noncore:], dtype=int))), arr.shape

    def _finish(partials_da, new_dims):
        wrapped = xr.DataArray(
            partials_da,
            dims=[*order, *new_dims],
            coords={**coords, **{name: np.arange(bins) for name in new_dims}},
        )
        return _wrap_counts(wrapped.sum(core_dims).data, new_dims)

    if not joint:
        if fixed_edges is None:

            def _hist(blk, mn_blk, mx_blk):
                rows, blk_shape = _rows_of(blk)
                mnf = np.asarray(mn_blk).reshape(-1)
                mxf = np.asarray(mx_blk).reshape(-1)
                nb = blk_shape[:n_noncore]
                if rows.shape[0] >= _VEC_ROW_THRESHOLD:
                    lo_eff, hi_eff = _effective_edges(mnf, mxf)
                    return _hist_rows_vec(rows, lo_eff, hi_eff, bins).reshape(*nb, *([1] * n_core), bins)
                out = np.zeros((rows.shape[0], bins))
                for i, row in enumerate(rows):
                    v = row[~np.isnan(row)]
                    if v.size:
                        out[i] = np.histogram(v, bins=bins, range=(float(mnf[i]), float(mxf[i])))[0]
                return out.reshape(*nb, *([1] * n_core), bins)

            counts_o = _finish(
                o_t.data.map_blocks(
                    _hist,
                    *edge_args_obs,
                    dtype=float,
                    new_axis=[len(order)],
                    chunks=_singleton_chunks(o_t) + ((bins,),),
                ),
                ["bin"],
            )
            counts_m = _finish(
                m_t.data.map_blocks(
                    _hist,
                    *edge_args_mod,
                    dtype=float,
                    new_axis=[len(order)],
                    chunks=_singleton_chunks(m_t) + ((bins,),),
                ),
                ["bin"],
            )
        else:

            def _hist_e(blk):
                rows, blk_shape = _rows_of(blk)
                nb = blk_shape[:n_noncore]
                if rows.shape[0] >= _VEC_ROW_THRESHOLD:
                    lo = np.full(rows.shape[0], float(fixed_edges[0]))
                    hi = np.full(rows.shape[0], float(fixed_edges[-1]))
                    return _hist_rows_vec(rows, lo, hi, bins).reshape(*nb, *([1] * n_core), bins)
                out = np.zeros((rows.shape[0], bins))
                for i, row in enumerate(rows):
                    v = row[~np.isnan(row)]
                    if v.size:
                        out[i] = np.histogram(v, bins=fixed_edges)[0]
                return out.reshape(*nb, *([1] * n_core), bins)

            counts_o = _finish(
                o_t.data.map_blocks(
                    _hist_e, dtype=float, new_axis=[len(order)], chunks=_singleton_chunks(o_t) + ((bins,),)
                ),
                ["bin"],
            )
            counts_m = _finish(
                m_t.data.map_blocks(
                    _hist_e, dtype=float, new_axis=[len(order)], chunks=_singleton_chunks(m_t) + ((bins,),)
                ),
                ["bin"],
            )
        return counts_o, counts_m, width

    # Joint (2D) histograms for mutual information. Both inputs must share
    # block structure along every axis for blockwise alignment.
    if tuple(m_t.chunksizes[d] for d in order) != tuple(o_t.chunksizes[d] for d in order):
        m_t = m_t.chunk({d: o_t.chunksizes[d] for d in order})
    if fixed_edges is None:

        def _hist2(o_blk, m_blk, mn_blk, mx_blk):
            orows, blk_shape = _rows_of(o_blk)
            mrows, _ = _rows_of(m_blk)
            mnf = np.asarray(mn_blk).reshape(-1)
            mxf = np.asarray(mx_blk).reshape(-1)
            nb = blk_shape[:n_noncore]
            if orows.shape[0] >= _VEC_ROW_THRESHOLD:
                lo_eff, hi_eff = _effective_edges(mnf, mxf)
                return _hist2_rows_vec(orows, mrows, lo_eff, hi_eff, lo_eff, hi_eff, bins).reshape(
                    *nb, *([1] * n_core), bins, bins
                )
            out = np.zeros((orows.shape[0], bins, bins))
            for i in range(orows.shape[0]):
                valid = ~np.isnan(orows[i]) & ~np.isnan(mrows[i])
                if valid.any():
                    out[i] = np.histogram2d(
                        orows[i][valid],
                        mrows[i][valid],
                        bins=bins,
                        range=[[float(mnf[i]), float(mxf[i])], [float(mnf[i]), float(mxf[i])]],
                    )[0]
            return out.reshape(*nb, *([1] * n_core), bins, bins)

        joint_da = o_t.data.map_blocks(
            _hist2,
            m_t.data,
            *edge_args_obs,
            dtype=float,
            new_axis=[len(order), len(order) + 1],
            chunks=_singleton_chunks(o_t) + ((bins,), (bins,)),
        )
    else:
        edges_o, edges_m = fixed_edges  # type: ignore[misc]

        def _hist2_e(o_blk, m_blk):
            orows, blk_shape = _rows_of(o_blk)
            mrows, _ = _rows_of(m_blk)
            nb = blk_shape[:n_noncore]
            if orows.shape[0] >= _VEC_ROW_THRESHOLD:
                lo_o = np.full(orows.shape[0], float(edges_o[0]))
                hi_o = np.full(orows.shape[0], float(edges_o[-1]))
                lo_m = np.full(orows.shape[0], float(edges_m[0]))
                hi_m = np.full(orows.shape[0], float(edges_m[-1]))
                return _hist2_rows_vec(orows, mrows, lo_o, hi_o, lo_m, hi_m, bins).reshape(
                    *nb, *([1] * n_core), bins, bins
                )
            out = np.zeros((orows.shape[0], bins, bins))
            for i in range(orows.shape[0]):
                valid = ~np.isnan(orows[i]) & ~np.isnan(mrows[i])
                if valid.any():
                    out[i] = np.histogram2d(orows[i][valid], mrows[i][valid], bins=[edges_o, edges_m])[0]
            return out.reshape(*nb, *([1] * n_core), bins, bins)

        joint_da = o_t.data.map_blocks(
            _hist2_e,
            m_t.data,
            dtype=float,
            new_axis=[len(order), len(order) + 1],
            chunks=_singleton_chunks(o_t) + ((bins,), (bins,)),
        )
    return (_finish(joint_da, ["bin_obs", "bin_mod"]),)


def _density(counts, width, bins: int):
    """Legacy-equivalent histogram density and per-slice valid totals."""
    tot = counts.sum("bin")
    if isinstance(width, xr.DataArray):
        # Degenerate (constant) slices: numpy expands the range to width 1,
        # i.e. a bin width of 1/bins; mirror that to match legacy semantics.
        width_safe = xr.where(width > 0, width, 1.0 / bins)
    else:
        width_safe = width if width > 0 else 1.0 / bins
    tot_safe = xr.where(tot > 0, tot, 1.0)
    return counts / (tot_safe * width_safe), tot


def _entropy_sum(p, q):
    """scipy.stats.entropy(pk=p, qk=q) summed over the "bin" dimension."""
    q_safe = xr.where(q > 0, q, 1.0)
    p_safe = xr.where(p > 0, p, 1.0)
    return xr.where(p > 0, p_safe * np.log(p_safe / q_safe), 0.0).sum("bin")


def _paired_axis_reduce(o_arr: np.ndarray, m_arr: np.ndarray, axis, func) -> np.ndarray:
    """Apply ``func(a_slice, b_slice)`` along ``axis`` over paired arrays.

    ``np.apply_along_axis`` does not slice auxiliary arrays as expected for
    two-array reductions and ``np.rollaxis`` mishandles the destination
    argument here, so move the reduction axis last and loop over slices.
    """
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    axes = tuple(int(a) % o_arr.ndim for a in axes)
    dest = list(range(-len(axes), 0))
    o_moved = np.moveaxis(o_arr, axes, dest)
    m_moved = np.moveaxis(m_arr, axes, dest)
    out_shape = o_moved.shape[: -len(axes)] if axes else o_moved.shape
    core_size = int(np.prod(o_moved.shape[-len(axes) :], dtype=int)) if axes else 1
    o_flat = o_moved.reshape(-1, core_size)
    m_flat = m_moved.reshape(-1, core_size)
    out = np.array([func(a, b) for a, b in zip(o_flat, m_flat)])
    return out.reshape(out_shape)


def WassersteinDistance(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Compute the Wasserstein distance (Earth Mover's Distance) (Aero Protocol).

    Typical Use Cases
    -----------------
    - Measuring the "work" required to transform the model's distribution into the observed distribution.
    - Evaluating how well the model captures the overall probability density function.
    - Highly robust against outliers and excellent for evaluating climatological distributions.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the distance (xarray only).
        If None, reduces over all dimensions.
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the distance (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The Wasserstein distance.

    Notes
    -----
    Scaling: Wasserstein distance needs the full sample per slice, so the
    reduction dimension is computed as a single chunk per slice (with a
    warning if that task would exceed ~256 MiB). Other dimensions remain
    parallel.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.random.normal(0, 1, 100)
    >>> mod = np.random.normal(0.5, 1, 100)
    >>> WassersteinDistance(obs, mod)
    0.5
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _wasserstein_numpy(o: np.ndarray, m: np.ndarray) -> float:
        # Filter NaNs for valid comparison
        o_flat = o.flatten()
        m_flat = m.flatten()
        o_valid = o_flat[~np.isnan(o_flat)]
        m_valid = m_flat[~np.isnan(m_flat)]
        if o_valid.size == 0 or m_valid.size == 0:
            return np.nan
        return float(wasserstein_distance(o_valid, m_valid))

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        # Ensure core dimensions are single-chunked for apply_ufunc
        obs = ensure_single_chunk(obs, core_dims)
        mod = ensure_single_chunk(mod, core_dims)
        from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

        if has_rust_core():
            is_d = _is_dask_backed(obs) or _is_dask_backed(mod)

            def _rust_dist(ob, mb):
                c_s = ob.shape[-len(core_dims) :] if core_dims else (1,)
                o_s = ob.shape[: -len(core_dims)] if core_dims else ()
                no = int(np.prod(o_s, dtype=int)) if o_s else 1
                nc = int(np.prod(c_s, dtype=int)) if core_dims else 1
                o2 = np.ascontiguousarray(ob, dtype=np.float64).reshape(no, nc)
                m2 = np.ascontiguousarray(mb, dtype=np.float64).reshape(no, nc)
                par = allow_rayon_in_task(is_d)
                r = rust_core.cdf_distance_f64(o2, m2, False, par)
                return r.reshape(o_s) if o_s else np.asarray(r[0])

            res = xr.apply_ufunc(
                _rust_dist,
                obs,
                mod,
                input_core_dims=[core_dims, core_dims],
                output_core_dims=[[]],
                dask="parallelized",
                output_dtypes=[float],
            )
            return _update_history(res, "Wasserstein Distance")

        res = xr.apply_ufunc(
            _wasserstein_numpy,
            obs,
            mod,
            input_core_dims=[core_dims, core_dims],
            output_core_dims=[[]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, "Wasserstein Distance")

    # NumPy path
    o_arr = np.asarray(obs)
    m_arr = np.asarray(mod)

    if axis is None:
        return _wasserstein_numpy(o_arr.flatten(), m_arr.flatten())

    # For multi-dimensional numpy with axis, use apply_along_axis
    res = _paired_axis_reduce(o_arr, m_arr, axis, _wasserstein_numpy)
    return res.item() if np.ndim(res) == 0 else res


def KLDivergence(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    bins: int = 100,
    bin_range: Optional[tuple] = None,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Compute the Kullback-Leibler (KL) Divergence (Aero Protocol).

    Typical Use Cases
    -----------------
    - Measuring how much information is lost when the model's distribution is used
      to approximate the observed distribution.
    - Quantifying the difference between two probability distributions.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values (Reference distribution).
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values (Approximating distribution).

    bins : int, optional
        Number of bins for estimating the PDF, by default 100.
    bin_range : tuple, optional
        The lower and upper range of the bins. If None, uses the min/max of the data.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the divergence (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the divergence (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The KL divergence.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.random.normal(0, 1, 1000)
    >>> mod = np.random.normal(0.1, 1.1, 1000)
    >>> KLDivergence(obs, mod)
    0.01

    Notes
    -----
    A small constant (epsilon) is added to the PDFs to avoid division by zero or log(0).

    Scaling: when both inputs are Dask-backed, per-chunk histograms are
    summed over the reduction dimension, so tasks stay bounded by the input
    chunk size; otherwise the metric falls back to one chunk per slice.
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _kl_numpy(o: np.ndarray, m: np.ndarray, bins: int, r_val: Optional[tuple]) -> float:
        o_flat = o.flatten()
        m_flat = m.flatten()
        o_valid = o_flat[~np.isnan(o_flat)]
        m_valid = m_flat[~np.isnan(m_flat)]
        if o_valid.size == 0 or m_valid.size == 0:
            return np.nan

        if r_val is None:
            r_val = (min(o_valid.min(), m_valid.min()), max(o_valid.max(), m_valid.max()))

        # Estimate PDFs
        p_o, _ = np.histogram(o_valid, bins=bins, range=r_val, density=True)
        p_m, _ = np.histogram(m_valid, bins=bins, range=r_val, density=True)

        # Add epsilon to avoid zeros
        eps = 1e-10
        p_o = p_o + eps
        p_m = p_m + eps

        # Normalize
        p_o /= p_o.sum()
        p_m /= p_m.sum()

        return float(entropy(p_o, p_m))

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        if _is_dask_backed(obs) or _is_dask_backed(mod):
            counts_o, counts_m, width = _chunked_histograms(obs, mod, core_dims, bins, bin_range)
            dens_o, tot_o = _density(counts_o, width, bins)
            dens_m, tot_m = _density(counts_m, width, bins)
            p_o = dens_o + 1e-10
            p_o = p_o / p_o.sum("bin")
            p_m = dens_m + 1e-10
            p_m = p_m / p_m.sum("bin")
            kl = (p_o * np.log(p_o / p_m)).sum("bin")
            res = xr.where((tot_o > 0) & (tot_m > 0), kl, np.nan)
            return _update_history(res, "KL Divergence")

        obs = ensure_single_chunk(obs, core_dims)
        mod = ensure_single_chunk(mod, core_dims)

        res = xr.apply_ufunc(
            _kl_numpy,
            obs,
            mod,
            input_core_dims=[core_dims, core_dims],
            output_core_dims=[[]],
            kwargs={"bins": bins, "r_val": bin_range},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, "KL Divergence")

    # NumPy path
    o_arr = np.asarray(obs)
    m_arr = np.asarray(mod)

    if axis is None:
        return _kl_numpy(o_arr, m_arr, bins, bin_range)

    # For multi-dimensional numpy with axis, use manual iteration for correct pairing
    # Standard library pattern for 2-array axis reduction:
    def _wrapper(o_slice, m_slice):
        return _kl_numpy(o_slice, m_slice, bins, bin_range)

    _res = _paired_axis_reduce(o_arr, m_arr, axis, _wrapper)
    return _res.item() if np.ndim(_res) == 0 else _res


def JensenShannonDivergence(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    bins: int = 100,
    bin_range: Optional[tuple] = None,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Compute the Jensen-Shannon (JS) Divergence (Aero Protocol).

    The JS divergence is a symmetric and smoothed version of the KL divergence.
    It is always finite and bounded between 0 and 1 (when using base 2).

    Typical Use Cases
    -----------------
    - Measuring similarity between two probability distributions.
    - Symmetric alternative to KL Divergence.
    - Comparing model and observation PDFs in a stable way.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    bins : int, optional
        Number of bins for estimating the PDF, by default 100.
    bin_range : tuple, optional
        The lower and upper range of the bins. If None, uses the min/max of the data.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the divergence (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the divergence (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The JS divergence.

    Notes
    -----
    Scaling: when both inputs are Dask-backed, per-chunk histograms are
    summed over the reduction dimension, so tasks stay bounded by the input
    chunk size; otherwise the metric falls back to one chunk per slice.
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _js_numpy(o: np.ndarray, m: np.ndarray, bins: int, r_val: Optional[tuple]) -> float:
        o_flat = o.flatten()
        m_flat = m.flatten()
        o_valid = o_flat[~np.isnan(o_flat)]
        m_valid = m_flat[~np.isnan(m_flat)]
        if o_valid.size == 0 or m_valid.size == 0:
            return np.nan

        if r_val is None:
            r_val = (min(o_valid.min(), m_valid.min()), max(o_valid.max(), m_valid.max()))

        # Estimate PDFs
        p_o, _ = np.histogram(o_valid, bins=bins, range=r_val, density=True)
        p_m, _ = np.histogram(m_valid, bins=bins, range=r_val, density=True)

        # Normalize
        p_o /= p_o.sum() + 1e-10
        p_m /= p_m.sum() + 1e-10

        # M = 0.5 * (P + Q)
        m_pdf = 0.5 * (p_o + p_m)

        # JSD(P||Q) = 0.5 * KLD(P||M) + 0.5 * KLD(Q||M)
        jsd = 0.5 * entropy(p_o, m_pdf) + 0.5 * entropy(p_m, m_pdf)
        return float(jsd)

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        if _is_dask_backed(obs) or _is_dask_backed(mod):
            counts_o, counts_m, width = _chunked_histograms(obs, mod, core_dims, bins, bin_range)
            dens_o, tot_o = _density(counts_o, width, bins)
            dens_m, tot_m = _density(counts_m, width, bins)
            p_o = dens_o / (dens_o.sum("bin") + 1e-10)
            p_m = dens_m / (dens_m.sum("bin") + 1e-10)
            m_pdf = 0.5 * (p_o + p_m)
            jsd = 0.5 * _entropy_sum(p_o, m_pdf) + 0.5 * _entropy_sum(p_m, m_pdf)
            res = xr.where((tot_o > 0) & (tot_m > 0), jsd, np.nan)
            return _update_history(res, "Jensen-Shannon Divergence")

        obs = ensure_single_chunk(obs, core_dims)
        mod = ensure_single_chunk(mod, core_dims)

        res = xr.apply_ufunc(
            _js_numpy,
            obs,
            mod,
            input_core_dims=[core_dims, core_dims],
            output_core_dims=[[]],
            kwargs={"bins": bins, "r_val": bin_range},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, "Jensen-Shannon Divergence")

    # NumPy path
    o_arr = np.asarray(obs)
    m_arr = np.asarray(mod)

    if axis is None:
        return _js_numpy(o_arr, m_arr, bins, bin_range)

    def _wrapper(o_slice, m_slice):
        return _js_numpy(o_slice, m_slice, bins, bin_range)

    _res = _paired_axis_reduce(o_arr, m_arr, axis, _wrapper)
    return _res.item() if np.ndim(_res) == 0 else _res


def EnergyDistance(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Compute the Energy distance between two distributions (Aero Protocol).

    Energy distance is a metric between probability distributions that characterizes
    equality of distributions.

    Typical Use Cases

    -----------------
    - Measuring distance between two multi-dimensional distributions.
    - Robust alternative to Wasserstein distance.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the distance (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the distance (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The Energy distance.

    Notes
    -----
    Scaling: needs the full sample per slice, so the reduction dimension is
    computed as a single chunk per slice (with a warning if the estimated
    per-input slice would exceed ~256 MiB). Other dimensions remain parallel.
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _energy_numpy(o: np.ndarray, m: np.ndarray) -> float:
        o_flat = o.flatten()
        m_flat = m.flatten()
        o_valid = o_flat[~np.isnan(o_flat)]
        m_valid = m_flat[~np.isnan(m_flat)]
        if o_valid.size == 0 or m_valid.size == 0:
            return np.nan
        return float(energy_distance(o_valid, m_valid))

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        obs = ensure_single_chunk(obs, core_dims)
        mod = ensure_single_chunk(mod, core_dims)
        from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

        if has_rust_core():
            is_d = _is_dask_backed(obs) or _is_dask_backed(mod)

            def _rust_dist(ob, mb):
                c_s = ob.shape[-len(core_dims) :] if core_dims else (1,)
                o_s = ob.shape[: -len(core_dims)] if core_dims else ()
                no = int(np.prod(o_s, dtype=int)) if o_s else 1
                nc = int(np.prod(c_s, dtype=int)) if core_dims else 1
                o2 = np.ascontiguousarray(ob, dtype=np.float64).reshape(no, nc)
                m2 = np.ascontiguousarray(mb, dtype=np.float64).reshape(no, nc)
                par = allow_rayon_in_task(is_d)
                r = rust_core.cdf_distance_f64(o2, m2, True, par)
                return r.reshape(o_s) if o_s else np.asarray(r[0])

            res = xr.apply_ufunc(
                _rust_dist,
                obs,
                mod,
                input_core_dims=[core_dims, core_dims],
                output_core_dims=[[]],
                dask="parallelized",
                output_dtypes=[float],
            )
            return _update_history(res, "Energy Distance")

        res = xr.apply_ufunc(
            _energy_numpy,
            obs,
            mod,
            input_core_dims=[core_dims, core_dims],
            output_core_dims=[[]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, "Energy Distance")

    # NumPy path
    o_arr = np.asarray(obs)
    m_arr = np.asarray(mod)

    if axis is None:
        return _energy_numpy(o_arr, m_arr)

    def _wrapper(o_slice, m_slice):
        return _energy_numpy(o_slice, m_slice)

    _res = _paired_axis_reduce(o_arr, m_arr, axis, _wrapper)
    return _res.item() if np.ndim(_res) == 0 else _res


def SinkhornDistance(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    epsilon: float = 0.1,
    max_iter: int = 100,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Compute a differentiable approximation of the Earth Mover's Distance (Sinkhorn Distance).

    Uses the Sinkhorn-Knopp algorithm to solve the entropic regularized optimal
    transport problem.

    Typical Use Cases
    -----------------
    - Differentiable alternative to Wasserstein distance for machine learning.
    - Efficient approximation of EMD for large datasets.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    epsilon : float, optional
        Entropy regularization parameter, by default 0.1.
    max_iter : int, optional
        Maximum number of Sinkhorn iterations, by default 100.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the distance (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the distance (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The Sinkhorn distance.

    Notes
    -----
    Scaling: needs the full sample per slice (plus an n×m cost matrix), so
    the reduction dimension is computed as a single chunk per slice (with a
    warning if the estimated per-input slice would exceed ~256 MiB; total
    task memory also includes the cost matrix). Other dimensions remain
    parallel.
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _sinkhorn_numpy(o: np.ndarray, m: np.ndarray, eps: float, n_iter: int) -> float:
        o_flat = o.flatten()
        m_flat = m.flatten()
        o_valid = o_flat[~np.isnan(o_flat)]
        m_valid = m_flat[~np.isnan(m_flat)]
        if o_valid.size == 0 or m_valid.size == 0:
            return np.nan

        # Normalize to probability distributions
        p = np.ones(o_valid.size) / o_valid.size
        q = np.ones(m_valid.size) / m_valid.size

        # Cost matrix (Squared Euclidean distance)
        # For 1D data, we use the values themselves
        C = (o_valid[:, None] - m_valid[None, :]) ** 2

        # Gibbs kernel
        K = np.exp(-C / eps)

        # Sinkhorn iterations
        u = np.ones(o_valid.size) / o_valid.size
        for _ in range(n_iter):
            v = q / (K.T @ u + 1e-10)
            u = p / (K @ v + 1e-10)

        # Transport plan
        P = u[:, None] * K * v[None, :]
        return float(np.sum(P * C))

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        obs = ensure_single_chunk(obs, core_dims)
        mod = ensure_single_chunk(mod, core_dims)
        from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

        if has_rust_core():
            is_d = _is_dask_backed(obs) or _is_dask_backed(mod)

            def _rust_dist(ob, mb):
                c_s = ob.shape[-len(core_dims) :] if core_dims else (1,)
                o_s = ob.shape[: -len(core_dims)] if core_dims else ()
                no = int(np.prod(o_s, dtype=int)) if o_s else 1
                nc = int(np.prod(c_s, dtype=int)) if core_dims else 1
                o2 = np.ascontiguousarray(ob, dtype=np.float64).reshape(no, nc)
                m2 = np.ascontiguousarray(mb, dtype=np.float64).reshape(no, nc)
                par = allow_rayon_in_task(is_d)
                r = rust_core.sinkhorn_f64(o2, m2, float(epsilon), int(max_iter), par)
                return r.reshape(o_s) if o_s else np.asarray(r[0])

            res = xr.apply_ufunc(
                _rust_dist,
                obs,
                mod,
                input_core_dims=[core_dims, core_dims],
                output_core_dims=[[]],
                dask="parallelized",
                output_dtypes=[float],
            )
            return _update_history(res, "Sinkhorn Distance")

        res = xr.apply_ufunc(
            _sinkhorn_numpy,
            obs,
            mod,
            input_core_dims=[core_dims, core_dims],
            output_core_dims=[[]],
            kwargs={"eps": epsilon, "n_iter": max_iter},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, "Sinkhorn Distance")

    # NumPy path
    o_arr = np.asarray(obs)
    m_arr = np.asarray(mod)

    if axis is None:
        return _sinkhorn_numpy(o_arr, m_arr, epsilon, max_iter)

    def _wrapper(o_slice, m_slice):
        return _sinkhorn_numpy(o_slice, m_slice, epsilon, max_iter)

    _res = _paired_axis_reduce(o_arr, m_arr, axis, _wrapper)
    return _res.item() if np.ndim(_res) == 0 else _res


def MutualInformation(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    bins: int = 30,
    bin_range: Optional[tuple] = None,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Compute the Mutual Information (MI) (Aero Protocol).


    Mutual Information quantifies the amount of information obtained about one
    variable through observing the other. Unlike Pearson correlation, it captures
    non-linear dependencies.

    Typical Use Cases
    -----------------
    - Quantifying non-linear relationships in Earth System Science (e.g., aerosol-cloud).
    - Evaluating how much information the model shares with observations.
    - Robust alternative to correlation for non-Gaussian distributions.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    bins : int, optional
        Number of bins for estimating the joint PDF, by default 30.
    bin_range : tuple, optional
        The lower and upper range of the bins for both variables.
        If None, uses the min/max of the data.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the MI (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the MI (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The Mutual Information (in nats).

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.random.normal(0, 1, 1000)
    >>> mod = obs + np.random.normal(0, 0.1, 1000)
    >>> MutualInformation(obs, mod)
    1.5

    Notes
    -----
    The calculation uses a binned joint-histogram approach.

    Scaling: when both inputs are Dask-backed, per-chunk joint histograms
    are summed over the reduction dimension, so tasks stay bounded by the
    input chunk size; otherwise the metric falls back to one chunk per slice.
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _mi_numpy(o: np.ndarray, m: np.ndarray, bins: int, r_val: Optional[tuple]) -> float:
        o_flat = o.flatten()
        m_flat = m.flatten()
        mask = ~np.isnan(o_flat) & ~np.isnan(m_flat)
        o_valid = o_flat[mask]
        m_valid = m_flat[mask]
        if o_valid.size == 0:
            return np.nan

        if r_val is None:
            # Common range for both to maintain symmetry
            vmin = min(o_valid.min(), m_valid.min())
            vmax = max(o_valid.max(), m_valid.max())
            r_val = [[vmin, vmax], [vmin, vmax]]
        else:
            # If a single tuple is provided, use it for both
            r_val = [r_val, r_val]

        c_xy, _, _ = np.histogram2d(o_valid, m_valid, bins=bins, range=r_val)
        p_xy = c_xy / np.sum(c_xy)

        p_x = np.sum(p_xy, axis=1)
        p_y = np.sum(p_xy, axis=0)

        # MI = sum(p(x,y) * log(p(x,y) / (p(x)p(y))))
        # Avoid log(0) using a mask
        px_py = p_x[:, None] * p_y[None, :]
        nonzero = (p_xy > 0) & (px_py > 0)

        mi = np.sum(p_xy[nonzero] * np.log(p_xy[nonzero] / px_py[nonzero]))
        return float(mi)

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        if _is_dask_backed(obs) or _is_dask_backed(mod):
            (joint_counts,) = _chunked_histograms(obs, mod, core_dims, bins, bin_range, joint=True, paired_range=True)
            tot = joint_counts.sum(("bin_obs", "bin_mod"))
            tot_safe = xr.where(tot > 0, tot, 1.0)
            p_xy = joint_counts / tot_safe
            p_x = p_xy.sum("bin_mod")
            p_y = p_xy.sum("bin_obs")
            indep = p_x * p_y
            indep_safe = xr.where(indep > 0, indep, 1.0)
            pxy_safe = xr.where(p_xy > 0, p_xy, 1.0)
            terms = xr.where(p_xy > 0, p_xy * np.log(pxy_safe / indep_safe), 0.0)
            mi = terms.sum(("bin_obs", "bin_mod"))
            res = xr.where(tot > 0, mi, np.nan)
            return _update_history(res, "Mutual Information")

        obs = ensure_single_chunk(obs, core_dims)
        mod = ensure_single_chunk(mod, core_dims)

        res = xr.apply_ufunc(
            _mi_numpy,
            obs,
            mod,
            input_core_dims=[core_dims, core_dims],
            output_core_dims=[[]],
            kwargs={"bins": bins, "r_val": bin_range},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, "Mutual Information")

    # NumPy path
    o_arr = np.asarray(obs)
    m_arr = np.asarray(mod)

    if axis is None:
        return _mi_numpy(o_arr, m_arr, bins, bin_range)

    # For multi-dimensional numpy with axis, use manual iteration for correct pairing
    def _wrapper(o_slice, m_slice):
        return _mi_numpy(o_slice, m_slice, bins, bin_range)

    _res = _paired_axis_reduce(o_arr, m_arr, axis, _wrapper)
    return _res.item() if np.ndim(_res) == 0 else _res


def quantile_bias(obs: xr.DataArray, mod: xr.DataArray, *, q=0.5, dim=None) -> xr.DataArray:
    """Subtract observation quantiles from forecast quantiles on matched samples.

    Exact quantiles require rechunking the reduced dimensions for Dask inputs.
    """
    from .utils_stats import _finite_pairs

    dims = _resolve_axis_to_dim(obs, dim)
    obs, mod = _finite_pairs(obs, mod)
    obs = ensure_single_chunk(obs, dims)
    mod = ensure_single_chunk(mod, dims)
    result = mod.quantile(q, dim=dims, skipna=True) - obs.quantile(q, dim=dims, skipna=True)
    return _update_history(result, "Quantile bias")


def streaming_quantile_metric(
    obs: xr.DataArray,
    mod: xr.DataArray,
    *,
    q: float | list[float] = 0.5,
    mode: int = 0,
    dim=None,
    label: str = "Streaming DDSketch Quantile",
) -> xr.DataArray:
    """Estimate nearest-rank quantiles for magnitudes up to 1e9.

    The sketch uses 0.5% relative accuracy and rounds magnitudes below 1e-9 to zero.
    """
    from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

    native = has_rust_core()
    half_bins = 4146
    gamma = (1 + 0.005) / (1 - 0.005)
    if mode not in range(5):
        raise ValueError("Quantile mode must be between 0 and 4.")

    def map_sketch(ob, mb, parallel):
        if native:
            return rust_core.ddsketch_map_f64(ob, mb, mode, parallel)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            delta = mb - ob
            values = (delta, abs(delta), delta / ob, abs(delta) / ob, ob)[mode]
        valid = np.isfinite(ob)
        if mode != 4:
            valid &= np.isfinite(mb)
        if mode in (2, 3):
            valid &= ob != 0
        output = np.zeros((values.shape[0], 2 * half_bins + 1))
        for row, (samples, mask) in enumerate(zip(values, valid, strict=True)):
            samples = samples[mask]
            magnitude = abs(samples)
            if np.any(magnitude > 1e9):
                raise ValueError("Streaming quantile magnitude exceeds 1e9.")
            nonzero = magnitude >= 1e-9
            keys = np.ceil(np.log(magnitude[nonzero] / 1e-9) / np.log(gamma)).astype(int)
            keys = half_bins + np.sign(samples[nonzero]).astype(int) * (1 + keys)
            output[row] = np.bincount(keys, minlength=2 * half_bins + 1)
            output[row, half_bins] = np.count_nonzero(~nonzero)
        return output

    def finish_sketch(sketch, quantiles):
        if native:
            return rust_core.ddsketch_quantiles(sketch, quantiles)
        result = np.full((sketch.shape[0], quantiles.size), np.nan)
        for row, counts in enumerate(sketch):
            cumulative = np.cumsum(counts)
            if cumulative[-1] > 0:
                locations = np.searchsorted(cumulative, np.maximum(1, quantiles * cumulative[-1]))
                signed = locations - half_bins
                result[row] = np.sign(signed) * 1e-9 * gamma ** (abs(signed) - 1) * 2 / (1 + gamma)
        return result

    obs, mod = xr.align(obs, mod, join="inner", copy=False)
    obs, mod = xr.broadcast(obs, mod)
    rdim = _resolve_axis_to_dim(obs, dim)
    core_dims = list(obs.dims) if rdim is None else ([rdim] if isinstance(rdim, str) else list(rdim))
    noncore = [d for d in obs.dims if d not in core_dims]
    order = [*noncore, *core_dims]
    o_t, m_t = obs.transpose(*order), mod.transpose(*order)
    n_non, n_core = len(noncore), len(core_dims)
    n_sk = rust_core.ddsketch_num_slots() if native else 2 * half_bins + 1
    q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64)).reshape(-1)
    if not np.all((q_arr >= 0) & (q_arr <= 1)):
        raise ValueError("Quantiles must be in [0, 1].")
    scalar_q = np.isscalar(q)
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}

    if _is_dask_backed(o_t) or _is_dask_backed(m_t):
        import dask.array as da

        o_t, m_t = _align_mixed_pair(o_t, m_t)
        d_ind = tuple(range(n_non + n_core))

        c_ind = tuple(range(n_non, n_non + n_core))

        def _sk_map(ob, mb):
            nb_s = ob.shape[:n_non]
            no = int(np.prod(nb_s, dtype=int)) if n_non else 1
            nc = int(np.prod(ob.shape[n_non:], dtype=int)) if n_core else 1
            sk = map_sketch(
                np.ascontiguousarray(ob, dtype=np.float64).reshape(no, nc),
                np.ascontiguousarray(mb, dtype=np.float64).reshape(no, nc),
                allow_rayon_in_task(True),
            )
            return sk.reshape(*nb_s, *([1] * n_core), n_sk)

        sk_sum = da.blockwise(
            _sk_map,
            (*d_ind, n_non + n_core),
            o_t.data,
            d_ind,
            m_t.data,
            d_ind,
            adjust_chunks={ax: 1 for ax in c_ind},
            new_axes={n_non + n_core: n_sk},
            align_arrays=True,
            concatenate=True,
            dtype=np.float64,
            meta=np.empty(0, dtype=np.float64),
        ).sum(axis=c_ind)

        def _sk_fin(skb):
            nb_s = skb.shape[:-1]
            no = int(np.prod(nb_s, dtype=int)) if nb_s else 1
            qv = finish_sketch(np.ascontiguousarray(skb, dtype=np.float64).reshape(no, n_sk), q_arr)
            return qv.reshape(nb_s) if scalar_q else qv.reshape(*nb_s, q_arr.size)

        non_ind = tuple(range(n_non))
        out_ind = non_ind if scalar_q else (*non_ind, n_non)
        new_ax = {} if scalar_q else {n_non: q_arr.size}
        res_da = da.blockwise(
            _sk_fin,
            out_ind,
            sk_sum,
            (*non_ind, n_non + 1),
            new_axes=new_ax,
            concatenate=True,
            dtype=np.float64,
            meta=np.empty(0, dtype=np.float64),
        )
        out_dims = noncore if scalar_q else [*noncore, "quantile"]
        if not scalar_q:
            coords = {**coords, "quantile": q_arr}
        return _update_history(xr.DataArray(res_da, dims=out_dims, coords=coords), label)

    nb_s = tuple(o_t.sizes[d] for d in noncore)
    no = int(np.prod(nb_s, dtype=int)) if n_non else 1
    nc = int(np.prod([o_t.sizes[d] for d in core_dims], dtype=int)) if n_core else 1
    sk = map_sketch(
        np.ascontiguousarray(o_t.values, dtype=np.float64).reshape(no, nc),
        np.ascontiguousarray(m_t.values, dtype=np.float64).reshape(no, nc),
        True,
    )
    qv = finish_sketch(sk, q_arr)
    if scalar_q:
        return _update_history(xr.DataArray(qv.reshape(nb_s), dims=noncore, coords=coords), label)
    return _update_history(
        xr.DataArray(qv.reshape(*nb_s, q_arr.size), dims=[*noncore, "quantile"], coords={**coords, "quantile": q_arr}),
        label,
    )
