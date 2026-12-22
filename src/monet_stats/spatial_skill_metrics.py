"""
Spatial Skill Metrics for Model Evaluation (Aero Protocol Compliant)
"""

from typing import Iterable, Optional, Union

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

from .utils_stats import _align_mixed_pair, _is_dask_backed, _resolve_axis_to_dim, _update_history


def _uniform_filter(data: np.ndarray, window_size: int) -> np.ndarray:
    """Apply a uniform filter to the data.

    Parameters
    ----------
    data : np.ndarray
        The input data array.
    window_size : int
        The size of the filter window.

    Returns
    -------
    np.ndarray
        The filtered data.
    """
    return uniform_filter(data.astype(float), size=window_size)


def _window_fractions(obs, mod, dims, size, threshold, boundary, min_coverage):
    if boundary not in ("valid", "periodic"):
        raise ValueError("boundary must be 'valid' or 'periodic'.")
    if size < 1 or not 0 < min_coverage <= 1:
        raise ValueError("Require a positive window size and 0 < min_coverage <= 1.")
    if not dims or len(set(dims)) != len(dims):
        raise ValueError("Supply distinct spatial dimensions.")
    obs, mod = xr.align(obs, mod, join="inner", copy=False)
    valid = np.isfinite(obs) & np.isfinite(mod)
    if threshold is None:
        threshold = obs.where(valid).mean(dims)
    event_obs = (obs >= threshold) & valid
    event_mod = (mod >= threshold) & valid
    fields = xr.Dataset({"obs": event_obs, "mod": event_mod, "valid": valid})
    left = size // 2
    right = size - 1 - left
    if boundary == "periodic":
        longitude = dims[-1]
        fields = fields.pad({longitude: (left, right)}, mode="wrap")
    windows = dict.fromkeys(dims, size)
    totals = fields.rolling(windows, center=True).sum()
    if boundary == "periodic":
        totals = totals.isel({longitude: slice(left, left + obs.sizes[longitude])})
    denominator = totals.valid.where(totals.valid >= min_coverage * size ** len(dims))
    return totals.obs / denominator, totals.mod / denominator


def _fss_partials(obs_frac, mod_frac, dims):
    """One-pass FSS partials [n_both, Σdiff², n_o, Σof², n_m, Σmf², Σ(of²+mf²)]."""
    dims_list = [dims] if isinstance(dims, str) else list(dims)
    noncore = [d for d in obs_frac.dims if d not in dims_list]
    if mod_frac.dims != obs_frac.dims:
        mod_frac = mod_frac.transpose(*obs_frac.dims)
    order = [*noncore, *dims_list]
    o_t = obs_frac.transpose(*order)
    m_t = mod_frac.transpose(*order)
    n_non = len(noncore)
    core_axes = tuple(range(n_non, n_non + len(dims_list)))
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
    out_chunks = tuple((1,) * len(o_t.chunksizes[d]) if d in dims_list else tuple(o_t.chunksizes[d]) for d in order) + (
        (7,),
    )

    def _p(o_blk, m_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        vo = ~np.isnan(o)
        vm = ~np.isnan(m)
        both = vo & vm
        diff2 = np.where(both, (o - m) ** 2, 0.0)
        return np.stack(
            [
                both.sum(axis=core_axes, keepdims=True).astype(float),
                diff2.sum(axis=core_axes, keepdims=True),
                vo.sum(axis=core_axes, keepdims=True).astype(float),
                np.where(vo, o * o, 0.0).sum(axis=core_axes, keepdims=True),
                vm.sum(axis=core_axes, keepdims=True).astype(float),
                np.where(vm, m * m, 0.0).sum(axis=core_axes, keepdims=True),
                np.where(both, o * o + m * m, 0.0).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    partials = xr.DataArray(
        o_t.data.map_blocks(_p, m_t.data, dtype=float, new_axis=[len(order)], chunks=out_chunks),
        dims=[*order, "partial"],
        coords={**coords, "partial": np.arange(7)},
    ).sum(dims_list)
    names = ["n_both", "diff2", "n_o", "of2", "n_m", "mf2", "both2"]
    return {name: partials.isel(partial=i).drop_vars("partial", errors="ignore") for i, name in enumerate(names)}


def FSS(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    window_size: int = 3,
    threshold: Optional[float] = None,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    *,
    boundary: Optional[str] = None,
    min_coverage: float = 1.0,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Fractions Skill Score (FSS) (Aero Protocol).

    Typical Use Cases
    -----------------
    - Evaluating the spatial skill of a forecast, particularly for high-resolution models.
    - Assessing forecast performance at different spatial scales by varying the window size.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    window_size : int, optional
        The size of the square window for calculating fractions, by default 3.
    threshold : float, optional
        The threshold to define an event. If None, uses mean of observations (Lazy-friendly).
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the fractions (xarray only).
        If None, uses all dimensions.
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the fractions.
    boundary : {"valid", "periodic"}, optional
        Use common paired-window semantics. Periodic wraps the last
        spatial dimension. None preserves each backend's historical edge rules.
    min_coverage : float, optional
        Minimum fraction of finite pairs in a complete window when boundary is set.

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The Fractions Skill Score, ranging from 0 (no skill) to 1 (perfect skill).

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> obs = xr.DataArray(np.random.rand(10, 10), dims=['lat', 'lon'])
    >>> mod = xr.DataArray(np.random.rand(10, 10), dims=['lat', 'lon'])
    >>> score = FSS(obs, mod, window_size=3, threshold=0.5)
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if boundary is not None:
        labeled = isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray)
        if not labeled:
            obs, mod = xr.DataArray(obs), xr.DataArray(mod)
        dims = _resolve_axis_to_dim(obs, dim if dim is not None else axis)
        dims = [dims] if isinstance(dims, str) else list(dims)
        obs_frac, mod_frac = _window_fractions(obs, mod, dims, window_size, threshold, boundary, min_coverage)
        if _is_dask_backed(obs_frac) and _is_dask_backed(mod_frac):
            _p = _fss_partials(obs_frac, mod_frac, dims)
            numerator = _p["diff2"].where(_p["n_both"] > 0)
            denominator = _p["both2"].where(_p["n_both"] > 0)
        else:
            numerator = ((obs_frac - mod_frac) ** 2).sum(dims, min_count=1)
            denominator = (obs_frac**2 + mod_frac**2).sum(dims, min_count=1)
        result = 1.0 - numerator / denominator.where(denominator > 0)
        if labeled:
            return _update_history(result, "Fractions Skill Score (FSS)")
        return result.item() if result.ndim == 0 else result.to_numpy()

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")

        valid = np.isfinite(obs) & np.isfinite(mod)
        if threshold is None:
            # Use xarray's native mean to maintain laziness
            threshold = obs.where(valid).mean()

        obs_binary = (obs >= threshold).where(valid)
        mod_binary = (mod >= threshold).where(valid)

        # Rolling mean for fractions
        # Resolve dimensions using Aero Protocol utility
        roll_dims = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(roll_dims, str):
            roll_dims = [roll_dims]

        roll_kwargs = {d: window_size for d in roll_dims}
        obs_frac = obs_binary.rolling(dim=roll_kwargs, center=True).mean()
        mod_frac = mod_binary.rolling(dim=roll_kwargs, center=True).mean()

        if _is_dask_backed(obs_frac) and _is_dask_backed(mod_frac):
            _p = _fss_partials(obs_frac, mod_frac, roll_dims)
            mse = _p["diff2"] / _p["n_both"].where(_p["n_both"] > 0)
            mse_ref = _p["of2"] / _p["n_o"].where(_p["n_o"] > 0) + _p["mf2"] / _p["n_m"].where(_p["n_m"] > 0)
        else:
            mse = ((obs_frac - mod_frac) ** 2).mean(dim=roll_dims)
            mse_ref = (obs_frac**2).mean(dim=roll_dims) + (mod_frac**2).mean(dim=roll_dims)

        res = xr.where(mse_ref == 0, 1.0, 1 - (mse / mse_ref))
        return _update_history(res, "Fractions Skill Score (FSS)")

    # NumPy path
    obs_arr = np.asarray(obs)
    mod_arr = np.asarray(mod)

    valid = np.isfinite(obs_arr) & np.isfinite(mod_arr)
    if threshold is None:
        threshold = np.nanmean(np.where(valid, obs_arr, np.nan))

    obs_binary = ((obs_arr >= threshold) & valid).astype(float)
    mod_binary = ((mod_arr >= threshold) & valid).astype(float)

    available = _uniform_filter(valid, window_size)
    denominator = np.where(available > 0, available, np.nan)
    obs_frac = _uniform_filter(obs_binary, window_size) / denominator
    mod_frac = _uniform_filter(mod_binary, window_size) / denominator

    # Use specified axis for mean calculation if provided
    mse = np.nanmean((obs_frac - mod_frac) ** 2, axis=axis)
    mse_ref = np.nanmean(obs_frac**2, axis=axis) + np.nanmean(mod_frac**2, axis=axis)

    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(mse_ref == 0, 1.0, 1 - (mse / mse_ref))
        return res.item() if np.ndim(res) == 0 else res


def VETS(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Volumetric Equitable Threat Score (VETS) (Aero Protocol).

    Typical Use Cases
    -----------------
    - Evaluating the skill of volumetric forecasts, such as precipitation accumulation.
    - Provides an equitable score that accounts for random chance.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the score (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to compute the score.

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        The Volumetric Equitable Threat Score.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(
                execute_plan(obs, mod, metrics=("VETS",), dim=dim if dim is not None else axis)["VETS"],
                "Volumetric Equitable Threat Score (VETS)",
            )
        obs, mod = xr.align(obs, mod, join="inner")

        # Resolve reduction dimensions
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        # Pairwise-mask first (matching the NumPy path's _nanmask_inputs):
        # positions invalid in either input contribute to no sum.
        valid = obs.notnull() & mod.notnull()
        obs = obs.where(valid)
        mod = mod.where(valid)

        # Use xr.where for minimum/maximum to be safer with dask
        hits = xr.where(obs < mod, obs, mod).sum(dim=reduction_dim)
        sum_obs = obs.sum(dim=reduction_dim)
        sum_mod = mod.sum(dim=reduction_dim)
        misses = sum_obs - hits
        false_alarms = sum_mod - hits
        total_union = xr.where(obs > mod, obs, mod).sum(dim=reduction_dim)

        hits_random = (sum_obs * sum_mod) / total_union
        denominator = hits + misses + false_alarms - hits_random

        res = xr.where(denominator == 0, 1.0, (hits - hits_random) / denominator)
        return _update_history(res, "Volumetric Equitable Threat Score (VETS)")

    # NumPy path
    from .utils_stats import _nanmask_inputs

    o_, m_ = _nanmask_inputs(obs, mod)
    obs_arr = o_.filled(np.nan)
    mod_arr = m_.filled(np.nan)

    hits = np.nansum(np.minimum(obs_arr, mod_arr), axis=axis)
    sum_obs = np.nansum(obs_arr, axis=axis)
    sum_mod = np.nansum(mod_arr, axis=axis)
    misses = sum_obs - hits
    false_alarms = sum_mod - hits
    total_union = sum_obs + sum_mod - hits

    hits_random = (sum_obs * sum_mod) / total_union
    denominator = hits + misses + false_alarms - hits_random

    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(denominator == 0, 1.0, (hits - hits_random) / denominator)
        return res.item() if np.ndim(res) == 0 else res


def multiscale_fss(
    obs: xr.DataArray,
    mod: xr.DataArray,
    *,
    windows: Iterable[int],
    thresholds: Iterable[float],
    dim: Union[str, Iterable[str]],
    boundary: str = "valid",
    min_coverage: float = 1.0,
) -> xr.DataArray:
    """Return FSS by window size and threshold for structured-grid neighborhoods.

    Periodic boundaries wrap the final spatial dimension only.
    """
    windows, thresholds = list(windows), list(thresholds)
    if not windows or not thresholds or len(set(windows)) != len(windows) or len(set(thresholds)) != len(thresholds):
        raise ValueError("Supply nonempty, unique windows and thresholds.")
    if not np.isfinite(thresholds).all() or any(
        not isinstance(size, (int, np.integer)) or size < 1 for size in windows
    ):
        raise ValueError("Require finite thresholds and positive integer windows.")
    if {"window", "threshold"} & (set(obs.dims) | set(mod.dims)):
        raise ValueError("The 'window' and 'threshold' dimensions are reserved for the result.")
    spatial_dims = [dim] if isinstance(dim, str) else list(dim)
    from ._engine.runtime import has_rust_core

    if has_rust_core() and len(spatial_dims) == 2 and boundary in ("valid", "periodic") and 0 < min_coverage <= 1:
        return _update_history(
            _fss_2d_rust_dispatch(
                obs,
                mod,
                spatial_dims=spatial_dims,
                windows=windows,
                thresholds=thresholds,
                boundary=boundary,
                min_coverage=min_coverage,
            ),
            "Multiscale FSS",
        )
    threshold = xr.DataArray(thresholds, coords={"threshold": thresholds}, dims="threshold")
    scores = [
        FSS(
            obs,
            mod,
            window_size=size,
            threshold=threshold,
            dim=spatial_dims,
            boundary=boundary,
            min_coverage=min_coverage,
        )
        for size in windows
    ]
    return _update_history(xr.concat(scores, dim=xr.IndexVariable("window", windows)), "Multiscale FSS")


def _fss_2d_rust_dispatch(
    obs: xr.DataArray,
    mod: xr.DataArray,
    *,
    spatial_dims: list[str],
    windows: list[int],
    thresholds: list[float],
    boundary: str | None,
    min_coverage: float,
) -> xr.DataArray:
    """Single-halo 2D integral-image FSS across all windows and thresholds via monet_stats._core."""
    from ._engine.runtime import allow_rayon_in_task, rust_core

    obs, mod = xr.align(obs, mod, join="inner", copy=False)
    obs, mod = xr.broadcast(obs, mod)
    y_dim, x_dim = spatial_dims
    noncore = [d for d in obs.dims if d not in spatial_dims]
    order = [*noncore, y_dim, x_dim]
    o_t = obs.transpose(*order)
    m_t = mod.transpose(*order)

    win_arr = np.asarray(windows, dtype=np.uintp)
    thr_arr = np.asarray(thresholds, dtype=np.float64)
    require_full = boundary is not None
    eff_cov = 1.0 / max(1, max(windows) ** 2) if boundary is None else float(min_coverage)
    is_periodic = boundary == "periodic"
    pad = int(max(w // 2 for w in windows))
    n_non = len(noncore)
    is_dask = _is_dask_backed(o_t) or _is_dask_backed(m_t)

    if is_dask:
        import dask.array as da

        o_t, m_t = _align_mixed_pair(o_t, m_t)
        rechunk_map = {}
        for sdim in (y_dim, x_dim):
            if pad > 0 and min(o_t.chunksizes[sdim]) < pad:
                rechunk_map[sdim] = max(pad, min(o_t.sizes[sdim], max(o_t.chunksizes[sdim])))
        if rechunk_map:
            o_t = o_t.chunk(rechunk_map)
            m_t = m_t.chunk({d: o_t.chunksizes[d] for d in order})

        use_f32 = o_t.dtype == np.float32 and m_t.dtype == np.float32
        dt = np.float32 if use_f32 else np.float64
        y_ax, x_ax = n_non, n_non + 1
        if pad > 0:
            depth = {ax: (pad if ax in (y_ax, x_ax) else 0) for ax in range(o_t.ndim)}
            bnd = {ax: ("periodic" if (ax == x_ax and is_periodic) else np.nan) for ax in range(o_t.ndim)}
            o_ov = da.overlap.overlap(o_t.astype(dt).data, depth=depth, boundary=bnd)
            m_ov = da.overlap.overlap(m_t.astype(dt).data, depth=depth, boundary=bnd)
            yd_ov = da.overlap.overlap(
                da.ones(o_t.sizes[y_dim], chunks=o_t.chunksizes[y_dim], dtype=bool), depth={0: pad}, boundary=False
            )
            xd_ov = da.overlap.overlap(
                da.ones(o_t.sizes[x_dim], chunks=o_t.chunksizes[x_dim], dtype=bool),
                depth={0: pad},
                boundary=("periodic" if is_periodic else False),
            )
        else:
            o_ov, m_ov = o_t.astype(dt).data, m_t.astype(dt).data
            yd_ov = da.ones(o_t.sizes[y_dim], chunks=o_t.chunksizes[y_dim], dtype=bool)
            xd_ov = da.ones(o_t.sizes[x_dim], chunks=o_t.chunksizes[x_dim], dtype=bool)

        def _fss_blk(ob, mb, ydb, xdb):
            nb_s = ob.shape[:n_non]
            n_out = int(np.prod(nb_s, dtype=int)) if n_non else 1
            ny_p, nx_p = ob.shape[n_non], ob.shape[n_non + 1]
            fn = rust_core.fss_multiscale_f32 if use_f32 else rust_core.fss_multiscale_f64
            part = fn(
                np.ascontiguousarray(ob, dtype=dt).reshape(n_out, ny_p, nx_p),
                np.ascontiguousarray(mb, dtype=dt).reshape(n_out, ny_p, nx_p),
                np.ascontiguousarray(ydb, dtype=bool).reshape(-1),
                np.ascontiguousarray(xdb, dtype=bool).reshape(-1),
                win_arr,
                thr_arr,
                eff_cov,
                require_full,
                pad,
                pad,
                allow_rayon_in_task(True),
            )
            return part.reshape(*nb_s, 1, 1, win_arr.size, thr_arr.size, 7)

        d_ind = tuple(range(n_non + 2))
        w_ax, t_ax, p_ax = n_non + 2, n_non + 3, n_non + 4
        partials = da.blockwise(
            _fss_blk,
            (*d_ind, w_ax, t_ax, p_ax),
            o_ov,
            d_ind,
            m_ov,
            d_ind,
            yd_ov,
            (y_ax,),
            xd_ov,
            (x_ax,),
            adjust_chunks={y_ax: 1, x_ax: 1},
            new_axes={w_ax: win_arr.size, t_ax: thr_arr.size, p_ax: 7},
            align_arrays=True,
            concatenate=True,
            dtype=np.float64,
        ).sum(axis=(y_ax, x_ax))
        coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
        tot = xr.DataArray(
            partials,
            dims=[*noncore, "window", "threshold", "_p"],
            coords={**coords, "window": windows, "threshold": thresholds},
        )
    else:
        nb_s = tuple(o_t.sizes[d] for d in noncore)
        n_out = int(np.prod(nb_s, dtype=int)) if n_non else 1
        ny, nx = o_t.sizes[y_dim], o_t.sizes[x_dim]
        use_f32 = o_t.dtype == np.float32 and m_t.dtype == np.float32
        dt = np.float32 if use_f32 else np.float64
        o_3d = np.ascontiguousarray(o_t.values, dtype=dt).reshape(n_out, ny, nx)
        m_3d = np.ascontiguousarray(m_t.values, dtype=dt).reshape(n_out, ny, nx)

        if pad > 0 and is_periodic:
            o_pad = np.pad(
                np.pad(o_3d, ((0, 0), (pad, pad), (0, 0)), constant_values=np.nan),
                ((0, 0), (0, 0), (pad, pad)),
                mode="wrap",
            )
            m_pad = np.pad(
                np.pad(m_3d, ((0, 0), (pad, pad), (0, 0)), constant_values=np.nan),
                ((0, 0), (0, 0), (pad, pad)),
                mode="wrap",
            )
            yd = np.concatenate([np.zeros(pad, bool), np.ones(ny, bool), np.zeros(pad, bool)])
            xd = np.ones(nx + 2 * pad, dtype=bool)
            py_sz, px_sz = pad, pad
        elif pad > 0:
            o_pad = np.pad(o_3d, ((0, 0), (pad, pad), (pad, pad)), constant_values=np.nan)
            m_pad = np.pad(m_3d, ((0, 0), (pad, pad), (pad, pad)), constant_values=np.nan)
            yd = np.concatenate([np.zeros(pad, bool), np.ones(ny, bool), np.zeros(pad, bool)])
            xd = np.concatenate([np.zeros(pad, bool), np.ones(nx, bool), np.zeros(pad, bool)])
            py_sz, px_sz = pad, pad
        else:
            o_pad, m_pad = o_3d, m_3d
            yd, xd = np.ones(ny, bool), np.ones(nx, bool)
            py_sz = px_sz = 0

        fn = rust_core.fss_multiscale_f32 if use_f32 else rust_core.fss_multiscale_f64
        part = fn(o_pad, m_pad, yd, xd, win_arr, thr_arr, eff_cov, require_full, py_sz, px_sz, True)
        coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
        tot = xr.DataArray(
            part.reshape(*nb_s, win_arr.size, thr_arr.size, 7),
            dims=[*noncore, "window", "threshold", "_p"],
            coords={**coords, "window": windows, "threshold": thresholds},
        )

    n_both = tot.isel(_p=0, drop=True)
    diff2 = tot.isel(_p=1, drop=True)
    both2 = tot.isel(_p=6, drop=True)
    if boundary is None:
        res = xr.where(both2 == 0, 1.0, 1.0 - diff2 / both2).where(n_both > 0)
    else:
        num = diff2.where(n_both > 0)
        den = both2.where((n_both > 0) & (both2 > 0))
        res = 1.0 - num / den
    return res.transpose("window", *noncore, "threshold")
