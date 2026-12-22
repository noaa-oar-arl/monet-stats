"""
Correlation and Agreement Metrics for Model Evaluation
"""

from typing import Iterable, Optional, Union

import numpy as np
import xarray as xr

from .error_metrics import IOA, RMSE, IOA_m
from .utils_stats import (
    _align_mixed_pair,
    _finite_pairs,
    _ioa_sums,
    _is_dask_backed,
    _nanmask_inputs,
    _resolve_axis_to_dim,
    _update_history,
    _warn_if_core_chunk_large,
    circlebias,
    circlebias_m,
    matchedcompressed,
)

__all__ = [
    "IOA",
    "IOA_m",
    "RMSE",
    "R2",
    "WDRMSE_m",
    "WDRMSE",
    "RMSEs",
    "RMSEu",
    "d1",
    "E1",
    "WDIOA_m",
    "WDIOA",
    "AC",
    "WDAC",
    "taylor_skill",
    "KGE",
    "pearsonr",
    "spearmanr",
    "kendalltau",
    "CCC",
    "E1_prime",
    "IOA_prime",
]


def _paired_moments(obs: xr.DataArray, mod: xr.DataArray, dim) -> dict:
    """
    Paired population moments (n, means, variances, covariance) in two passes.

    Pass 1 accumulates ``[n, Σo, Σm]`` per chunk; pass 2 accumulates centered
    ``[Σ(o−ō)², Σ(m−m̄)², Σ(o−ō)(m−m̄)]`` with centering inside the block
    function. The centered form avoids the catastrophic cancellation of raw
    ``Σx² − (Σx)²/n`` moments at large offsets. Inputs must already be
    aligned DataArrays; validity is ``isfinite`` on both (pairwise), matching
    ``_finite_pairs`` semantics. Dask-backed inputs only.
    """
    dims = [dim] if isinstance(dim, str) else list(dim)
    noncore = [d for d in obs.dims if d not in dims]
    if mod.dims != obs.dims:
        mod = mod.transpose(*obs.dims)
    order = [*noncore, *dims]
    o_t = obs.transpose(*order)
    m_t = mod.transpose(*order)
    n_non = len(noncore)
    n_core = len(dims)
    core_axes = tuple(range(n_non, n_non + n_core))
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
    out_chunks = tuple((1,) * len(o_t.chunksizes[d]) if d in dims else tuple(o_t.chunksizes[d]) for d in order) + (
        (3,),
    )

    def _wrap(partials_da):
        # Partials retain singleton core axes; sum over them aggregates blocks.
        wrapped = xr.DataArray(
            partials_da,
            dims=[*order, "partial"],
            coords={**coords, "partial": np.arange(3)},
        )
        return wrapped.sum(dims)

    def _p1(o_blk, m_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        valid = np.isfinite(o) & np.isfinite(m)
        return np.stack(
            [
                valid.sum(axis=core_axes, keepdims=True),
                np.where(valid, o, 0.0).sum(axis=core_axes, keepdims=True),
                np.where(valid, m, 0.0).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    p1 = _wrap(o_t.data.map_blocks(_p1, m_t.data, dtype=float, new_axis=[len(order)], chunks=out_chunks))
    n = p1.isel(partial=0).drop_vars("partial", errors="ignore")
    denom = n.where(n > 0)
    mean_o = (p1.isel(partial=1) / denom).drop_vars("partial", errors="ignore")
    mean_m = (p1.isel(partial=2) / denom).drop_vars("partial", errors="ignore")

    def _p2(o_blk, m_blk, mo_blk, mm_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        valid = np.isfinite(o) & np.isfinite(m)
        mo_arr = np.asarray(mo_blk, dtype=np.float64)
        mm_arr = np.asarray(mm_blk, dtype=np.float64)
        mo = mo_arr.reshape(*mo_arr.shape[:n_non], *([1] * n_core))
        mm = mm_arr.reshape(*mm_arr.shape[:n_non], *([1] * n_core))
        oc = np.where(valid, o - mo, 0.0)
        mc = np.where(valid, m - mm, 0.0)
        return np.stack(
            [
                (oc * oc).sum(axis=core_axes, keepdims=True),
                (mc * mc).sum(axis=core_axes, keepdims=True),
                (oc * mc).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    # Expand mean arrays to full ndim (singleton core axes) so blockwise
    # aligns them with o_t's leading non-core axes, not trailing ones.
    def _expand_mean(arr):
        out = arr
        for _ in range(n_core):
            out = out[..., None]
        return out

    if noncore:
        _mean_spec = tuple(o_t.chunksizes[d] for d in noncore)
        mean_o_data = _expand_mean(mean_o.data.rechunk(_mean_spec))
        mean_m_data = _expand_mean(mean_m.data.rechunk(_mean_spec))
    else:
        mean_o_data, mean_m_data = _expand_mean(mean_o.data), _expand_mean(mean_m.data)
    p2 = _wrap(
        o_t.data.map_blocks(
            _p2,
            m_t.data,
            mean_o_data,
            mean_m_data,
            dtype=float,
            new_axis=[len(order)],
            chunks=out_chunks,
        )
    )
    return {
        "n": n,
        "mean_o": mean_o,
        "mean_m": mean_m,
        "var_o": (p2.isel(partial=0) / denom).drop_vars("partial", errors="ignore"),
        "var_m": (p2.isel(partial=1) / denom).drop_vars("partial", errors="ignore"),
        "cov": (p2.isel(partial=2) / denom).drop_vars("partial", errors="ignore"),
    }


def _triple_sums(a: xr.DataArray, b: xr.DataArray, dim) -> dict:
    """One-pass ``[Σa², Σb², Σab]`` over ``dim`` for Dask-backed DataArrays."""
    dims = [dim] if isinstance(dim, str) else list(dim)
    noncore = [d for d in a.dims if d not in dims]
    if b.dims != a.dims:
        b = b.transpose(*a.dims)
    order = [*noncore, *dims]
    a_t = a.transpose(*order)
    b_t = b.transpose(*order)
    n_non = len(noncore)
    core_axes = tuple(range(n_non, n_non + len(dims)))
    coords = {d: a_t.coords[d] for d in noncore if d in a_t.coords}

    def _p3(a_blk, b_blk):
        av = np.asarray(a_blk, dtype=np.float64)
        bv = np.asarray(b_blk, dtype=np.float64)
        valid = np.isfinite(av) & np.isfinite(bv)
        ao = np.where(valid, av, 0.0)
        bo = np.where(valid, bv, 0.0)
        return np.stack(
            [
                (ao * ao).sum(axis=core_axes, keepdims=True),
                (bo * bo).sum(axis=core_axes, keepdims=True),
                (ao * bo).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    _out_chunks = tuple((1,) * len(a_t.chunksizes[d]) if d in dims else tuple(a_t.chunksizes[d]) for d in order) + (
        (3,),
    )
    partials = xr.DataArray(
        a_t.data.map_blocks(
            _p3,
            b_t.data,
            dtype=float,
            new_axis=[len(order)],
            chunks=_out_chunks,
        ),
        dims=[*order, "partial"],
        coords={**coords, "partial": np.arange(3)},
    ).sum(dims)
    return {
        "a2": partials.isel(partial=0).drop_vars("partial", errors="ignore"),
        "b2": partials.isel(partial=1).drop_vars("partial", errors="ignore"),
        "ab": partials.isel(partial=2).drop_vars("partial", errors="ignore"),
    }


def R2(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Coefficient of Determination (R^2, unitless).

    Typical Use Cases
    -----------------
    - Quantifying how well model predictions explain the variance in observations.
    - Used in regression analysis, model skill assessment, and forecast
      verification.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Coefficient of determination (R^2).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import R2
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.1, 1.9, 3.2, 3.8])
    >>> R2(obs, mod)
    0.9846153846153847
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("R2",), dim=axis)["R2"], "R2")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            mom = _paired_moments(obs, mod, dim)
            r = mom["cov"] / np.sqrt(mom["var_o"] * mom["var_m"])
            return _update_history(r**2, "R2")
        # Use native xarray correlation for speed and laziness (Aero Protocol)
        r = xr.corr(obs, mod, dim=dim)
        # xr.corr returns NaN if variance is zero or data is empty
        result = r**2
        # Ensure result is NaN if r is NaN
        return _update_history(result, "R2")
    else:
        from scipy.stats import pearsonr

        obs_m = np.ma.masked_invalid(obs)

        mod_m = np.ma.masked_invalid(mod)
        common_mask = ~np.ma.getmaskarray(obs_m) & ~np.ma.getmaskarray(mod_m)
        obs_m.mask = ~common_mask
        mod_m.mask = ~common_mask

        if axis is None:
            obsc = obs_m.compressed()
            modc = mod_m.compressed()
            if len(obsc) < 2 or np.var(obsc) == 0 or np.var(modc) == 0:
                return np.nan
            r_val, _ = pearsonr(obsc, modc)
            if np.isnan(r_val):
                return np.nan
            return r_val**2
        else:
            # Manual vectorized R2
            obs_mean = np.ma.mean(obs_m, axis=axis, keepdims=True)
            mod_mean = np.ma.mean(mod_m, axis=axis, keepdims=True)
            obs_dev = obs_m - obs_mean
            mod_dev = mod_m - mod_mean
            num = np.ma.sum(obs_dev * mod_dev, axis=axis)
            den = np.ma.sqrt(np.ma.sum(obs_dev**2, axis=axis) * np.ma.sum(mod_dev**2, axis=axis))
            with np.errstate(divide="ignore", invalid="ignore"):
                r = num / den
                result = np.ma.where(np.ma.getmaskarray(r), np.nan, r**2)
            if hasattr(result, "item") and np.ndim(result) == 0:
                return np.nan if np.ma.is_masked(result) else result.item()
            return result


def WDRMSE_m(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Root Mean Square Error (WDRMSE, model unit).

    Robust to masked arrays.

    Typical Use Cases
    -----------------
    - Quantifying the average magnitude of wind direction errors, accounting for
      circularity, robust to masked arrays.
    - Used in wind energy, meteorology, and air quality studies to assess wind
      direction model performance.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).
    mod : numpy.ndarray or xarray.DataArray
        Model predicted wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Wind direction root mean square error (degrees).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import WDRMSE_m
    >>> obs = np.array([350, 10, 20])
    >>> mod = np.array([10, 20, 30])
    >>> WDRMSE_m(obs, mod)
    20.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)

        result = (circlebias_m(mod - obs) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        return _update_history(result, "WDRMSE_m")
    else:
        result = np.ma.sqrt(np.ma.mean((circlebias_m(np.subtract(mod, obs))) ** 2, axis=axis))
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def WDRMSE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Root Mean Square Error (WDRMSE, model unit).

    Standard version.

    Typical Use Cases
    -----------------
    - Quantifying the average magnitude of wind direction errors, accounting for
      circularity.
    - Used in wind energy, meteorology, and air quality studies to assess wind
      direction model performance.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).
    mod : numpy.ndarray or xarray.DataArray
        Model predicted wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Wind direction root mean square error (degrees).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import WDRMSE
    >>> obs = np.array([350, 10, 20])
    >>> mod = np.array([10, 20, 30])
    >>> WDRMSE(obs, mod)
    20.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)

        result = (circlebias(mod - obs) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        return _update_history(result, "WDRMSE")
    else:
        result = np.ma.sqrt(np.ma.mean((circlebias(np.subtract(mod, obs))) ** 2, axis=axis))
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def _vectorized_regression_stats(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    mode: str = "RMSEs",
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Internal helper for vectorized regression metrics (Aero Protocol).

    Typical Use Cases
    -----------------
    - Internal calculation of systematic (RMSEs) and unsystematic (RMSEu)
      linear regression errors.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the statistic.
    mode : str, optional
        Regression metric to compute ('RMSEs' or 'RMSEu'). Default is 'RMSEs'.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Computed regression statistic.
    """
    # Xarray path (handles DataArray, including mixed types with ndarray)
    if isinstance(obs, xr.DataArray) or isinstance(mod, xr.DataArray):
        # Convert mixed types to DataArray to preserve metadata and laziness
        if isinstance(obs, xr.DataArray) and not isinstance(mod, xr.DataArray):
            mod = xr.DataArray(mod, coords=obs.coords, dims=obs.dims)
        elif isinstance(mod, xr.DataArray) and not isinstance(obs, xr.DataArray):
            obs = xr.DataArray(obs, coords=mod.coords, dims=mod.dims)

        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            # One-pass fused partials [n, Σx, Σy, Σxx, Σxy(, Σyy)] replace
            # five separate reduction trees over the same inputs. Validity
            # is pairwise notnull, matching the eager path below.
            dims = [dim] if isinstance(dim, str) else list(dim)
            noncore = [d for d in obs.dims if d not in dims]
            if mod.dims != obs.dims:
                mod = mod.transpose(*obs.dims)
            order = [*noncore, *dims]
            o_t = obs.transpose(*order)
            m_t = mod.transpose(*order)
            n_non = len(noncore)
            core_axes = tuple(range(n_non, n_non + len(dims)))
            coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
            n_part = 6 if mode == "RMSEu" else 5

            def _reg_p(o_blk, m_blk):
                o = np.asarray(o_blk, dtype=np.float64)
                m = np.asarray(m_blk, dtype=np.float64)
                valid = ~np.isnan(o) & ~np.isnan(m)
                ov = np.where(valid, o, 0.0)
                mv = np.where(valid, m, 0.0)
                parts = [
                    valid.sum(axis=core_axes, keepdims=True).astype(float),
                    ov.sum(axis=core_axes, keepdims=True),
                    mv.sum(axis=core_axes, keepdims=True),
                    (ov * ov).sum(axis=core_axes, keepdims=True),
                    (ov * mv).sum(axis=core_axes, keepdims=True),
                ]
                if mode == "RMSEu":
                    parts.append((mv * mv).sum(axis=core_axes, keepdims=True))
                return np.stack(parts, axis=-1).astype(float)

            _out_chunks = tuple(
                (1,) * len(o_t.chunksizes[d]) if d in dims else tuple(o_t.chunksizes[d]) for d in order
            ) + ((n_part,),)
            partials = xr.DataArray(
                o_t.data.map_blocks(
                    _reg_p,
                    m_t.data,
                    dtype=float,
                    new_axis=[len(order)],
                    chunks=_out_chunks,
                ),
                dims=[*order, "partial"],
                coords={**coords, "partial": np.arange(n_part)},
            ).sum(dims)

            def _part(i):
                return partials.isel(partial=i).drop_vars("partial", errors="ignore")

            n, s_x, s_y, s_xx, s_xy = _part(0), _part(1), _part(2), _part(3), _part(4)
            s_yy = _part(5) if mode == "RMSEu" else None
        else:
            # Use native Xarray for lazy-friendliness (Aero Protocol)
            mask = obs.notnull() & mod.notnull()
            xv = obs.where(mask, 0.0)
            yv = mod.where(mask, 0.0)

            n = mask.sum(dim=dim)
            s_x = xv.sum(dim=dim)
            s_y = yv.sum(dim=dim)
            s_xx = (xv * xv).sum(dim=dim)
            s_xy = (xv * yv).sum(dim=dim)
            if mode == "RMSEu":
                s_yy = (yv * yv).sum(dim=dim)

        with np.errstate(divide="ignore", invalid="ignore"):
            ss_xx = s_xx - (s_x**2) / n
            ss_xy = s_xy - (s_x * s_y) / n
            m = xr.where(ss_xx != 0, ss_xy / ss_xx, 0.0)
            b = xr.where(n != 0, (s_y - m * s_x) / n, 0.0)

            if mode == "RMSEs":
                # sum((m*x + b - x)^2) = sum(((m-1)*x + b)^2)
                sse = (m - 1) ** 2 * s_xx + 2 * b * (m - 1) * s_x + n * b**2
                res = xr.where(n > 0, np.sqrt(xr.where(sse > 0, sse, 0.0) / n), np.nan)
            else:  # RMSEu
                # Residual sum of squares: SSyy - (SSxy^2 / SSxx)
                ss_yy = s_yy - (s_y**2) / n
                rss = xr.where(ss_xx != 0, ss_yy - (ss_xy**2) / ss_xx, ss_yy)
                res = xr.where(n > 0, np.sqrt(xr.where(rss > 0, rss, 0.0) / n), np.nan)

        res.attrs = obs.attrs.copy()
        return _update_history(res, mode)

    # NumPy path
    if axis is None:
        axis = None  # numpy handles None as all axes
    elif isinstance(axis, (int, str)):
        axis = (int(axis),)
    else:
        axis = tuple(int(a) for a in axis)

    # Core logic using NumPy broadcasting
    x = np.asarray(obs)
    y = np.asarray(mod)
    mask = ~np.isnan(x) & ~np.isnan(y)
    xv = np.where(mask, x, 0.0)
    yv = np.where(mask, y, 0.0)

    n = np.sum(mask, axis=axis)
    s_x = np.sum(xv, axis=axis)
    s_y = np.sum(yv, axis=axis)
    s_xx = np.sum(xv * xv, axis=axis)
    s_xy = np.sum(xv * yv, axis=axis)
    if mode == "RMSEu":
        s_yy = np.sum(yv * yv, axis=axis)

    with np.errstate(divide="ignore", invalid="ignore"):
        ss_xx = s_xx - (s_x**2) / n
        ss_xy = s_xy - (s_x * s_y) / n
        m = np.where(ss_xx != 0, ss_xy / ss_xx, 0.0)
        b = np.where(n != 0, (s_y - m * s_x) / n, 0.0)

        if mode == "RMSEs":
            # sum((m*x + b - x)^2) = sum(((m-1)*x + b)^2)
            sse = (m - 1) ** 2 * s_xx + 2 * b * (m - 1) * s_x + n * b**2
            res = np.where(n > 0, np.sqrt(np.maximum(sse, 0) / n), np.nan)
        else:  # RMSEu
            # Residual sum of squares: SSyy - (SSxy^2 / SSxx)
            ss_yy = s_yy - (s_y**2) / n
            rss = np.where(ss_xx != 0, ss_yy - (ss_xy**2) / ss_xx, ss_yy)
            res = np.where(n > 0, np.sqrt(np.maximum(rss, 0) / n), np.nan)

    return res.item() if np.ndim(res) == 0 else res


def RMSEs(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray, None]:
    """
    Root Mean Squared Error between observations and regression fit.

    (RMSEs, model unit)

    Typical Use Cases
    -----------------
    - Quantifying the error between observations and a regression fit to the
      model predictions.
    - Used in model evaluation to assess how well a regression fit to the model
      matches the observations.

    Typical Values and Range
    ------------------------
    - Range: 0 to ∞
    - 0: Perfect agreement between observations and regression fit

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray, optional
        Root mean squared error value(s).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import RMSEs
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> RMSEs(obs, mod)
    0.7071067811865476
    """
    res = _vectorized_regression_stats(obs, mod, axis=axis, mode="RMSEs")
    return _update_history(res, "RMSEs")


def RMSEu(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray, None]:
    """
    Root Mean Squared Error between regression fit and model predictions.

    (RMSEu, model unit)

    Typical Use Cases
    -----------------
    - Quantifying the error between a linear regression fit to observations and
      the model predictions.
    - Used in model evaluation to assess how well a regression fit to obs
      matches the model output.

    Typical Values and Range
    ------------------------
    - Range: 0 to ∞
    - 0: Perfect agreement between model predictions and regression fit

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray, optional
        Root mean squared error value(s).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import RMSEu
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> RMSEu(obs, mod)
    0.7071067811865476
    """
    res = _vectorized_regression_stats(obs, mod, axis=axis, mode="RMSEu")
    return _update_history(res, "RMSEu")


def d1(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Modified Index of Agreement (d1).

    Typical Use Cases
    -----------------
    - Quantifying the agreement between model and observations, less sensitive
      to outliers than IOA.
    - Used in model evaluation for robust skill assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Modified index of agreement (unitless, 0-1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import d1
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> d1(obs, mod)
    0.5
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("D1",), dim=axis)["D1"], "d1")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs, mod, dim, mean_paired=True, mask_kind="finite", num_kind="abs", denom_mode="both", denom_kind="abs"
            )
        else:
            num = abs(obs - mod).sum(dim=dim)
            mean_obs = obs.mean(dim=dim)
            denom = (abs(mod - mean_obs) + abs(obs - mean_obs)).sum(dim=dim)
        result = 1.0 - (num / denom)
        result = xr.where((num == 0) & (denom == 0), 1.0, result)
        result = xr.where((num != 0) & (denom == 0), -np.inf, result)

        return _update_history(result, "d1")
    else:
        num = np.ma.sum(np.ma.masked_invalid(np.ma.abs(np.subtract(obs, mod))), axis=axis)
        mean_obs = np.ma.mean(_nanmask_inputs(obs, mod)[0], axis=axis, keepdims=True)
        denom = np.ma.sum(
            np.ma.masked_invalid(np.ma.abs(np.subtract(mod, mean_obs)) + np.ma.abs(np.subtract(obs, mean_obs))),
            axis=axis,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1.0 - (num / denom)
            result = np.where((num == 0) & (denom == 0), 1.0, result)
            result = np.where((num != 0) & (denom == 0), -np.inf, result)
        return result.item() if np.ndim(result) == 0 else result


def E1(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """

    Modified Coefficient of Efficiency (E1).

    Typical Use Cases
    -----------------
    - Quantifying the efficiency of model predictions relative to observed mean,
      robust to outliers.
    - Used in hydrology, meteorology, and model skill assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Modified coefficient of efficiency (unitless, -inf to 1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import E1
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> E1(obs, mod)
    0.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("E1",), dim=axis)["E1"], "E1")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs, mod, dim, mean_paired=True, mask_kind="finite", num_kind="abs", denom_mode="obs"
            )
        else:
            num = abs(obs - mod).sum(dim=dim)
            denom = abs(obs - obs.mean(dim=dim)).sum(dim=dim)
        result = 1.0 - (num / denom)
        result = xr.where((num == 0) & (denom == 0), 1.0, result)
        result = xr.where((num != 0) & (denom == 0), -np.inf, result)

        return _update_history(result, "E1")
    else:
        num = np.ma.sum(np.ma.masked_invalid(np.ma.abs(np.subtract(obs, mod))), axis=axis)
        mean_obs = np.ma.mean(_nanmask_inputs(obs, mod)[0], axis=axis, keepdims=True)
        denom = np.ma.sum(np.ma.abs(_nanmask_inputs(obs, mod)[0] - mean_obs), axis=axis)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1.0 - (num / denom)
            result = np.where((num == 0) & (denom == 0), 1.0, result)
            result = np.where((num != 0) & (denom == 0), -np.inf, result)
        return result.item() if np.ndim(result) == 0 else result


def WDIOA_m(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Index of Agreement (WDIOA_m).

    Robust to masked arrays.

    Typical Use Cases
    -----------------
    - Quantifying the agreement between observed and modeled wind directions,
      accounting for circularity.
    - Used in wind energy, meteorology, and air quality studies to assess wind
      direction model performance.

    Typical Values and Range
    ------------------------
    - Range: 0 to 1
    - 1: Perfect agreement between observed and modeled wind directions
    - 0: No agreement (as bad as using the mean of observations)

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).
    mod : numpy.ndarray or xarray.DataArray
        Modeled wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Wind direction index of agreement (unitless, 0-1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import WDIOA_m
    >>> obs = np.array([350, 10, 20])
    >>> mod = np.array([345, 15, 25])
    >>> WDIOA_m(obs, mod)
    0.8
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("WDIOA_M",), dim=axis)["WDIOA_M"], "WDIOA_m")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs,
                mod,
                dim,
                mean_paired=True,
                mask_kind="finite",
                num_kind="abs",
                denom_mode="both",
                denom_kind="abs",
                circular=True,
            )
        else:
            obsmean = obs.mean(dim=dim)
            num = (abs(circlebias_m(obs - mod))).sum(dim=dim)
            denom = (abs(circlebias_m(mod - obsmean)) + abs(circlebias_m(obs - obsmean))).sum(dim=dim)

        result = 1.0 - (num / denom)
        result = xr.where(denom == 0, 1.0, result)

        return _update_history(result, "WDIOA_m")
    else:
        obsmean = np.ma.mean(_nanmask_inputs(obs, mod)[0], axis=axis, keepdims=True)
        num = np.ma.sum(np.ma.masked_invalid(np.ma.abs(circlebias_m(np.subtract(obs, mod)))), axis=axis)
        denom = np.ma.sum(
            np.ma.abs(circlebias_m(np.subtract(mod, obsmean))) + np.ma.abs(circlebias_m(np.subtract(obs, obsmean))),
            axis=axis,
        )
        result = np.where(denom == 0, 1.0, 1.0 - (num / denom))
        return result.item() if np.ndim(result) == 0 else result


def WDIOA(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Index of Agreement (WDIOA).

    Standard version.

    Typical Use Cases
    -----------------
    - Quantifying the agreement between observed and modeled wind directions,
      accounting for circularity.
    - Used in wind energy, meteorology, and air quality studies to assess wind
      direction model performance.

    Typical Values and Range
    ------------------------
    - Range: 0 to 1
    - 1: Perfect agreement between observed and modeled wind directions
    - 0: No agreement (as bad as using the mean of observations)

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).
    mod : numpy.ndarray or xarray.DataArray
        Modeled wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Wind direction index of agreement (unitless, 0-1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import WDIOA
    >>> obs = np.array([350, 10, 20])
    >>> mod = np.array([345, 15, 25])
    >>> WDIOA(obs, mod)
    0.8
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("WDIOA",), dim=axis)["WDIOA"], "WDIOA")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs,
                mod,
                dim,
                mean_paired=True,
                mask_kind="finite",
                num_kind="abs",
                denom_mode="both",
                denom_kind="abs",
                circular=True,
            )
        else:
            num = abs(circlebias(obs - mod)).sum(dim=dim)
            mean_obs = obs.mean(dim=dim)
            denom = (abs(circlebias(mod - mean_obs)) + abs(circlebias(obs - mean_obs))).sum(dim=dim)

        result = 1.0 - (num / denom)
        result = xr.where(denom == 0, 1.0, result)

        return _update_history(result, "WDIOA")
    else:
        num = np.ma.sum(np.ma.masked_invalid(np.ma.abs(circlebias(np.subtract(obs, mod)))), axis=axis)
        mean_obs = np.ma.mean(_nanmask_inputs(obs, mod)[0], axis=axis, keepdims=True)
        denom = np.ma.sum(
            np.ma.masked_invalid(
                np.ma.abs(circlebias(np.subtract(mod, mean_obs))) + np.ma.abs(circlebias(np.subtract(obs, mean_obs)))
            ),
            axis=axis,
        )
        result = np.where(denom == 0, 1.0, 1.0 - (num / denom))
        return result.item() if np.ndim(result) == 0 else result


def AC(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Anomaly Correlation (AC).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Anomaly correlation coefficient (unitless, -1 to 1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import AC
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.1, 2.1, 2.9, 4.1])
    >>> AC(obs, mod)
    0.9922778767136677
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("AC",), dim=axis)["AC"], "AC")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            mom = _paired_moments(obs, mod, dim)
            result = mom["cov"] / np.sqrt(mom["var_o"] * mom["var_m"])
            return _update_history(result, "AC")
        obs_bar = obs.mean(dim=dim)
        mod_bar = mod.mean(dim=dim)
        obs_anom = obs - obs_bar
        mod_anom = mod - mod_bar
        p1 = (mod_anom * obs_anom).sum(dim=dim)
        p2 = ((mod_anom**2).sum(dim=dim) * (obs_anom**2).sum(dim=dim)) ** 0.5
        result = p1 / p2
        return _update_history(result, "AC")
    else:
        obs, mod = _nanmask_inputs(obs, mod)
        obs_bar = np.ma.mean(obs, axis=axis)
        mod_bar = np.ma.mean(mod, axis=axis)
        if axis is not None:
            # Need to keep dims for subtraction if axis is not None
            obs_bar_kd = np.ma.mean(obs, axis=axis, keepdims=True)
            mod_bar_kd = np.ma.mean(mod, axis=axis, keepdims=True)
        else:
            obs_bar_kd = obs_bar
            mod_bar_kd = mod_bar
        obs_anom = np.subtract(obs, obs_bar_kd)
        mod_anom = np.subtract(mod, mod_bar_kd)
        p1 = np.ma.sum(np.ma.multiply(mod_anom, obs_anom), axis=axis)
        p2 = np.ma.sqrt(np.ma.multiply(np.ma.sum(obs_anom**2, axis=axis), np.ma.sum(mod_anom**2, axis=axis)))
        result = p1 / p2
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def _wdac_kernel(obs: xr.DataArray, mod: xr.DataArray, dim) -> xr.DataArray:
    """
    WDAC via dual-accumulator partials (Dask-backed inputs only).

    Pass 1: unpaired (``~isnan``) radian means per field. Pass 2: paired
    sin-product sum plus unpaired sin² sums, centered inside the block.
    This preserves WDAC's mixed paired/unpaired masking exactly while
    replacing five reduction trees with two map_blocks passes.
    """
    dims = [dim] if isinstance(dim, str) else list(dim)
    noncore = [d for d in obs.dims if d not in dims]
    if mod.dims != obs.dims:
        mod = mod.transpose(*obs.dims)
    order = [*noncore, *dims]
    o_t = (obs * (np.pi / 180.0)).transpose(*order)
    m_t = (mod * (np.pi / 180.0)).transpose(*order)
    n_non = len(noncore)
    n_core = len(dims)
    core_axes = tuple(range(n_non, n_non + n_core))
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}

    def _wrap(da, ncomp):
        wrapped = xr.DataArray(da, dims=[*order, "partial"], coords={**coords, "partial": np.arange(ncomp)})
        return wrapped.sum(dims)

    def _singleton_chunks(da, ncomp):
        return tuple((1,) * len(da.chunksizes[d]) if d in dims else tuple(da.chunksizes[d]) for d in order) + (
            (ncomp,),
        )

    def _p1(o_blk, m_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        vo = ~np.isnan(o)
        vm = ~np.isnan(m)
        return np.stack(
            [
                np.where(vo, o, 0.0).sum(axis=core_axes, keepdims=True),
                vo.sum(axis=core_axes, keepdims=True),
                np.where(vm, m, 0.0).sum(axis=core_axes, keepdims=True),
                vm.sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    p1 = _wrap(
        o_t.data.map_blocks(_p1, m_t.data, dtype=float, new_axis=[len(order)], chunks=_singleton_chunks(o_t, 4)), 4
    )
    mean_o = (p1.isel(partial=0) / p1.isel(partial=1).where(p1.isel(partial=1) > 0)).drop_vars(
        "partial", errors="ignore"
    )
    mean_m = (p1.isel(partial=2) / p1.isel(partial=3).where(p1.isel(partial=3) > 0)).drop_vars(
        "partial", errors="ignore"
    )

    def _p2(o_blk, m_blk, mo_blk, mm_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        vo = ~np.isnan(o)
        vm = ~np.isnan(m)
        mo_arr = np.asarray(mo_blk, dtype=np.float64)
        mm_arr = np.asarray(mm_blk, dtype=np.float64)
        mo = mo_arr.reshape(*mo_arr.shape[:n_non], *([1] * n_core))
        mm = mm_arr.reshape(*mm_arr.shape[:n_non], *([1] * n_core))
        with np.errstate(invalid="ignore"):
            sin_o = np.where(vo, np.sin(np.where(vo, o - mo, 0.0)), 0.0)
            sin_m = np.where(vm, np.sin(np.where(vm, m - mm, 0.0)), 0.0)
        sin_o = np.where(np.isnan(sin_o), 0.0, sin_o)
        sin_m = np.where(np.isnan(sin_m), 0.0, sin_m)
        return np.stack(
            [
                (sin_o * sin_m).sum(axis=core_axes, keepdims=True),
                (sin_o * sin_o).sum(axis=core_axes, keepdims=True),
                (sin_m * sin_m).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    chunks3 = _singleton_chunks(o_t, 3)

    def _expand_mean_w(arr):
        out = arr
        for _ in range(n_core):
            out = out[..., None]
        return out

    if noncore:
        _mean_spec_w = tuple(o_t.chunksizes[d] for d in noncore)
        mean_o_data_w = _expand_mean_w(mean_o.data.rechunk(_mean_spec_w))
        mean_m_data_w = _expand_mean_w(mean_m.data.rechunk(_mean_spec_w))
    else:
        mean_o_data_w, mean_m_data_w = _expand_mean_w(mean_o.data), _expand_mean_w(mean_m.data)
    p2 = _wrap(
        o_t.data.map_blocks(
            _p2,
            m_t.data,
            mean_o_data_w,
            mean_m_data_w,
            dtype=float,
            new_axis=[len(order)],
            chunks=chunks3,
        ),
        3,
    )
    prod = p2.isel(partial=0).drop_vars("partial", errors="ignore")
    o2 = p2.isel(partial=1).drop_vars("partial", errors="ignore")
    m2 = p2.isel(partial=2).drop_vars("partial", errors="ignore")
    return prod / np.sqrt(o2 * m2)


def WDAC(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Anomaly Correlation (WDAC).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).
    mod : numpy.ndarray or xarray.DataArray
        Modeled wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        WDAC value(s).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import WDAC
    >>> obs = np.array([350, 10, 20])
    >>> mod = np.array([345, 15, 25])
    >>> WDAC(obs, mod)
    0.9992386127814763
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("WDAC",), dim=axis)["WDAC"], "WDAC")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            return _update_history(_wdac_kernel(obs, mod, dim), "WDAC")
        obs_rad = obs * np.pi / 180.0
        mod_rad = mod * np.pi / 180.0
        obs_anom = obs_rad - obs_rad.mean(dim=dim)
        mod_anom = mod_rad - mod_rad.mean(dim=dim)
        sin_obs = np.sin(obs_anom)
        sin_mod = np.sin(mod_anom)
        numerator = (sin_obs * sin_mod).sum(dim=dim)
        denominator = np.sqrt((sin_obs**2).sum(dim=dim) * (sin_mod**2).sum(dim=dim))
        result = numerator / denominator
        return _update_history(result, "WDAC")
    else:
        obs_rad = np.deg2rad(np.ma.masked_invalid(obs))
        mod_rad = np.deg2rad(np.ma.masked_invalid(mod))
        if axis is not None:
            obs_bar_rad = np.ma.mean(obs_rad, axis=axis, keepdims=True)
            mod_bar_rad = np.ma.mean(mod_rad, axis=axis, keepdims=True)
        else:
            obs_bar_rad = np.ma.mean(obs_rad)

            mod_bar_rad = np.ma.mean(mod_rad)

        obs_anom = obs_rad - obs_bar_rad
        mod_anom = mod_rad - mod_bar_rad
        sin_obs = np.sin(obs_anom)
        sin_mod = np.sin(mod_anom)
        numerator = np.ma.sum(sin_obs * sin_mod, axis=axis)
        denominator = np.ma.sqrt(np.ma.sum(sin_obs**2, axis=axis) * np.ma.sum(sin_mod**2, axis=axis))
        result = numerator / denominator
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def taylor_skill(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Taylor Skill Score (TSS).

    Typical Use Cases
    -----------------
    - Summarizing model performance in a single skill score for use in Taylor
      diagrams.
    - Used in climate, weather, and environmental model evaluation.

    Typical Values and Range
    ------------------------
    - Range: 0 to 1
    - 1: Perfect agreement between model and observations
    - 0: No skill

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the skill score.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Taylor skill score (unitless, 0-1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import taylor_skill
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([1.1, 1.9, 3.2])
    >>> taylor_skill(obs, mod)
    0.9995574044955781
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(
                execute_plan(obs, mod, metrics=("TAYLOR_SKILL",), dim=axis)["TAYLOR_SKILL"], "taylor_skill"
            )
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            mom = _paired_moments(obs, mod, dim)
            std_obs = np.sqrt(mom["var_o"])
            std_mod = np.sqrt(mom["var_m"])
            corr = mom["cov"] / np.sqrt(mom["var_o"] * mom["var_m"])
        else:
            std_obs = obs.std(dim=dim)
            std_mod = mod.std(dim=dim)
            corr = xr.corr(obs, mod, dim=dim)

        # Calculate Taylor Skill Score using the common formula
        # S = 4 * (1 + R) / ( (sigma_p/sigma_o + sigma_o/sigma_p)^2 * (1 + R_max) )
        # Assuming R_max = 1.0
        norm_std = std_mod / std_obs
        result = (4.0 * (corr + 1.0)) / ((norm_std + 1.0 / norm_std) ** 2 * 2.0)
        return _update_history(result, "taylor_skill")
    else:
        _o_pm, _m_pm = _nanmask_inputs(obs, mod)
        obs_f, mod_f = _o_pm.filled(np.nan), _m_pm.filled(np.nan)
        std_obs = np.nanstd(obs_f, axis=axis)
        std_mod = np.nanstd(mod_f, axis=axis)
        from scipy.stats import pearsonr

        if axis is None:
            _oc, _mc = matchedcompressed(obs, mod)
            corr = pearsonr(_oc, _mc)[0] if len(_oc) >= 2 else np.nan
        else:
            # Vectorized correlation over axis for numpy
            obs_mean = np.nanmean(obs_f, axis=axis, keepdims=True)
            mod_mean = np.nanmean(mod_f, axis=axis, keepdims=True)
            obs_anom = obs_f - obs_mean
            mod_anom = mod_f - mod_mean
            num_corr = np.nansum(obs_anom * mod_anom, axis=axis)
            den_corr = np.sqrt(np.nansum(obs_anom**2, axis=axis) * np.nansum(mod_anom**2, axis=axis))
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = num_corr / den_corr

        norm_std = std_mod / std_obs
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (4.0 * (corr + 1.0)) / ((norm_std + 1.0 / norm_std) ** 2 * 2.0)
            result = np.where(np.isnan(result) | np.isinf(result), 1.0, result)
        return result.item() if np.ndim(result) == 0 else result


def KGE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Kling-Gupta Efficiency (KGE).

    Typical Use Cases
    -----------------
    - Quantifying the overall agreement between model and observations,
      combining correlation, bias, and variability.
    - Used in hydrology, meteorology, and environmental model evaluation.

    Typical Values and Range
    ------------------------
    - Range: -∞ to 1
    - 1: Perfect agreement between model and observations
    - 0: Moderate skill
    - Negative values: Poor skill

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute KGE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Kling-Gupta efficiency (unitless, -∞ to 1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import KGE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([1.1, 1.9, 3.2])
    >>> KGE(obs, mod)
    0.8988771192996924
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("KGE",), dim=axis)["KGE"], "KGE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            mom = _paired_moments(obs, mod, dim)
            r = mom["cov"] / np.sqrt(mom["var_o"] * mom["var_m"])
            alpha = np.sqrt(mom["var_m"]) / np.sqrt(mom["var_o"])
            beta = mom["mean_m"] / mom["mean_o"]
        else:
            r = xr.corr(obs, mod, dim=dim)
            alpha = mod.std(dim=dim) / obs.std(dim=dim)
            beta = mod.mean(dim=dim) / obs.mean(dim=dim)
        result = 1.0 - ((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2) ** 0.5
        return _update_history(result, "KGE")
    else:
        if axis is None:
            from scipy.stats import pearsonr

            obsc, modc = matchedcompressed(obs, mod)
            if len(obsc) < 2:
                r = 0.0
            else:
                r, _ = pearsonr(obsc, modc)
        else:
            # Manual vectorized correlation for numpy with axis
            _o_pm, _m_pm = _nanmask_inputs(obs, mod)
            obs_mean = np.ma.mean(_o_pm, axis=axis, keepdims=True)
            mod_mean = np.ma.mean(_m_pm, axis=axis, keepdims=True)
            obs_std = _o_pm - obs_mean
            mod_std = _m_pm - mod_mean
            num = np.nansum(obs_std * mod_std, axis=axis)
            den = np.sqrt(np.nansum(obs_std**2, axis=axis) * np.nansum(mod_std**2, axis=axis))
            with np.errstate(divide="ignore", invalid="ignore"):
                r = num / den
                r = np.where(np.isnan(r), 0.0, r)

        _o_pm, _m_pm = _nanmask_inputs(obs, mod)
        _obs_f, _mod_f = _o_pm.filled(np.nan), _m_pm.filled(np.nan)
        alpha = np.nanstd(_mod_f, axis=axis) / np.nanstd(_obs_f, axis=axis)
        beta = np.nanmean(_mod_f, axis=axis) / np.nanmean(_obs_f, axis=axis)
        result = 1.0 - ((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2) ** 0.5
        return result.item() if np.ndim(result) == 0 else result


def pearsonr(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Pearson correlation coefficient.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension name along which to compute the coefficient.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Pearson correlation coefficient.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import pearsonr
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 4, 6])
    >>> pearsonr(obs, mod)
    1.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("PEARSONR",), dim=axis)["PEARSONR"], "pearsonr")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            mom = _paired_moments(obs, mod, dim)
            result = mom["cov"] / np.sqrt(mom["var_o"] * mom["var_m"])
            return _update_history(result, "pearsonr")
        # Use native xarray correlation for speed and laziness (Aero Protocol)
        result = xr.corr(obs, mod, dim=dim)
        return _update_history(result, "pearsonr")
    else:
        from scipy.stats import pearsonr as _pearsonr

        if axis is None:
            obsc, modc = matchedcompressed(obs, mod)
            if len(obsc) < 2 or np.var(obsc) == 0 or np.var(modc) == 0:
                return 0.0
            r_val, _ = _pearsonr(obsc, modc)
            return r_val if not np.isnan(r_val) else 0.0
        else:
            # For numpy with axis, use manual vectorized correlation with pairwise deletion
            obs = np.asanyarray(obs)
            mod = np.asanyarray(mod)
            mask = np.isnan(obs) | np.isnan(mod)
            obs = np.where(mask, np.nan, obs)
            mod = np.where(mask, np.nan, mod)

            obs_mean = np.nanmean(obs, axis=axis, keepdims=True)
            mod_mean = np.nanmean(mod, axis=axis, keepdims=True)
            obs_std = obs - obs_mean
            mod_std = mod - mod_mean
            num = np.nansum(obs_std * mod_std, axis=axis)
            den = np.sqrt(np.nansum(obs_std**2, axis=axis) * np.nansum(mod_std**2, axis=axis))
            with np.errstate(divide="ignore", invalid="ignore"):
                result = num / den
                return result.item() if np.ndim(result) == 0 else result


def spearmanr(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Spearman rank correlation coefficient (Aero Protocol: Vectorized).

    Typical Use Cases
    -----------------
    - Quantifying monotonic relationships between model and observations.
    - Used when data is not normally distributed or when rank-order is more
      important than exact values.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the coefficient.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Spearman rank correlation coefficient.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import spearmanr
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> spearmanr(obs, mod)
    0.8660254037844387
    """
    obs, mod = _align_mixed_pair(obs, mod)
    # Handle Xarray/NumPy alignment and dimension resolution
    is_xr = isinstance(obs, xr.DataArray) or isinstance(mod, xr.DataArray)

    if is_xr:
        # Standardize to DataArray for alignment and metadata handling
        if not isinstance(obs, xr.DataArray):
            obs = xr.DataArray(obs, dims=mod.dims, coords=mod.coords)
        if not isinstance(mod, xr.DataArray):
            mod = xr.DataArray(mod, dims=obs.dims, coords=obs.coords)

        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
    else:
        dim = axis

    # For NumPy, maintain matchedcompressed behavior for axis=None
    if dim is None and not is_xr:
        obsc, modc = matchedcompressed(obs, mod)
        if len(obsc) < 2:
            return np.nan
        from scipy.stats import spearmanr as _spearmanr

        return _spearmanr(obsc, modc)[0]

    # Spearman is Pearson on ranks. Use rankdata along the axis.
    from scipy.stats import rankdata

    # Apply pairwise masking to ensure ranks are computed on the same set of points
    mask = np.isnan(obs) | np.isnan(mod)
    if is_xr:
        obs_masked = xr.where(mask, np.nan, obs)
        mod_masked = xr.where(mask, np.nan, mod)
    else:
        obs_masked = np.where(mask, np.nan, obs)
        mod_masked = np.where(mask, np.nan, mod)

    def _rank_wrapper(data, axis, ncore=1):
        # Handle all-NaN slices to avoid Scipy warnings or errors
        if np.all(np.isnan(data)):
            return np.full(data.shape, np.nan)
        if ncore > 1 and data.ndim > 1:
            # Flatten trailing core dims so ranks are global over the core
            # slice, not within each core sub-axis.
            core_shape = data.shape[-ncore:]
            flat = data.reshape(-1, int(np.prod(core_shape)))
            ranked = rankdata(flat, axis=-1, nan_policy="omit")
            return ranked.reshape(data.shape)
        return rankdata(data, axis=axis, nan_policy="omit")

    if is_xr:
        from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

        if has_rust_core():
            icd = list(obs.dims) if dim is None else ([dim] if isinstance(dim, (str, int)) else list(dim))
            _warn_if_core_chunk_large(obs, icd)
            is_d = _is_dask_backed(obs) or _is_dask_backed(mod)

            def _sp_rust(o_b, m_b):
                c_shape = o_b.shape[-len(icd) :] if icd else (1,)
                o_shape = o_b.shape[: -len(icd)] if icd else ()
                n_out = int(np.prod(o_shape, dtype=int)) if o_shape else 1
                n_c = int(np.prod(c_shape, dtype=int)) if icd else 1
                r = rust_core.spearman_f64(
                    np.ascontiguousarray(o_b, dtype=np.float64).reshape(n_out, n_c),
                    np.ascontiguousarray(m_b, dtype=np.float64).reshape(n_out, n_c),
                    allow_rayon_in_task(is_d),
                )
                return r.reshape(o_shape) if o_shape else np.asarray(r[0])

            res = xr.apply_ufunc(
                _sp_rust,
                obs,
                mod,
                input_core_dims=[icd, icd],
                output_core_dims=[[]],
                dask="parallelized",
                dask_gufunc_kwargs={"allow_rechunk": True},
                output_dtypes=[float],
            )
            return _update_history(res, "spearmanr")
    if is_xr:
        # If dim is None (global reduction), use all dimensions as core dimensions
        icd = list(obs.dims) if dim is None else ([dim] if isinstance(dim, (str, int)) else list(dim))
        # Ranking needs the full core slice (allow_rechunk below); warn if huge.
        _warn_if_core_chunk_large(obs_masked, icd)
        obs_ranked = xr.apply_ufunc(
            _rank_wrapper,
            obs_masked,
            input_core_dims=[icd],
            output_core_dims=[icd],
            kwargs={"axis": -1, "ncore": len(icd)},
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": True},
            output_dtypes=[float],
            keep_attrs=True,
        )
        mod_ranked = xr.apply_ufunc(
            _rank_wrapper,
            mod_masked,
            input_core_dims=[icd],
            output_core_dims=[icd],
            kwargs={"axis": -1, "ncore": len(icd)},
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": True},
            output_dtypes=[float],
            keep_attrs=True,
        )
        result = pearsonr(obs_ranked, mod_ranked, axis=dim)
        return _update_history(result, "spearmanr")
    else:
        # For NumPy path, we ensure multi-dimensional axis handling by using rankdata's axis parameter
        # but rankdata expects a single axis for reduction. If axis is a tuple/None, we must flatten appropriately.
        if axis is None:
            obs_ranked = _rank_wrapper(obs_masked.ravel(), axis=0).reshape(obs_masked.shape)
            mod_ranked = _rank_wrapper(mod_masked.ravel(), axis=0).reshape(mod_masked.shape)
        elif isinstance(axis, (list, tuple)) and len(axis) > 1:
            # Multi-axis reduction in NumPy requires careful handling.
            # We wrap in DataArray temporarily to leverage standardized logic.
            obs_da = xr.DataArray(obs_masked)
            mod_da = xr.DataArray(mod_masked)
            icd = [obs_da.dims[a] if isinstance(a, int) else a for a in axis]

            def _multi_rank_wrapper(x):
                orig_shape = x.shape
                ranks = _rank_wrapper(x.ravel(), axis=0).reshape(orig_shape)
                return ranks

            obs_ranked = xr.apply_ufunc(
                _multi_rank_wrapper,
                obs_da,
                input_core_dims=[icd],
                output_core_dims=[icd],
                vectorize=True,
                output_dtypes=[float],
            ).values
            mod_ranked = xr.apply_ufunc(
                _multi_rank_wrapper,
                mod_da,
                input_core_dims=[icd],
                output_core_dims=[icd],
                vectorize=True,
                output_dtypes=[float],
            ).values
        else:
            obs_ranked = _rank_wrapper(obs_masked, axis=axis)
            mod_ranked = _rank_wrapper(mod_masked, axis=axis)

        return pearsonr(obs_ranked, mod_ranked, axis=axis)


def kendalltau(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Kendall tau correlation coefficient (Aero Protocol: Standardized).

    Typical Use Cases
    -----------------
    - Measuring the correspondence between the ranking of two variables.
    - Useful for assessing model skill in predicting relative rankings
      when values span several orders of magnitude.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension name along which to compute the coefficient.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Kendall rank correlation coefficient.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import kendalltau
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> kendalltau(obs, mod)
    1.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    from scipy.stats import kendalltau as _kendalltau

    # Handle Xarray/NumPy alignment and dimension resolution
    is_xr = isinstance(obs, xr.DataArray) or isinstance(mod, xr.DataArray)

    if is_xr:
        # Standardize to DataArray for alignment and metadata handling
        if not isinstance(obs, xr.DataArray):
            obs = xr.DataArray(obs, dims=mod.dims, coords=mod.coords)
        if not isinstance(mod, xr.DataArray):
            mod = xr.DataArray(mod, dims=obs.dims, coords=obs.coords)

        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
    else:
        dim = axis

    # For NumPy, maintain matchedcompressed behavior for axis=None
    if dim is None and not is_xr:
        obsc, modc = matchedcompressed(obs, mod)
        if len(obsc) < 2:
            return np.nan
        return _kendalltau(obsc, modc)[0]

    def _kendalltau_onlytau(a, b):
        a_flat = a.ravel()
        b_flat = b.ravel()
        mask = ~np.isnan(a_flat) & ~np.isnan(b_flat)
        if np.sum(mask) < 2:
            return np.nan
        return _kendalltau(a_flat[mask], b_flat[mask])[0]

    # Use apply_ufunc to eliminate manual loops and support Dask
    if is_xr:
        from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

        if has_rust_core():
            icd = list(obs.dims) if dim is None else ([dim] if isinstance(dim, (str, int)) else list(dim))
            _warn_if_core_chunk_large(obs, icd)
            is_d = _is_dask_backed(obs) or _is_dask_backed(mod)

            def _kt_rust(o_b, m_b):
                c_shape = o_b.shape[-len(icd) :] if icd else (1,)
                o_shape = o_b.shape[: -len(icd)] if icd else ()
                n_out = int(np.prod(o_shape, dtype=int)) if o_shape else 1
                n_c = int(np.prod(c_shape, dtype=int)) if icd else 1
                r = rust_core.kendall_tau_f64(
                    np.ascontiguousarray(o_b, dtype=np.float64).reshape(n_out, n_c),
                    np.ascontiguousarray(m_b, dtype=np.float64).reshape(n_out, n_c),
                    allow_rayon_in_task(is_d),
                )
                return r.reshape(o_shape) if o_shape else np.asarray(r[0])

            res = xr.apply_ufunc(
                _kt_rust,
                obs,
                mod,
                input_core_dims=[icd, icd],
                output_core_dims=[[]],
                dask="parallelized",
                dask_gufunc_kwargs={"allow_rechunk": True},
                output_dtypes=[float],
            )
            return _update_history(res, "kendalltau")
    if is_xr:
        # If dim is None (global reduction), use all dimensions as core dimensions
        icd = list(obs.dims) if dim is None else ([dim] if isinstance(dim, (str, int)) else list(dim))
        # Kendall tau needs the full core slice (allow_rechunk below); warn if huge.
        _warn_if_core_chunk_large(obs, icd)

        result = xr.apply_ufunc(
            _kendalltau_onlytau,
            obs,
            mod,
            input_core_dims=[icd] * 2,
            output_core_dims=[[]],
            vectorize=True,
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": True},
            output_dtypes=[float],
        )
        return _update_history(result, "kendalltau")
    else:
        # For NumPy path, we wrap in DataArray temporarily to leverage apply_ufunc's
        # multi-dimensional axis/dimension handling logic consistently.
        obs_da = xr.DataArray(obs)
        mod_da = xr.DataArray(mod)

        # Resolve axis to pseudo-dimensions for the dummy DataArrays
        if axis is None:
            icd = list(obs_da.dims)
        elif isinstance(axis, int):
            icd = [obs_da.dims[axis]]
        else:
            icd = [
                obs_da.dims[a] if isinstance(a, int) else a for a in (axis if isinstance(axis, Iterable) else [axis])
            ]

        result = xr.apply_ufunc(
            _kendalltau_onlytau,
            obs_da,
            mod_da,
            input_core_dims=[icd] * 2,
            output_core_dims=[[]],
            vectorize=True,
            output_dtypes=[float],
        )
        return result.values


def CCC(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Concordance Correlation Coefficient (CCC).

    Typical Use Cases
    -----------------
    - Quantifying the agreement between model and observations, accounting for
      precision and accuracy.
    - Used in model evaluation to assess how well model predictions agree with
      observations.
    - Measures how far the values deviate from the line of perfect concordance
      (slope=1, intercept=0).

    Typical Values and Range
    ------------------------
    - Range: -1 to 1
    - 1: Perfect agreement between model and observations
    - 0: No agreement
    - -1: Perfect negative agreement

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the coefficient.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Concordance correlation coefficient (unitless, -1 to 1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import CCC
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.1, 2.1, 2.9, 4.1])
    >>> CCC(obs, mod)
    0.9984779299847792
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            return _update_history(execute_plan(obs, mod, metrics=("CCC",), dim=axis)["CCC"], "CCC")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            mom = _paired_moments(obs, mod, dim)
            obs_mean, mod_mean = mom["mean_o"], mom["mean_m"]
            obs_var, mod_var, covar = mom["var_o"], mom["var_m"], mom["cov"]
        else:
            # Calculate means
            obs_mean = obs.mean(dim=dim)
            mod_mean = mod.mean(dim=dim)

            # Calculate variances and covariance
            obs_var = obs.var(dim=dim)
            mod_var = mod.var(dim=dim)
            covar = ((obs - obs_mean) * (mod - mod_mean)).mean(dim=dim)

        # Calculate CCC
        numerator = 2 * covar
        denominator = obs_var + mod_var + (obs_mean - mod_mean) ** 2
        result = numerator / denominator
        return _update_history(result, "CCC")
    else:
        _o_pm, _m_pm = _nanmask_inputs(obs, mod)
        obs, mod = _o_pm.filled(np.nan), _m_pm.filled(np.nan)
        # Calculate means
        obs_mean = np.nanmean(obs, axis=axis)
        mod_mean = np.nanmean(mod, axis=axis)

        # Calculate variances and covariance
        obs_var = np.nanvar(obs, axis=axis)
        mod_var = np.nanvar(mod, axis=axis)
        if axis is not None:
            obs_mean_kd = np.nanmean(obs, axis=axis, keepdims=True)
            mod_mean_kd = np.nanmean(mod, axis=axis, keepdims=True)
        else:
            obs_mean_kd = obs_mean

            mod_mean_kd = mod_mean
        covar = np.nanmean((obs - obs_mean_kd) * (mod - mod_mean_kd), axis=axis)

        # Calculate CCC
        numerator = 2 * covar
        denominator = obs_var + mod_var + (obs_mean - mod_mean) ** 2
        result = numerator / denominator
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def E1_prime(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Modified Coefficient of Efficiency (E1') - Alternative formulation.

    Typical Use Cases
    -----------------
    - Quantifying the efficiency of model predictions relative to observed mean,
      robust to outliers.
    - Used in hydrology, meteorology, and model skill assessment as an
      alternative to E1.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Modified coefficient of efficiency (unitless, -inf to 1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import E1_prime
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> E1_prime(obs, mod)
    0.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs, mod, dim, mean_paired=False, mask_kind="notnan", num_kind="abs", denom_mode="obs"
            )
        else:
            obs_mean = obs.mean(dim=dim)
            num = abs(obs - mod).sum(dim=dim)
            denom = abs(obs - obs_mean).sum(dim=dim)
        # Handle case where denominator is 0
        result = 1.0 - (num / denom)
        result = xr.where((num == 0) & (denom == 0), 1.0, result)
        result = xr.where((num != 0) & (denom == 0), -np.inf, result)

        return _update_history(result, "E1_prime")
    else:
        if axis is None:
            obs_c, mod_c = matchedcompressed(obs, mod)
            obs_mean_kd = np.ma.mean(np.ma.masked_invalid(obs))
        else:
            obs_c, mod_c = obs, mod
            obs_mean_kd = np.nanmean(obs_c, axis=axis, keepdims=True)

        num = np.nansum(np.abs(obs_c - mod_c), axis=axis)
        denom = np.nansum(np.abs(np.ma.masked_invalid(obs) - obs_mean_kd), axis=axis)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1.0 - (num / denom)
            if np.ndim(result) == 0:
                if num == 0 and denom == 0:
                    result = np.array(1.0)
                elif denom == 0:
                    result = np.array(-np.inf)
            else:
                result = np.where((num == 0) & (denom == 0), 1.0, result)
                result = np.where((num != 0) & (denom == 0), -np.inf, result)
        return result.item() if np.ndim(result) == 0 else result


def IOA_prime(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Index of Agreement (IOA') - Alternative formulation.

    Typical Use Cases
    -----------------
    - Quantifying the agreement between model and observations, normalized by
      total deviation.
    - Used in model evaluation for skill assessment as an alternative to IOA.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the statistic.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Index of agreement (unitless, 0-1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.correlation_metrics import IOA_prime
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> IOA_prime(obs, mod)
    0.8
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)

        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs, mod, dim, mean_paired=False, mask_kind="notnan", num_kind="sq", denom_mode="both", denom_kind="sq"
            )
        else:
            obsmean = obs.mean(dim=dim)
            num = ((obs - mod) ** 2).sum(dim=dim)
            denom = ((abs(mod - obsmean) + abs(obs - obsmean)) ** 2).sum(dim=dim)
        # Handle case where denominator is 0
        result = 1.0 - (num / denom)
        result = xr.where((num == 0) & (denom == 0), 1.0, result)
        result = xr.where((num != 0) & (denom == 0), -np.inf, result)

        return _update_history(result, "IOA_prime")
    else:
        if axis is None:
            obs_c, mod_c = matchedcompressed(obs, mod)
            obsmean_kd = np.ma.mean(np.ma.masked_invalid(obs))
        else:
            obs_c, mod_c = obs, mod
            obsmean_kd = np.nanmean(obs_c, axis=axis, keepdims=True)

        num = np.nansum((obs_c - mod_c) ** 2, axis=axis)
        denom = np.nansum((np.abs(mod_c - obsmean_kd) + np.abs(obs_c - obsmean_kd)) ** 2, axis=axis)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1.0 - (num / denom)
            if np.ndim(result) == 0:
                if num == 0 and denom == 0:
                    result = np.array(1.0)
                elif denom == 0:
                    result = np.array(-np.inf)
            else:
                result = np.where((num == 0) & (denom == 0), 1.0, result)
                result = np.where((num != 0) & (denom == 0), -np.inf, result)
        return result.item() if np.ndim(result) == 0 else result


def anomaly_correlation(
    obs: xr.DataArray, mod: xr.DataArray, climatology: xr.DataArray, *, dim=None, weights=None, centered=False
) -> xr.DataArray:
    """Correlate anomalies relative to a common climatology on matched cells.

    The default is uncentered. Set centered=True to remove each anomaly
    field's weighted spatial mean before calculating the correlation.
    """
    from .utils_stats import _reference_pairs

    _, climatology = _align_mixed_pair(obs, climatology)
    obs, mod, climatology, weights = _reference_pairs(obs, mod, climatology, weights)
    observed = obs - climatology
    modeled = mod - climatology
    if weights is None and _is_dask_backed(observed) and _is_dask_backed(modeled):
        dim_resolved = _resolve_axis_to_dim(observed, dim)
        if centered:
            mom = _paired_moments(observed, modeled, dim_resolved)
            result = mom["cov"] / np.sqrt(mom["var_o"] * mom["var_m"])
            return _update_history(result, "Centered anomaly correlation")
        sums = _triple_sums(observed, modeled, dim_resolved)
        denominator = np.sqrt(sums["a2"] * sums["b2"])
        result = sums["ab"] / denominator.where(denominator > 0)
        return _update_history(result.clip(-1, 1), "Anomaly correlation")
    if centered:
        return _update_history(xr.corr(observed, modeled, dim=dim, weights=weights), "Centered anomaly correlation")
    product = observed * modeled
    a2, b2 = observed**2, modeled**2
    if weights is not None:
        product, a2, b2 = product * weights, a2 * weights, b2 * weights
    denominator = np.sqrt(a2.sum(dim, min_count=1) * b2.sum(dim, min_count=1))
    result = product.sum(dim, min_count=1) / denominator.where(denominator > 0)
    return _update_history(result.clip(-1, 1), "Anomaly correlation")
