"""Shared xarray scorecard construction."""

from functools import cache

import numpy as np
import xarray as xr

from . import contingency_metrics as categorical
from . import correlation_metrics as correlation
from . import error_metrics as error
from . import relative_metrics as relative
from .utils_stats import _is_dask_backed, _prepare_pairs, _resolve_axis_to_dim, _update_history

_UNWEIGHTED = {
    "IOA": error.IOA,
    "MNB": error.MNB,
    "MNE": error.MNE,
    "NME": relative.NME,
    "NMSE": error.NMSE,
    "FAC2": error.FAC2,
}
_CATEGORICAL = {
    "POD": categorical._pod_from_counts,
    "FAR": categorical._far_from_counts,
    "HSS": categorical._hss_from_counts,
    "CSI": categorical._csi_from_counts,
    "TSS": categorical._tss_from_counts,
    "ETS": categorical._ets_from_counts,
    "FBI": categorical._fbi_from_counts,
    "BSS_binary": categorical._bss_binary_from_counts,
}
_COVERAGE = ("observation_count", "paired_count", "valid_weight")
_EVENT_SCORES = tuple(_CATEGORICAL)
VERIFY_METRICS = (
    *_COVERAGE,
    "MAE",
    "RMSE",
    "MSE",
    "MB",
    "R",
    "SpearmanR",
    "IOA",
    "NMB",
    "NME",
    "MNB",
    "MNE",
    "NSE",
    "R2",
    "FAC2",
)
SUMMARY_METRICS = (
    "N",
    *_COVERAGE,
    "Obs",
    "Mod",
    "MB",
    "MAE",
    "RMSE",
    "R",
    "IOA",
    "NMB",
    "MNB",
    "MNE",
    "NSE",
    "CRMSE",
    "MdnB",
    "KGE",
    "R2",
    "CCC",
    "NMSE",
    "FAC2",
    "MG",
    "VG",
)


def _fused_sums(obs, mod, dims):
    """Pass-1 partials [n, Σo, Σm, Σd, Σ|d|, Σd²] (paired-finite, Dask only)."""
    dims_list = [dims] if isinstance(dims, str) else list(dims)
    noncore = [d for d in obs.dims if d not in dims_list]
    if mod.dims != obs.dims and set(mod.dims) == set(obs.dims):
        mod = mod.transpose(*obs.dims)
    obs_b, mod_b = xr.broadcast(obs, mod)
    order = [*noncore, *dims_list]
    o_t = obs_b.transpose(*order)
    m_t = mod_b.transpose(*order)
    n_non = len(noncore)
    core_axes = tuple(range(n_non, n_non + len(dims_list)))
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
    out_chunks = tuple((1,) * len(o_t.chunksizes[d]) if d in dims_list else tuple(o_t.chunksizes[d]) for d in order) + (
        (6,),
    )

    def _p1(o_blk, m_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        valid = np.isfinite(o) & np.isfinite(m)
        with np.errstate(invalid="ignore"):
            d = np.where(valid, m - o, 0.0)
        return np.stack(
            [
                valid.sum(axis=core_axes, keepdims=True).astype(float),
                np.where(valid, o, 0.0).sum(axis=core_axes, keepdims=True),
                np.where(valid, m, 0.0).sum(axis=core_axes, keepdims=True),
                d.sum(axis=core_axes, keepdims=True),
                np.abs(d).sum(axis=core_axes, keepdims=True),
                (d * d).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    partials = xr.DataArray(
        o_t.data.map_blocks(_p1, m_t.data, dtype=float, new_axis=[len(order)], chunks=out_chunks),
        dims=[*order, "partial"],
        coords={**coords, "partial": np.arange(6)},
    ).sum(dims_list)
    names = ["n", "sum_o", "sum_m", "sum_d", "sum_absd", "sum_d2"]
    return {name: partials.isel(partial=i).drop_vars("partial", errors="ignore") for i, name in enumerate(names)}


def _fused_centered(obs, mod, dims, mean_o, mean_m):
    """Pass-2 partials [Σco², Σcm², Σco·cm, Σcd²] with in-block centering."""
    dims_list = [dims] if isinstance(dims, str) else list(dims)
    noncore = [d for d in obs.dims if d not in dims_list]
    if mod.dims != obs.dims and set(mod.dims) == set(obs.dims):
        mod = mod.transpose(*obs.dims)
    obs_b, mod_b = xr.broadcast(obs, mod)
    order = [*noncore, *dims_list]
    o_t = obs_b.transpose(*order)
    m_t = mod_b.transpose(*order)
    n_non = len(noncore)
    n_core = len(dims_list)
    core_axes = tuple(range(n_non, n_non + n_core))
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
    out_chunks = tuple((1,) * len(o_t.chunksizes[d]) if d in dims_list else tuple(o_t.chunksizes[d]) for d in order) + (
        (4,),
    )

    def _expand(arr):
        out = arr
        for _ in range(n_core):
            out = out[..., None]
        return out

    if noncore:
        _spec = tuple(o_t.chunksizes[d] for d in noncore)
        mean_o_data = _expand(mean_o.data.rechunk(_spec))
        mean_m_data = _expand(mean_m.data.rechunk(_spec))
    else:
        mean_o_data, mean_m_data = _expand(mean_o.data), _expand(mean_m.data)

    def _p2(o_blk, m_blk, mo_blk, mm_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        valid = np.isfinite(o) & np.isfinite(m)
        mo_arr = np.asarray(mo_blk, dtype=np.float64)
        mm_arr = np.asarray(mm_blk, dtype=np.float64)
        mo = mo_arr.reshape(*mo_arr.shape[:n_non], *([1] * n_core))
        mm = mm_arr.reshape(*mm_arr.shape[:n_non], *([1] * n_core))
        co = np.where(valid, o - mo, 0.0)
        cm = np.where(valid, m - mm, 0.0)
        cd = cm - co
        return np.stack(
            [
                (co * co).sum(axis=core_axes, keepdims=True),
                (cm * cm).sum(axis=core_axes, keepdims=True),
                (co * cm).sum(axis=core_axes, keepdims=True),
                (cd * cd).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    partials = xr.DataArray(
        o_t.data.map_blocks(
            _p2,
            m_t.data,
            mean_o_data,
            mean_m_data,
            dtype=float,
            new_axis=[len(order)],
            chunks=out_chunks,
        ),
        dims=[*order, "partial"],
        coords={**coords, "partial": np.arange(4)},
    ).sum(dims_list)
    names = ["co2", "cm2", "cocm", "cd2"]
    return {name: partials.isel(partial=i).drop_vars("partial", errors="ignore") for i, name in enumerate(names)}


def _build_scorecard(obs, mod, *, axis, weights, join, threshold, metrics, defaults, minval=None, maxval=None):
    dims = _resolve_axis_to_dim(obs, axis)
    obs, mod, weights, observed, paired = _prepare_pairs(
        obs, mod, join=join, weights=weights, minval=minval, maxval=maxval
    )
    chosen = (*defaults, *(_EVENT_SCORES if threshold is not None else ())) if metrics is None else metrics
    if isinstance(chosen, str):
        chosen = (chosen,)

    @cache
    def valid_weight():
        return paired.sum(dims) if weights is None else weights.where(paired, 0).sum(dims)

    def reduce_mean(field):
        # Centered moments below use two chunk-wise reductions and float64 arithmetic.
        if weights is None:
            return field.mean(dims, skipna=True)
        count = valid_weight()
        return (field * weights).sum(dims, skipna=True) / count.where(count > 0)

    @cache
    def obs_mean():
        return reduce_mean(obs.astype("float64"))

    @cache
    def mod_mean():
        return reduce_mean(mod.astype("float64"))

    @cache
    def difference():
        return mod.astype("float64") - obs.astype("float64")

    @cache
    def bias():
        return reduce_mean(difference())

    @cache
    def mse():
        return reduce_mean(difference() ** 2)

    @cache
    def centered_obs():
        return obs.astype("float64") - obs_mean()

    @cache
    def centered_mod():
        return mod.astype("float64") - mod_mean()

    @cache
    def obs_variance():
        return reduce_mean(centered_obs() ** 2)

    @cache
    def mod_variance():
        return reduce_mean(centered_mod() ** 2)

    @cache
    def covariance():
        return reduce_mean(centered_obs() * centered_mod())

    @cache
    def pearson():
        sd_product = np.sqrt(obs_variance() * mod_variance())
        return (covariance() / sd_product.where(sd_product > 0)).clip(-1, 1)

    def concordance():
        scale = obs_variance() + mod_variance() + (mod_mean() - obs_mean()) ** 2
        return 2 * covariance() / scale.where(scale > 0)

    def kge():
        alpha = np.sqrt(mod_variance() / obs_variance().where(obs_variance() > 0))
        beta = mod_mean() / obs_mean().where(obs_mean() != 0)
        return 1 - np.sqrt((pearson() - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

    @cache
    def counts():
        if threshold is None:
            raise ValueError("Categorical scores require a threshold.")
        return categorical._contingency_table(obs, mod, threshold, axis=dims)

    def nmb():
        denominator = obs_mean()
        return 100 * bias() / denominator.where(denominator != 0)

    functions = {
        "N": lambda: observed.sum(dims),
        "observation_count": lambda: observed.sum(dims),
        "paired_count": lambda: paired.sum(dims),
        "valid_weight": valid_weight,
        "Obs": obs_mean,
        "Mod": mod_mean,
        "MB": bias,
        "MAE": lambda: reduce_mean(abs(difference())),
        "MSE": mse,
        "RMSE": lambda: np.sqrt(mse()),
        "CRMSE": lambda: np.sqrt(reduce_mean((difference() - bias()) ** 2)),
        "R": pearson,
        "R2": lambda: pearson() ** 2,
        "CCC": concordance,
        "KGE": kge,
        "NSE": lambda: 1 - mse() / obs_variance().where(obs_variance() > 0),
        "NMB": nmb,
        "MdnB": lambda: error.MdnB(obs, mod, axis=dims),
        "SpearmanR": lambda: correlation.spearmanr(obs, mod, axis=dims),
        "MG": lambda: relative.MG(obs, mod, axis=dims, weights=weights),
        "VG": lambda: relative.VG(obs, mod, axis=dims, weights=weights),
    }
    # Fused two-pass kernel for the unweighted Dask-backed moment metrics.
    # Weighted and eager inputs keep the cached-helper paths above.
    if weights is None and _is_dask_backed(obs) and _is_dask_backed(mod):
        _cache: dict = {}

        def _sums():
            if "p1" not in _cache:
                _cache["p1"] = _fused_sums(obs, mod, dims)
            return _cache["p1"]

        def _centered():
            if "p2" not in _cache:
                _s = _sums()
                _den = _s["n"].where(_s["n"] > 0)
                _cache["p2"] = _fused_centered(obs, mod, dims, _s["sum_o"] / _den, _s["sum_m"] / _den)
            return _cache["p2"]

        def _den():
            return _sums()["n"].where(_sums()["n"] > 0)

        def _vars():
            _c = _centered()
            _d = _den()
            return _c["co2"] / _d, _c["cm2"] / _d, _c["cocm"] / _d

        def _pearson_fused():
            _vo, _vm, _cov = _vars()
            _sd = np.sqrt(_vo * _vm)
            return (_cov / _sd.where(_sd > 0)).clip(-1, 1)

        def _ccc_fused():
            _vo, _vm, _cov = _vars()
            _mo, _mm = _sums()["sum_o"] / _den(), _sums()["sum_m"] / _den()
            _scale = _vo + _vm + (_mm - _mo) ** 2
            return 2 * _cov / _scale.where(_scale > 0)

        def _kge_fused():
            _vo, _vm, _cov = _vars()
            _mo, _mm = _sums()["sum_o"] / _den(), _sums()["sum_m"] / _den()
            _alpha = np.sqrt(_vm / _vo.where(_vo > 0))
            _beta = _mm / _mo.where(_mo != 0)
            return 1 - np.sqrt((_pearson_fused() - 1) ** 2 + (_alpha - 1) ** 2 + (_beta - 1) ** 2)

        functions.update(
            {
                "Obs": lambda: _sums()["sum_o"] / _den(),
                "Mod": lambda: _sums()["sum_m"] / _den(),
                "MB": lambda: _sums()["sum_d"] / _den(),
                "MAE": lambda: _sums()["sum_absd"] / _den(),
                "MSE": lambda: _sums()["sum_d2"] / _den(),
                "RMSE": lambda: np.sqrt(_sums()["sum_d2"] / _den()),
                "CRMSE": lambda: np.sqrt(_centered()["cd2"] / _den()),
                "R": _pearson_fused,
                "R2": lambda: _pearson_fused() ** 2,
                "CCC": _ccc_fused,
                "KGE": _kge_fused,
                "NSE": lambda: 1 - (_sums()["sum_d2"] / _den()) / _vars()[0].where(_vars()[0] > 0),
                "NMB": lambda: (
                    100
                    * (_sums()["sum_d"] / _den())
                    / (_sums()["sum_o"] / _den()).where((_sums()["sum_o"] / _den()) != 0)
                ),
            }
        )

    result = {}
    for name in chosen:
        if name in _CATEGORICAL:
            result[name] = _CATEGORICAL[name](obs, *counts())
        elif name in _UNWEIGHTED:
            result[name] = _UNWEIGHTED[name](obs, mod, axis=dims)
        elif name in functions:
            value = functions[name]()
            if name not in {"MdnB", "SpearmanR", "MG", "VG"}:
                value = _update_history(value.assign_attrs(obs.attrs), name)
            result[name] = value
        else:
            raise ValueError(f"Unknown verification metric {name!r}.")
    return result, obs, mod, dims
