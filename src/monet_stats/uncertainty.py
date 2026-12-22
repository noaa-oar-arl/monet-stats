"""
Uncertainty quantification tools for model evaluation (Aero Protocol Compliant).
"""

import zlib
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import xarray as xr

from .utils_stats import _align_mixed_pair, _is_dask_backed, _update_history, ensure_single_chunk, lazy_quantile


def stack_for_block_bootstrap(
    data: xr.DataArray,
    keep: tuple[str, ...] = (),
    *,
    sample_dim: str = "sample",
    time_dim: str = "time",
) -> xr.DataArray:
    """Flatten sample dimensions into one **time-major** sample axis.

    A block bootstrap resamples *consecutive* observations, which is only
    meaningful if the flattened order keeps neighbourhoods together in time.
    Verification arrays are commonly multi-dimensional (``time`` x station x
    level); flattening in the array's native order can interleave times, so the
    temporal ordering is established explicitly here: ``time`` is the outermost
    dimension and the remaining dimensions follow in a stable, name-sorted
    order so two fields stacked from the same grid align element for element.

    Dimensions listed in ``keep`` are left in place (for example a model axis
    the caller intends to iterate over).

    Parameters
    ----------
    data
        Array to flatten.
    keep
        Dimensions to preserve. Typically a dimension being iterated by the
        caller rather than a sample axis.
    sample_dim
        Name of the resulting flattened dimension.
    time_dim
        Name of the temporal dimension, placed outermost.

    Returns
    -------
    xarray.DataArray
        Array with the non-``keep`` dimensions replaced by ``sample_dim``. A
        purely 1-D temporal array therefore also becomes ``sample_dim``, which is
        the axis :func:`paired_block_bootstrap` resamples. An array reduced to
        ``keep`` alone is returned unchanged (nothing left to stack).

    Examples
    --------
    >>> stacked = stack_for_block_bootstrap(paired.temperature_model)
    >>> paired_block_bootstrap(obs, stacked.sel(model="a"), stacked.sel(model="b"))

    Notes
    -----
    Fields that share sample dimensions but differ in dimension *order* are
    brought to the same order, so ``xr.align`` cannot silently mispair them.
    """
    others = [dim for dim in data.dims if dim not in keep]
    if not others:
        return data
    ordered = sorted(others, key=lambda dim: (str(dim).lower() != str(time_dim).lower(), str(dim)))
    if ordered != others:
        data = data.transpose(*ordered, *[dim for dim in data.dims if dim in keep])
    return data.stack({sample_dim: ordered})


def block_bootstrap(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    metric_func: Callable,
    n_boot: int = 1000,
    block_size: int = 1,
    dim: str = "time",
    axis: int = -1,
    confidence_level: float = 0.95,
    seed: Optional[int] = None,
    **metric_kwargs: Any,
) -> Union[Dict[str, float], xr.Dataset]:
    """
    Perform block-bootstrapping to calculate confidence intervals for a metric (Aero Protocol).

    Typical Use Cases
    -----------------
    - Calculating 95% confidence intervals for any performance metric (RMSE, Bias, etc.).
    - Accounting for temporal or spatial autocorrelation in the data.
    - Providing context for whether model improvements are statistically significant.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    mod : xarray.DataArray or numpy.ndarray
        Model or predicted values.
    metric_func : Callable
        The metric function to evaluate (e.g., MAE, RMSE).
    n_boot : int, optional
        Number of bootstrap iterations, by default 1000.
    block_size : int, optional
        Size of the blocks for bootstrapping, by default 1 (standard bootstrap).
    dim : str, optional
        Dimension along which to bootstrap (xarray only).
    axis : int, optional
        Axis along which to bootstrap (numpy only).
    confidence_level : float, optional
        Confidence level for the intervals, by default 0.95.
    seed : int, optional
        Seed for reproducible bootstrap resampling. When given, each slice
        gets a deterministic stream derived from the seed and the slice
        contents, so results are identical across runs, schedulers, and
        chunk layouts. When None (default), the global ``np.random``
        generator is used (legacy behavior; results may vary with
        scheduling/chunking on parallel backends).
    **metric_kwargs : Any
        Additional keyword arguments passed to the metric function.

    Returns
    -------
    dict or xarray.Dataset
        Mean, lower bound, and upper bound of the bootstrapped metric.
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _bootstrap_numpy(o: np.ndarray, m: np.ndarray) -> np.ndarray:
        n = o.shape[axis]
        n_blocks = n // block_size
        if n_blocks == 0:
            return np.array([np.nan] * n_boot)

        # Pre-calculate block indices
        block_indices = [np.arange(i, i + block_size) for i in range(0, n - block_size + 1)]
        n_available_blocks = len(block_indices)

        if seed is not None:
            # Deterministic per-slice stream: identical slice contents get
            # identical resamples regardless of chunking or scheduling.
            entropy = [
                seed & 0xFFFFFFFF,
                zlib.crc32(np.ascontiguousarray(o).tobytes()) & 0xFFFFFFFF,
                zlib.crc32(np.ascontiguousarray(m).tobytes()) & 0xFFFFFFFF,
            ]
            rng = np.random.default_rng(np.random.SeedSequence(entropy))
            choice = rng.choice
        else:
            choice = np.random.choice

        boot_metrics = []
        for _ in range(n_boot):
            # Sample blocks with replacement
            idx = choice(n_available_blocks, n_blocks)
            sample_idx = np.concatenate([block_indices[i] for i in idx])

            # Slice along the bootstrap axis
            o_boot = np.take(o, sample_idx, axis=axis)
            m_boot = np.take(m, sample_idx, axis=axis)

            boot_metrics.append(metric_func(o_boot, m_boot, **metric_kwargs))

        return np.array(boot_metrics)

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        xdim = dim if dim in obs.dims else obs.dims[axis]
        obs = ensure_single_chunk(obs, xdim)
        mod = ensure_single_chunk(mod, xdim)

        res = xr.apply_ufunc(
            _bootstrap_numpy,
            obs,
            mod,
            input_core_dims=[[xdim], [xdim]],
            output_core_dims=[["bootstrap"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"output_sizes": {"bootstrap": n_boot}},
        )

        # Calculate percentiles for confidence intervals; skipna=True (default)
        # ensures any NaN bootstrap samples (e.g., from degenerate blocks) are ignored
        alpha = (1 - confidence_level) / 2
        res_mean = res.mean(dim="bootstrap", skipna=True)
        # One quantile pass for both bounds instead of two.
        qres = lazy_quantile(res, [alpha, 1 - alpha], dim="bootstrap", skipna=True)
        res_low = qres.sel(quantile=alpha).drop_vars("quantile", errors="ignore")
        res_high = qres.sel(quantile=1 - alpha).drop_vars("quantile", errors="ignore")

        ds = xr.Dataset({"mean": res_mean, "lower": res_low, "upper": res_high})
        return _update_history(ds, f"Block-Bootstrap ({metric_func.__name__}, n={n_boot})")

    # NumPy path
    boot_samples = _bootstrap_numpy(np.asarray(obs), np.asarray(mod))
    alpha = (1 - confidence_level) / 2
    return {
        "mean": float(np.nanmean(boot_samples)),
        "lower": float(np.nanquantile(boot_samples, alpha)),
        "upper": float(np.nanquantile(boot_samples, 1 - alpha)),
    }


def paired_block_bootstrap(
    obs: xr.DataArray,
    forecast: xr.DataArray,
    control: xr.DataArray,
    *,
    metric: Union[str, Callable] = "RMSE",
    n_boot: int = 1000,
    block_size: int = 1,
    dim: str = "time",
    confidence_level: float = 0.95,
    seed: Union[int, None] = None,
    direction: str = "lower",
    target: float | None = None,
    min_pairs: int = 2,
) -> xr.Dataset:
    """Estimate paired score differences and direction-aware uncertainty.

    Use the same overlapping blocks of initialization dates for both models.
    Each resample contains floor(N / block_size) complete blocks. Non-finite
    triplets are omitted. A custom callable receives two finite NumPy vectors.

    significance_strength is a bootstrap sign-confidence measure from 0 to 1,
    computed from the fraction of bootstrap differences on either side of zero,
    with an add-one correction.
    It is useful for visual tiers, but is not a calibrated p-value.


    Returns an xarray.Dataset with raw metric differences, forecast/control
    scores, direction-adjusted loss differences and bounds, paired and valid
    resample counts, significance strength, availability status and reason.
    """
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")
    if direction not in {"lower", "higher", "target"}:
        raise ValueError("direction must be lower, higher, or target")
    if direction == "target" and (target is None or not np.isfinite(target)):
        raise ValueError("target direction requires a finite target")
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, (int, np.integer)) or min_pairs < 2:
        raise ValueError("min_pairs must be an integer of at least 2")
    _, forecast = _align_mixed_pair(obs, forecast)
    _, control = _align_mixed_pair(obs, control)
    obs, forecast, control = xr.align(obs, forecast, control, join="inner", copy=False)
    obs, forecast, control = xr.broadcast(obs, forecast, control)
    common = np.isfinite(obs) & np.isfinite(forecast) & np.isfinite(control)
    obs, forecast, control = (field.where(common).astype("float64") for field in (obs, forecast, control))
    if dim not in obs.dims:
        raise ValueError(f"dim={dim!r} must name a shared sample dimension")
    n = obs.sizes[dim]
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or not 1 <= block_size <= n:
        raise ValueError("Require 1 <= block_size <= the number of samples.")
    _RUST_BOOT_METRICS = ("MB", "MAE", "MSE", "RMSE", "R", "PEARSONR", "R2", "NSE", "KGE", "CCC", "NMB", "NME")
    if not callable(metric) and str(metric).upper() not in _RUST_BOOT_METRICS:
        raise ValueError("metric must be MB, MAE, MSE, RMSE (or R, R2, NSE, KGE, CCC, NMB, NME), or a callable.")
    if callable(metric) and n * n_boot > 10_000_000:
        raise ValueError("The requested custom-metric bootstrap exceeds 10 million sampled values per series.")

    rng = np.random.default_rng(seed)
    starts = rng.integers(n - block_size + 1, size=(n_boot, n // block_size), dtype=np.int64)
    alpha = (1 - confidence_level) / 2
    count = obs.notnull().sum(dim)

    def directional_confidence(differences):
        """Bootstrap sign confidence (1 - empirical two-sided p approximation)."""
        differences = np.asarray(differences)
        differences = differences[np.isfinite(differences)]
        if differences.size == 0:
            return np.nan
        below = (np.count_nonzero(differences <= 0) + 1) / (differences.size + 1)
        above = (np.count_nonzero(differences >= 0) + 1) / (differences.size + 1)
        return 1.0 - min(1.0, 2.0 * min(below, above))

    def quantile_bounds(differences):
        finite = np.asarray(differences)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return np.nan, np.nan
        return tuple(np.quantile(finite, [alpha, 1 - alpha]))

    from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

    native = not callable(metric) and has_rust_core() and rust_core.get_bootstrap_metric_code(str(metric)) is not None
    metric_label = str(metric)
    metric_name = metric_label.upper()
    if not callable(metric):
        metric_name = metric_name.replace("PEARSONR", "R")
        if metric_name in {"MB", "MAE", "MSE", "RMSE"}:
            metric = metric_name
        elif not native:
            from . import correlation_metrics, efficiency_metrics, relative_metrics

            metric = {
                "R": correlation_metrics.pearsonr,
                "R2": correlation_metrics.R2,
                "NSE": efficiency_metrics.NSE,
                "KGE": correlation_metrics.KGE,
                "CCC": correlation_metrics.CCC,
                "NMB": relative_metrics.NMB,
                "NME": relative_metrics.NME,
            }[metric_name]
    if native:
        m_code = int(rust_core.get_bootstrap_metric_code(str(metric)))
        is_d = _is_dask_backed(obs) or _is_dask_backed(forecast) or _is_dask_backed(control)
        tgt_opt = float(target) if direction == "target" else None

        def _pbb_rust(ob, fb, cb, target_value=tgt_opt):
            n_t = ob.shape[-1]
            o_s = ob.shape[:-1]
            no = int(np.prod(o_s, dtype=int)) if o_s else 1
            res9 = rust_core.paired_block_bootstrap_f64(
                np.ascontiguousarray(ob, dtype=np.float64).reshape(no, n_t),
                np.ascontiguousarray(fb, dtype=np.float64).reshape(no, n_t),
                np.ascontiguousarray(cb, dtype=np.float64).reshape(no, n_t),
                m_code,
                int(n_boot),
                int(block_size),
                float(confidence_level),
                starts,
                int(min_pairs),
                allow_rayon_in_task(is_d),
                target_value,
            )
            return tuple(res9[:, k].reshape(o_s) if o_s else np.asarray(res9[0, k]) for k in range(9))

        (
            original,
            forecast_score,
            control_score,
            lower,
            upper,
            significance_strength,
            resample_count,
            count_r,
            target_orig,
        ) = xr.apply_ufunc(
            _pbb_rust,
            *(ensure_single_chunk(field, dim) for field in (obs, forecast, control)),
            input_core_dims=[[dim]] * 3,
            output_core_dims=[[]] * 9,
            dask="parallelized",
            output_dtypes=[float] * 9,
        )
        count = count_r.astype(int)
        if direction == "target":
            loss_interval = (target_orig, lower, upper)
            _, _, _, lower, upper, _, _, _, _ = xr.apply_ufunc(
                lambda o, f, c: _pbb_rust(o, f, c, None),
                *(ensure_single_chunk(field, dim) for field in (obs, forecast, control)),
                input_core_dims=[[dim]] * 3,
                output_core_dims=[[]] * 9,
                dask="parallelized",
                output_dtypes=[float] * 9,
            )
    elif callable(metric):

        def interval(o, f, c):
            def delta(indices):
                o_sample, f_sample, c_sample = o[indices], f[indices], c[indices]
                valid = np.isfinite(o_sample) & np.isfinite(f_sample) & np.isfinite(c_sample)
                if valid.sum() < min_pairs:
                    return np.nan
                return metric(o_sample[valid], f_sample[valid]) - metric(o_sample[valid], c_sample[valid])

            valid = np.isfinite(o) & np.isfinite(f) & np.isfinite(c)
            forecast_score = metric(o[valid], f[valid]) if valid.sum() >= min_pairs else np.nan
            control_score = metric(o[valid], c[valid]) if valid.sum() >= min_pairs else np.nan
            original = forecast_score - control_score
            differences = np.array([delta((start[:, None] + np.arange(block_size)).ravel()) for start in starts])
            low, high = quantile_bounds(differences)
            return (
                original,
                forecast_score,
                control_score,
                low,
                high,
                directional_confidence(differences),
                np.count_nonzero(np.isfinite(differences)),
            )

        original, forecast_score, control_score, lower, upper, significance_strength, resample_count = xr.apply_ufunc(
            interval,
            *(ensure_single_chunk(field, dim) for field in (obs, forecast, control)),
            input_core_dims=[[dim]] * 3,
            output_core_dims=[[]] * 7,
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float] * 7,
        )
    else:
        errors = xr.Dataset({"forecast": forecast - obs, "control": control - obs})
        if metric == "MAE":
            errors = abs(errors)
        elif metric in ("MSE", "RMSE"):
            errors = errors**2

        def finish(values):
            return np.sqrt(values) if metric == "RMSE" else values

        forecast_score = finish(errors.forecast.mean(dim))
        control_score = finish(errors.control.mean(dim))
        original = forecast_score - control_score
        partials = errors.fillna(0).assign(count=obs.notnull().astype(float))
        totals = partials.rolling({dim: block_size}).sum().isel({dim: slice(block_size - 1, None)})

        def interval(f, c, n_valid):
            # Process resamples in bounded batches to avoid a bootstrap-by-time output array.
            differences = np.empty(n_boot)
            for begin in range(0, n_boot, 64):
                indices = starts[begin : begin + 64]
                denominator = n_valid[indices].sum(axis=-1)
                denominator = np.where(denominator >= min_pairs, denominator, np.nan)
                first = finish(f[indices].sum(axis=-1) / denominator)
                second = finish(c[indices].sum(axis=-1) / denominator)
                differences[begin : begin + len(indices)] = first - second
            return (
                *quantile_bounds(differences),
                directional_confidence(differences),
                np.count_nonzero(np.isfinite(differences)),
            )

        lower, upper, significance_strength, resample_count = xr.apply_ufunc(
            interval,
            *(ensure_single_chunk(totals[name], dim) for name in ("forecast", "control", "count")),
            input_core_dims=[[dim]] * 3,
            output_core_dims=[[]] * 4,
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float] * 4,
        )
    sign = -1 if direction == "higher" else 1
    loss_difference = sign * original
    loss_lower, loss_upper = sign * lower, sign * upper
    if direction == "target" and native:
        loss_difference, loss_lower, loss_upper = loss_interval
    elif direction == "target":

        def target_interval(o, f, c):
            def score(observations, values):
                if metric == "MB":
                    value = np.mean(values - observations)
                elif metric == "MAE":
                    value = np.mean(np.abs(values - observations))
                elif metric in ("MSE", "RMSE"):
                    value = np.mean((values - observations) ** 2)
                    if metric == "RMSE":
                        value = np.sqrt(value)
                else:
                    value = metric(observations, values)
                return abs(value - target)

            valid = np.isfinite(o) & np.isfinite(f) & np.isfinite(c)
            if valid.sum() < min_pairs:
                return np.nan, np.nan, np.nan, np.nan, 0
            original_loss = score(o[valid], f[valid]) - score(o[valid], c[valid])
            sampled = []
            for starts_for_sample in starts:
                idx = (starts_for_sample[:, None] + np.arange(block_size)).ravel()
                idx = idx[idx < len(o)]
                sample_valid = np.isfinite(o[idx]) & np.isfinite(f[idx]) & np.isfinite(c[idx])
                if sample_valid.sum() < min_pairs:
                    sampled.append(np.nan)
                    continue
                sample_idx = idx[sample_valid]
                sampled.append(score(o[sample_idx], f[sample_idx]) - score(o[sample_idx], c[sample_idx]))
            lo, hi = quantile_bounds(sampled)
            return (
                original_loss,
                lo,
                hi,
                directional_confidence(np.asarray(sampled)),
                np.count_nonzero(np.isfinite(sampled)),
            )

        loss_difference, loss_lower, loss_upper, significance_strength, resample_count = xr.apply_ufunc(
            target_interval,
            *(ensure_single_chunk(v, dim) for v in (obs, forecast, control)),
            input_core_dims=[[dim]] * 3,
            output_core_dims=[[]] * 5,
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float] * 5,
        )
    low_bound, high_bound = (
        xr.where(loss_lower <= loss_upper, loss_lower, loss_upper),
        xr.where(loss_lower <= loss_upper, loss_upper, loss_lower),
    )
    enough_pairs = count >= min_pairs
    enough_resamples = resample_count >= 2
    finite_scores = np.isfinite(forecast_score) & np.isfinite(control_score) & np.isfinite(loss_difference)
    finite_interval = np.isfinite(low_bound) & np.isfinite(high_bound)
    available = enough_pairs & enough_resamples & finite_scores & finite_interval
    status = xr.where(available, "available", "unavailable")
    reason = xr.where(
        ~enough_pairs,
        "insufficient_pairs",
        xr.where(
            ~enough_resamples,
            "insufficient_valid_resamples",
            xr.where(~finite_scores, "nonfinite_score", xr.where(~finite_interval, "nonfinite_interval", "available")),
        ),
    )
    result = xr.Dataset(
        {
            "difference": original,
            "lower": lower,
            "upper": upper,
            "paired_count": count,
            "forecast_score": forecast_score,
            "control_score": control_score,
            "resample_count": resample_count,
            "availability_reason": reason,
            "significance_strength": significance_strength,
            "loss_difference": loss_difference,
            "loss_lower": low_bound,
            "loss_upper": high_bound,
            "status": status,
        }
    )
    result.attrs.update(
        method="paired_block_bootstrap",
        metric=metric_label,
        model_order=("forecast", "control"),
        direction=direction,
        target=target,
        confidence_level=confidence_level,
        n_boot=n_boot,
        block_size=block_size,
        seed=seed,
        min_pairs=min_pairs,
        significance_strength_method="bootstrap directional support with add-one correction",
    )
    return _update_history(result, "Paired block bootstrap")
