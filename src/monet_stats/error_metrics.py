"""
Error Metrics for Model Evaluation
"""

from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import xarray as xr

from .utils_stats import (
    _align_mixed_pair,
    _finite_pairs,
    _ioa_sums,
    _is_dask_backed,
    _nanmask_inputs,
    _numpy_axis,
    _prepare_weights,
    _resolve_axis_to_dim,
    _update_history,
    circlebias,
    lazy_quantile,
    matchmasks,
)

__all__ = [
    "STDO",
    "STDP",
    "MNB",
    "MNE",
    "MdnNB",
    "MdnNE",
    "NMdnGE",
    "NO",
    "NOP",
    "NP",
    "MO",
    "MP",
    "MdnO",
    "MdnP",
    "RM",
    "RMdn",
    "MB",
    "MdnB",
    "WDMB",
    "WDMB_m",
    "WDMdnB",
    "MSE",
    "MAE",
    "MedAE",
    "CRMSE",
    "MAPE",
    "sMAPE",
    "NRMSE",
    "MASE",
    "MASEm",
    "RMSPE",
    "MAPEm",
    "sMAPEm",
    "NSC",
    "NSE_alpha",
    "NSE_beta",
    "MAE_m",
    "MedAE_m",
    "RMSE",
    "RMSE_m",
    "IOA",
    "IOA_m",
    "MAPE_mod",
    "MASE_mod",
    "RMSE_norm",
    "MAE_norm",
    "bias_fraction",
    "NMSE",
    "LOG_ERROR",
    "COE",
    "VOLUMETRIC_ERROR",
    "CORR_INDEX",
    "FAC2",
    "RMSLE",
]

############################################################
# 1. Basic Error Metrics
############################################################


def STDO(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Standard deviation of Observation Errors (obs - mod).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the standard deviation.
        If None, computes over all axes.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Standard deviation of (observation - model) errors.
        Returns 0.0 for perfect agreement.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import STDO
    >>> obs = np.array([1.0, 2.0, 3.0])
    >>> mod = np.array([1.1, 1.9, 3.2])
    >>> STDO(obs, mod)
    0.1247219128924647
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("STDO",), dim=axis)["STDO"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "STDO")
        obs, mod = _finite_pairs(obs, mod)
        errors = obs - mod
        dim = _resolve_axis_to_dim(obs, axis)
        result = errors.std(dim=dim, keep_attrs=True)
        return _update_history(result, "STDO")

    # Fallback to numpy-compatible logic
    errors = np.subtract(obs, mod)
    result = np.ma.std(np.ma.masked_invalid(errors), axis=axis)
    if hasattr(result, "item") and np.ndim(result) == 0:
        return np.nan if np.ma.is_masked(result) else result.item()
    return result


def STDP(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Standard deviation of Prediction Errors (mod - obs).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the standard deviation.
        If None, computes over all axes.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Standard deviation of (model - observation) errors.
        Returns 0.0 for perfect agreement.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import STDP
    >>> obs = np.array([1.0, 2.0, 3.0])
    >>> mod = np.array([1.1, 1.9, 3.2])
    >>> STDP(obs, mod)
    0.1247219128924647
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("STDP",), dim=axis)["STDP"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "STDP")
        obs, mod = _finite_pairs(obs, mod)
        errors = mod - obs
        dim = _resolve_axis_to_dim(obs, axis)
        result = errors.std(dim=dim, keep_attrs=True)
        return _update_history(result, "STDP")

    # Fallback to numpy-compatible logic
    errors = np.subtract(mod, obs)
    result = np.ma.std(np.ma.masked_invalid(errors), axis=axis)
    if hasattr(result, "item") and np.ndim(result) == 0:
        return np.nan if np.ma.is_masked(result) else result.item()
    return result


def MNB(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Normalized Bias (%).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the bias.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean normalized bias (percent).

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([1.1, 2.2, 3.3])
    >>> MNB(obs, mod)
    10.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("MNB",), dim=axis)["MNB"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "MNB")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = ((mod - obs) / obs).mean(dim=dim, keep_attrs=True) * 100.0
        return _update_history(result, "MNB")
    else:
        diff = np.asanyarray(mod) - np.asanyarray(obs)
        if diff.size == 0:
            return np.nan
        result = np.ma.masked_invalid(diff / obs).mean(axis=axis) * 100.0
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def MNE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Normalized Gross Error (%).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean normalized gross error (percent).

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([1.1, 1.8, 3.3])
    >>> MNE(obs, mod)
    10.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("MNE",), dim=axis)["MNE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "MNE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = (abs(mod - obs) / obs).mean(dim=dim, keep_attrs=True) * 100.0
        return _update_history(result, "MNE")
    else:
        diff = np.asanyarray(mod) - np.asanyarray(obs)
        if diff.size == 0:
            return np.nan
        result = np.ma.masked_invalid(np.ma.abs(diff) / obs).mean(axis=axis) * 100.0
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def MdnNB(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Median Normalized Bias (%).

    Typical Use Cases
    -----------------
    - Assessing the central tendency of model bias relative to observations,

      less sensitive to outliers than mean.
    - Useful for robust model evaluation in the presence of skewed or non-normal
      error distributions.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the bias.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median normalized bias (percent).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = (mod - obs) / obs
        result = lazy_quantile(diff, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore") * 100.0
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "MdnNB")
    else:
        result = np.ma.median(np.ma.masked_invalid((mod - obs) / obs), axis=axis) * 100.0
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def MdnNE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Median Normalized Gross Error (%).

    Typical Use Cases
    -----------------
    - Evaluating the typical magnitude of model errors relative to observations,
      robust to outliers.
    - Useful for summarizing error magnitude in non-Gaussian or heavy-tailed
      error distributions.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median normalized gross error (percent).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = abs(mod - obs) / obs
        result = lazy_quantile(diff, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore") * 100.0
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "MdnNE")
    else:
        result = np.ma.median(np.ma.masked_invalid(np.ma.abs(mod - obs) / obs), axis=axis) * 100.0
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def NMdnGE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Normalized Median Gross Error (%).

    Typical Use Cases
    -----------------
    - Comparing the typical (median) error magnitude, normalized by the mean
      observation, for robust model evaluation.
    - Useful for inter-comparison of model performance across sites or variables
      with different scales.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Normalized median gross error (percent).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import NMdnGE
    >>> obs = np.array([1, 2, 3, 4, 100])
    >>> mod = np.array([1.1, 2.1, 3.1, 4.1, 105])
    >>> NMdnGE(obs, mod)
    0.45454545454545453
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = abs(mod - obs)
        result = (lazy_quantile(diff, 0.5, dim=dim).drop_vars("quantile", errors="ignore") / obs.mean(dim=dim)) * 100.0
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "NMdnGE")
    else:
        result = (
            np.ma.masked_invalid(
                np.ma.median(np.ma.masked_invalid(np.ma.abs(mod - obs)), axis=axis)
                / np.ma.mean(_nanmask_inputs(obs, mod)[0], axis=axis)
            )
            * 100.0
        )
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def NO(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Optional[Union[np.ndarray, xr.DataArray]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[int, np.ndarray, xr.DataArray]:
    """
    N Observations (#).

    Typical Use Cases
    -----------------
    - Counting the number of valid (non-masked) observations in a dataset.
    - Used to report sample size for statistical summaries and model evaluation.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray, optional
        Model predicted values (not used for NO but included for signature matching).
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to count.

    Returns
    -------
    int, numpy.ndarray, or xarray.DataArray
        Number of valid observations.
    """
    if hasattr(obs, "chunks") and not isinstance(obs, xr.DataArray):
        obs = xr.DataArray(obs, dims=[f"dim_{i}" for i in range(np.ndim(obs))])
    if isinstance(obs, xr.DataArray):
        dim = _resolve_axis_to_dim(obs, axis)
        return obs.where(np.isfinite(obs)).count(dim=dim)
    else:
        # Resolve string axes via the (unused) mod DataArray's dims when available.
        np_axis = _numpy_axis(mod, axis)
        result = (~np.ma.getmaskarray(np.ma.masked_invalid(obs))).sum(axis=np_axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def NOP(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[int, np.ndarray, xr.DataArray]:
    """
    N Observations/Prediction Pairs (#).

    Typical Use Cases
    -----------------
    - Counting the number of valid observation-prediction pairs for paired
      statistical analysis.
    - Used to ensure sample size consistency in paired model evaluation metrics.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to count.

    Returns
    -------
    int, numpy.ndarray, or xarray.DataArray
        Number of valid pairs.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("NOP",), dim=axis)["NOP"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "NOP")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        # To get pairs where BOTH are not NaN:
        mask = obs.notnull() & mod.notnull()
        return mask.sum(dim=dim)
    else:
        obsc, modc = matchmasks(obs, mod)
        result = (~np.ma.getmaskarray(obsc)).sum(axis=axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def NP(
    obs: Optional[Union[np.ndarray, xr.DataArray]] = None,
    mod: Union[np.ndarray, xr.DataArray] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[int, np.ndarray, xr.DataArray]:
    """
    N Predictions (#).

    Typical Use Cases
    -----------------
    - Counting the number of valid (non-masked) model predictions in a dataset.
    - Used to report sample size for model output and for filtering invalid
      predictions.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray, optional
        Observed values (not used for NP but included for signature matching).

    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to count.

    Returns
    -------
    int, numpy.ndarray, or xarray.DataArray
        Number of valid predictions.
    """
    if hasattr(mod, "chunks") and not isinstance(mod, xr.DataArray):
        mod = xr.DataArray(mod, dims=[f"dim_{i}" for i in range(np.ndim(mod))])
    if isinstance(mod, xr.DataArray):
        dim = _resolve_axis_to_dim(mod, axis)
        return mod.where(np.isfinite(mod)).count(dim=dim)
    else:
        np_axis = _numpy_axis(obs, axis)
        result = (~np.ma.getmaskarray(np.ma.masked_invalid(mod))).sum(axis=np_axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def MO(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Error (MO) - Mean of (model - observation).

    Typical Use Cases
    -----------------
    - Quantifying the average bias between model predictions and observations.
    - Used in model evaluation to assess systematic errors.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the mean error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean error (model - observation) in observation units.
        Returns 0.0 for perfect agreement.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MO
    >>> obs = np.array([1, 2, 3, 4, 5])
    >>> mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
    >>> MO(obs, mod)
    0.1
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("MO",), dim=axis)["MO"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "MO")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = (mod - obs).mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MO")
    else:
        result = np.ma.mean(np.ma.masked_invalid(np.subtract(mod, obs)), axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MP(
    obs: Optional[Union[np.ndarray, xr.DataArray]] = None,
    mod: Union[np.ndarray, xr.DataArray] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Predictions (model unit).

    Typical Use Cases
    -----------------
    - Calculating the average value of model predictions for baseline or
      climatological reference.
    - Used in normalization, anomaly calculation, and summary statistics for
      model output.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray, optional
        Observed values (not used for MP but included for signature matching).
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the mean.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean of predictions.
    """
    if hasattr(mod, "chunks") and not isinstance(mod, xr.DataArray):
        mod = xr.DataArray(mod, dims=[f"dim_{i}" for i in range(np.ndim(mod))])
    if isinstance(mod, xr.DataArray):
        dim = _resolve_axis_to_dim(mod, axis)
        result = mod.where(np.isfinite(mod)).mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MP")
    else:
        result = np.ma.mean(np.ma.masked_invalid(mod), axis=_numpy_axis(obs, axis))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MdnO(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Median Error (MdnO) - Median of (model - observation).

    Typical Use Cases
    -----------------
    - Quantifying the typical bias between model predictions and observations,
      robust to outliers.
    - Used in robust model evaluation for non-parametric error assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the median error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median error (model - observation) in observation units.
        Returns 0.0 for perfect agreement.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MdnO
    >>> obs = np.array([1, 2, 3, 4, 5])
    >>> mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
    >>> MdnO(obs, mod)
    0.1
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = mod - obs
        result = lazy_quantile(diff, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore")
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "MdnO")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        result = np.ma.median(m_ - o_, axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MdnP(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Median Error (MdnP) - Median of (model - observation).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the median error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median error (model - observation) in model units.
        Returns 0.0 for perfect agreement.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = mod - obs
        result = lazy_quantile(diff, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore")
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "MdnP")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        result = np.ma.median(m_ - o_, axis=axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def RM(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Root Mean Error (RM) - Root of mean squared error.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Root of mean squared error (observation units).
        Returns 0.0 for perfect agreement.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("RM",), dim=axis)["RM"]

            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "RM")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        result = np.sqrt(((obs - mod) ** 2).mean(dim=dim, keep_attrs=True))
        return _update_history(result, "RM")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        result = np.ma.sqrt(np.ma.mean((o_ - m_) ** 2, axis=axis))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def RMdn(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Root Median Error (RMdn) - Root of median squared error.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Root of median squared error (observation units).
        Returns 0.0 for perfect agreement.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff_sq = (obs - mod) ** 2
        result = np.sqrt(lazy_quantile(diff_sq, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore"))
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "RMdn")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        squared_errors = (o_ - m_) ** 2
        result = np.ma.sqrt(np.ma.median(squared_errors, axis=axis))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def _use_compact_error_reduction(obs, mod, dim, weights):
    """Prefer Xarray for Dask reductions that would transpose spatial blocks."""
    if not any(_is_dask_backed(field) for field in (obs, mod, weights)):
        return isinstance(obs.data, np.ndarray) and isinstance(mod.data, np.ndarray)
    dims = (dim,) if isinstance(dim, str) else tuple(dim)
    return bool(dims) and obs.dims == mod.dims and obs.dims[-len(dims) :] == dims


def MB(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    weights: Optional[Union[np.ndarray, xr.DataArray]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Bias (MB).

    Typical Use Cases
    -----------------
    - Quantifying the average difference between model and observations.
    - Identifying systematic over- or under-estimation in model predictions.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the mean bias.
    weights : numpy.ndarray or xarray.DataArray, optional
        Weights to apply to the mean. If provided, computes a weighted mean.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean bias value(s) = mean(model - observation).
        Positive values indicate model overestimation.

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> obs = xr.DataArray([1.0, 2.0], dims="lat", coords={"lat": [0, 45]})
    >>> mod = xr.DataArray([1.1, 2.2], dims="lat", coords={"lat": [0, 45]})
    >>> weights = np.cos(np.deg2rad(obs.lat))
    >>> MB(obs, mod, weights=weights)
    <xarray.DataArray ()>
    array(0.17071068)
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        dim = _resolve_axis_to_dim(obs, axis)
        if has_rust_core() and _use_compact_error_reduction(obs, mod, dim, weights):
            out = execute_plan(
                obs, mod, metrics=("MB",), dim=None if axis is None else dim, weights=weights, standalone_error="MB"
            )["MB"]
            return _update_history(out.assign_attrs(obs.attrs), "MB" if weights is None else "Weighted MB")
        obs, mod = _finite_pairs(obs, mod)
        diff = mod - obs
        if weights is not None:
            result = diff.weighted(_prepare_weights(weights, obs, join="inner")).mean(dim=dim, keep_attrs=True)
            return _update_history(result, "Weighted MB")
        result = diff.mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MB")
    else:
        diff = np.asanyarray(mod) - np.asanyarray(obs)
        if diff.size == 0:
            return np.nan
        if weights is not None:
            result = np.ma.average(np.ma.masked_invalid(diff), axis=axis, weights=weights)
        else:
            result = np.ma.mean(np.ma.masked_invalid(diff), axis=axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def MdnB(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Median Bias (MdnB).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the median bias.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median bias value(s) = median(model - observation).
        Positive values indicate model overestimation.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = mod - obs
        result = lazy_quantile(diff, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore")
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "MdnB")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        result = np.ma.median(m_ - o_, axis=axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def WDMB(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Mean Bias (WDMB).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).
    mod : numpy.ndarray or xarray.DataArray
        Model predicted wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the mean bias.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean wind direction bias (degrees).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("WDMB",), dim=axis)["WDMB"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "WDMB")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        result = circlebias(mod - obs).mean(dim=dim, keep_attrs=True)
        return _update_history(result, "WDMB")
    else:
        result = np.ma.mean(np.ma.masked_invalid(circlebias(np.subtract(mod, obs))), axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


WDMB_m = WDMB


def WDMdnB(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Wind Direction Median Bias (WDMdnB).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed wind direction values (degrees).

    mod : numpy.ndarray or xarray.DataArray
        Model predicted wind direction values (degrees).
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the median bias.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median wind direction bias (degrees).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff = circlebias(mod - obs)
        result = lazy_quantile(diff, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore")
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "WDMdnB")
    else:
        result = np.ma.median(np.ma.masked_invalid(circlebias(np.subtract(mod, obs))), axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MSE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    weights: Optional[Union[np.ndarray, xr.DataArray]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Squared Error (MSE).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the error.
    weights : numpy.ndarray or xarray.DataArray, optional
        Weights to apply to the mean. If provided, computes a weighted mean.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean squared error.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MSE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> MSE(obs, mod)
    0.6666666666666666
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        dim = _resolve_axis_to_dim(obs, axis)
        if has_rust_core() and _use_compact_error_reduction(obs, mod, dim, weights):
            out = execute_plan(
                obs,
                mod,
                metrics=("MSE",),
                dim=None if axis is None else dim,
                weights=weights,
                standalone_error="MSE",
            )["MSE"]
            return _update_history(out.assign_attrs(obs.attrs), "MSE" if weights is None else "Weighted MSE")
        obs, mod = _finite_pairs(obs, mod)
        diff_sq = (mod - obs) ** 2
        if weights is not None:
            result = diff_sq.weighted(_prepare_weights(weights, obs, join="inner")).mean(dim=dim, keep_attrs=True)
            return _update_history(result, "Weighted MSE")
        result = diff_sq.mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MSE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        diff_sq = (mod_m - obs_m) ** 2
        if diff_sq.count() == 0:
            return np.nan
        if weights is not None:
            result = np.ma.average(diff_sq, axis=axis, weights=weights)
        else:
            result = np.ma.mean(diff_sq, axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MAE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    weights: Optional[Union[np.ndarray, xr.DataArray]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Absolute Error (MAE).

    Typical Use Cases
    -----------------
    - Quantifying the average magnitude of errors between model and observations,
      regardless of direction.
    - Used in model evaluation, forecast verification, and regression analysis.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MAE.
    weights : numpy.ndarray or xarray.DataArray, optional
        Weights to apply to the mean. If provided, computes a weighted mean.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean absolute error.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MAE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> MAE(obs, mod)
    0.6666666666666666
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        dim = _resolve_axis_to_dim(obs, axis)
        if has_rust_core() and _use_compact_error_reduction(obs, mod, dim, weights):
            out = execute_plan(
                obs,
                mod,
                metrics=("MAE",),
                dim=None if axis is None else dim,
                weights=weights,
                standalone_error="MAE",
            )["MAE"]
            return _update_history(out.assign_attrs(obs.attrs), "MAE" if weights is None else "Weighted MAE")
        obs, mod = _finite_pairs(obs, mod)
        diff_abs = abs(mod - obs)
        if weights is not None:
            result = diff_abs.weighted(_prepare_weights(weights, obs, join="inner")).mean(dim=dim, keep_attrs=True)
            return _update_history(result, "Weighted MAE")
        result = diff_abs.mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MAE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        diff_abs = np.ma.abs(mod_m - obs_m)
        if diff_abs.count() == 0:
            return np.nan
        if weights is not None:
            result = np.ma.average(diff_abs, axis=axis, weights=weights)
        else:
            result = np.ma.mean(diff_abs, axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MedAE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Median Absolute Error (MedAE).

    Typical Use Cases
    -----------------
    - Evaluating the typical magnitude of errors, robust to outliers and
      non-normal error distributions.
    - Used in robust regression, model evaluation, and forecast verification.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MedAE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Median absolute error.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MedAE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> MedAE(obs, mod)
    1.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dim = list(obs.dims)
        diff_abs = abs(mod - obs)
        result = lazy_quantile(diff_abs, 0.5, dim=dim, keep_attrs=True).drop_vars("quantile", errors="ignore")
        result.attrs.update({k: v for k, v in obs.attrs.items() if k not in result.attrs})
        return _update_history(result, "MedAE")
    else:
        result = np.ma.median(np.ma.masked_invalid(np.ma.abs(np.subtract(mod, obs))), axis=axis)
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def CRMSE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Centered Root Mean Square Error (CRMSE).

    Typical Use Cases
    -----------------
    - Quantifying the error between anomalies (deviations from mean) of model
      and observations.
    - Used in Taylor diagrams, model evaluation, and forecast verification.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray

        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute CRMSE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Centered root mean square error.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import CRMSE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> CRMSE(obs, mod)
    0.4714045207910317
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("CRMSE",), dim=axis)["CRMSE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "CRMSE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        o_ = obs - obs.mean(dim=dim)
        m_ = mod - mod.mean(dim=dim)
        result = ((m_ - o_) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        return _update_history(result, "CRMSE")
    else:
        o_m, m_m = _nanmask_inputs(obs, mod)
        o_ = o_m - np.ma.mean(o_m, axis=axis, keepdims=True)
        m_ = m_m - np.ma.mean(m_m, axis=axis, keepdims=True)
        result = np.ma.sqrt(np.ma.mean(np.ma.abs(m_ - o_) ** 2, axis=axis))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MAPE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Absolute Percentage Error (MAPE).

    Typical Use Cases
    -----------------
    - Quantifying the average relative error between model and observations
      as a percentage.
    - Used in time series forecasting, regression, and model evaluation for
      percentage-based error assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MAPE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean absolute percentage error (in percent).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MAPE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> MAPE(obs, mod)
    50.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("MAPE",), dim=axis)["MAPE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "MAPE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = (100 * abs(mod - obs) / abs(obs)).mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MAPE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (100 * np.ma.abs(mod_m - obs_m) / np.ma.abs(obs_m)).mean(axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def sMAPE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Symmetric Mean Absolute Percentage Error (sMAPE).

    Typical Use Cases
    -----------------
    - Quantifying the average relative error between model and observations,
      normalized by their mean.
    - Used in time series forecasting, regression, and model evaluation for
      percentage-based error assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute sMAPE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Symmetric mean absolute percentage error (in percent).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import sMAPE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> sMAPE(obs, mod)
    28.57142857142857
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("SMAPE",), dim=axis)["SMAPE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "sMAPE")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        result = (200 * abs(mod - obs) / (abs(mod) + abs(obs))).mean(dim=dim, keep_attrs=True)
        return _update_history(result, "sMAPE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.ma.abs(mod_m) + np.ma.abs(obs_m)
            result = (200 * np.ma.abs(mod_m - obs_m) / denom).mean(axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def NRMSE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Normalized Root Mean Square Error (NRMSE).

    Typical Use Cases
    -----------------
    - Quantifying the relative error between model and observations, normalized
      by the range of observations.
    - Used in model evaluation to compare performance across different variables
      or sites with different scales.
    - Provides dimensionless error metric for cross-comparison.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute NRMSE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Normalized root mean square error (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import NRMSE
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> NRMSE(obs, mod)
    0.4714045207910317
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("NRMSE",), dim=axis)["NRMSE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "NRMSE")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        rmse = ((mod - obs) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        obs_range = obs.max(dim=dim) - obs.min(dim=dim)
        result = xr.where(obs_range == 0, 0, rmse / obs_range)
        return _update_history(result, "NRMSE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        if obs_m.count() == 0:
            return np.nan
        rmse = np.ma.sqrt(np.ma.mean((mod_m - obs_m) ** 2, axis=axis))
        obs_range = np.ma.max(obs_m, axis=axis) - np.ma.min(obs_m, axis=axis)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(obs_range == 0, 0.0, rmse / obs_range)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MASE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Absolute Scaled Error (MASE).

    Typical Use Cases
    -----------------

    - Quantifying model error relative to the error of a simple baseline model
      (e.g., naive forecast).
    - Used in time series forecasting and model evaluation.
    - Provides scale-independent comparison across different datasets.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MASE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean absolute scaled error (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MASE
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.1, 2.1, 3.1, 4.1])
    >>> MASE(obs, mod)
    0.1
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        p_obs, p_mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)

        # Naive error from finite obs only (unpaired, matching eager path);
        # model error over paired-finite samples.
        _dims = [dim] if isinstance(dim, str) else list(dim) if dim is not None else list(obs.dims)
        _shift_dim = "time" if dim is None and "time" in obs.dims else _dims[0]
        obs_finite = obs.where(np.isfinite(obs))
        naive_error = abs(obs_finite - obs_finite.shift({_shift_dim: 1})).mean(dim=dim, skipna=True)

        model_error = abs(p_mod - p_obs).mean(dim=dim, keep_attrs=True)
        result = model_error / naive_error
        return _update_history(result, "MASE")
    else:
        # Calculate naive forecast error (using previous observation)
        obs_arr = np.ma.masked_invalid(np.asarray(obs, dtype=float))
        if obs_arr.count() == 0:
            return np.nan
        if axis is not None:
            naive_diff = np.ma.diff(obs_arr, axis=axis)
            naive_error = np.ma.mean(np.ma.abs(naive_diff), axis=axis)
        else:
            naive_diff = np.ma.diff(obs_arr, axis=0)
            naive_error = np.ma.mean(np.ma.abs(naive_diff))
        o_, m_ = _nanmask_inputs(obs, mod)
        model_error = np.ma.mean(np.ma.abs(m_ - o_), axis=axis)
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.where(naive_error == 0, np.nan, model_error / naive_error)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MASEm(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Mean Absolute Scaled Error (MASE) - robust to masked arrays.

    Typical Use Cases
    -----------------
    - Quantifying model error relative to the error of a simple baseline model
      (e.g., naive forecast), robust to masked arrays.
    - Used in time series forecasting and model evaluation with missing data.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MASE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean absolute scaled error (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import MASEm
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.1, 2.1, 3.1, 4.1])
    >>> MASEm(obs, mod)
    0.1
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        # MASE implementation for xarray already handles NaNs with skipna=True
        return MASE(obs, mod, axis=axis)
    else:
        # Calculate naive forecast error (using previous observation) with masked arrays
        if axis is not None:
            # Use numpy's gradient-like approach for masked arrays
            naive_diff = np.ma.diff(obs, axis=axis)
            naive_error = np.ma.mean(np.ma.abs(naive_diff), axis=axis)
        else:
            naive_diff = np.ma.diff(obs)
            naive_error = np.ma.mean(np.ma.abs(naive_diff))
        model_error = np.ma.mean(np.ma.abs(np.subtract(mod, obs)), axis=axis)
        result = model_error / naive_error
        return result.item() if hasattr(result, "item") and np.ndim(result) == 0 else result


def RMSPE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Root Mean Square Percentage Error (RMSPE).

    Typical Use Cases
    -----------------
    - Quantifying the average relative error between model and observations as
      a percentage, emphasizing larger errors.
    - Used in time series forecasting, regression, and model evaluation for
      percentage-based error assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute RMSPE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Root mean square percentage error (in percent).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import RMSPE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> RMSPE(obs, mod)
    50.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("RMSPE",), dim=axis)["RMSPE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "RMSPE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = 100 * (((mod - obs) / obs) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        return _update_history(result, "RMSPE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 100 * np.ma.sqrt(np.ma.mean(((mod_m - obs_m) / obs_m) ** 2, axis=axis))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


MAPEm = MAPE  # noqa: N816
sMAPEm = sMAPE  # noqa: N816


def NSC(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Nash-Sutcliffe Coefficient (NSC) - Alternative to NSE.

    Typical Use Cases
    -----------------
    - Quantifying the predictive power of hydrological models relative to
      the mean of observations.
    - Used in hydrology, meteorology, and environmental model evaluation.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute NSC.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Nash-Sutcliffe coefficient (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import NSC
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> NSC(obs, mod)
    -0.33333333333333326
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("NSC",), dim=axis)["NSC"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "NSC")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        obs_mean = obs.mean(dim=dim)
        numerator = ((obs - mod) ** 2).sum(dim=dim)
        denominator = ((obs - obs_mean) ** 2).sum(dim=dim)
        result = 1.0 - (numerator / denominator)
        result = xr.where((numerator == 0) & (denominator == 0), 1.0, result)
        result = xr.where((numerator != 0) & (denominator == 0), -np.inf, result)

        return _update_history(result, "NSC")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        if o_.count() == 0:
            return np.nan
        obs_mean = np.ma.mean(o_, axis=axis, keepdims=True)
        numerator = np.ma.sum((o_ - m_) ** 2, axis=axis)
        denominator = np.ma.sum((o_ - obs_mean) ** 2, axis=axis)
        with np.errstate(invalid="ignore", divide="ignore"):
            result = 1.0 - (numerator / denominator)
            if np.ndim(result) == 0:
                if numerator == 0 and denominator == 0:
                    result = np.array(1.0)
                elif denominator == 0:
                    result = np.array(-np.inf)
            else:
                result = np.where((numerator == 0) & (denominator == 0), 1.0, result)
                result = np.where((numerator != 0) & (denominator == 0), -np.inf, result)

        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def NSE_alpha(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    NSE Alpha - Decomposed NSE component measuring ratio of standard deviations.

    Typical Use Cases
    -----------------
    - Quantifying the model's ability to capture the variability of observations.
    - Used in model evaluation to assess how well model represents observed
      variability.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute NSE_alpha.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        NSE alpha component (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import NSE_alpha
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> NSE_alpha(obs, mod)
    0.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("NSE_ALPHA",), dim=axis)["NSE_ALPHA"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "NSE_alpha")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = mod.std(dim=dim) / obs.std(dim=dim)
        return _update_history(result, "NSE_alpha")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        std_obs = np.ma.std(obs_m, axis=axis)
        std_mod = np.ma.std(mod_m, axis=axis)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = std_mod / std_obs
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def NSE_beta(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    NSE Beta - Decomposed NSE component measuring bias.

    Typical Use Cases
    -----------------
    - Quantifying the systematic bias between model and observations.
    - Used in model evaluation to assess mean differences between model and
      observations.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute NSE_beta.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        NSE beta component (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import NSE_beta
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> NSE_beta(obs, mod)
    0.5
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("NSE_BETA",), dim=axis)["NSE_BETA"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "NSE_beta")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        result = mod.mean(dim=dim) / obs.mean(dim=dim)
        return _update_history(result, "NSE_beta")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.ma.mean(m_, axis=axis) / np.ma.mean(o_, axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


# Aliases for masked versions (already handled by base functions)
MAE_m = MAE


MedAE_m = MedAE


def RMSE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    weights: Optional[Union[np.ndarray, xr.DataArray]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Root Mean Square Error (RMSE).

    Typical Use Cases
    -----------------
    - Quantifying the average magnitude of errors between model and observations,
      accounting for large errors more heavily than MAE.
    - Used in model evaluation, forecast verification, and regression analysis.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute RMSE.
    weights : numpy.ndarray or xarray.DataArray, optional
        Weights to apply to the mean. If provided, computes a weighted mean.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Root mean square error.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import RMSE
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> RMSE(obs, mod)
    0.816496580927726
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        dim = _resolve_axis_to_dim(obs, axis)
        if has_rust_core() and _use_compact_error_reduction(obs, mod, dim, weights):
            out = execute_plan(
                obs, mod, metrics=("RMSE",), dim=None if axis is None else dim, weights=weights, standalone_error="RMSE"
            )["RMSE"]
            return _update_history(out.assign_attrs(obs.attrs), "RMSE" if weights is None else "Weighted RMSE")
        obs, mod = _finite_pairs(obs, mod)
        diff_sq = (mod - obs) ** 2
        if weights is not None:
            weights = _prepare_weights(weights, obs, join="inner")
            result = diff_sq.weighted(weights).mean(dim=dim, keep_attrs=True) ** 0.5
            return _update_history(result, "Weighted RMSE")
        result = diff_sq.mean(dim=dim, keep_attrs=True) ** 0.5
        return _update_history(result, "RMSE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        diff_sq = (mod_m - obs_m) ** 2
        if diff_sq.count() == 0:
            return np.nan
        if weights is not None:
            mse = np.ma.average(diff_sq, axis=axis, weights=weights)
        else:
            mse = np.ma.mean(diff_sq, axis=axis)
        result = np.ma.sqrt(mse)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


RMSE_m = RMSE


def IOA(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Index of Agreement (IOA).

    Typical Use Cases
    -----------------
    - Quantifying the agreement between model and observations, normalized by
      total deviation.
    - Used in model evaluation for skill assessment.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional

        Axis or dimension along which to compute IOA.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Index of agreement (unitless, 0-1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import IOA
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> IOA(obs, mod)
    0.8
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("IOA",), dim=axis)["IOA"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "IOA")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        if _is_dask_backed(obs) and _is_dask_backed(mod):
            _, num, denom = _ioa_sums(
                obs, mod, dim, mean_paired=True, mask_kind="finite", num_kind="sq", denom_mode="both", denom_kind="sq"
            )
        else:
            obs_mean = obs.mean(dim=dim)
            num = ((obs - mod) ** 2).sum(dim=dim)
            denom = ((abs(mod - obs_mean) + abs(obs - obs_mean)) ** 2).sum(dim=dim)
        result = 1.0 - (num / denom)
        return _update_history(result, "IOA")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        if obs_m.count() == 0:
            return np.nan
        obs_mean = np.ma.mean(_nanmask_inputs(obs, mod)[0], axis=axis, keepdims=True)
        num = np.ma.sum((obs_m - mod_m) ** 2, axis=axis)
        denom = np.ma.sum((np.ma.abs(mod_m - obs_mean) + np.ma.abs(obs_m - obs_mean)) ** 2, axis=axis)
        with np.errstate(divide="ignore", invalid="ignore"):
            if np.ndim(num) == 0:
                if num == 0 and (denom == 0 or np.ma.is_masked(denom)):
                    result = np.array(1.0)
                elif denom == 0 or np.ma.is_masked(denom):
                    result = np.array(np.nan)
                elif denom < num:  # Extra safety for IOA/NSC if needed, but not standard
                    result = 1.0 - (num / denom)
                else:
                    result = 1.0 - (num / denom)
            else:
                result = 1.0 - (num / denom)
                mask_zero = (denom == 0) | np.ma.getmaskarray(denom)
                result = np.where(mask_zero, np.nan, result)
                result = np.where(mask_zero & (num == 0), 1.0, result)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


IOA_m = IOA


# Add the missing functions from the specification


def MAPE_mod(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Modified Mean Absolute Percentage Error (MAPE).

    This version handles cases where observations might be zero or near zero
    by using a small epsilon to avoid division by zero.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MAPE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean absolute percentage error (in percent).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    # Small epsilon to avoid division by zero
    epsilon = 1e-8

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("MAPE_MOD",), dim=axis)["MAPE_MOD"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "MAPE_mod")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        # Add epsilon to avoid division by zero
        obs_safe = xr.where(abs(obs) < epsilon, epsilon, obs)
        result = (100 * abs(mod - obs) / abs(obs_safe)).mean(dim=dim, keep_attrs=True)
        return _update_history(result, "MAPE_mod")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        # Add epsilon to avoid division by zero
        obs_safe = np.ma.where(np.ma.abs(obs_m) < epsilon, epsilon, obs_m)
        result = (100 * np.ma.abs(mod_m - obs_m) / np.ma.abs(obs_safe)).mean(axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MASE_mod(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Modified Mean Absolute Scaled Error (MASE).

    This version handles cases where the naive forecast error is zero
    by using a small epsilon to avoid division by zero.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute MASE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Mean absolute scaled error (unitless).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        p_obs, p_mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        _dims = [dim] if isinstance(dim, str) else list(dim) if dim is not None else list(obs.dims)
        _shift_dim = "time" if dim is None and "time" in obs.dims else _dims[0]
        obs_finite = obs.where(np.isfinite(obs))
        naive_error = abs(obs_finite - obs_finite.shift({_shift_dim: 1})).mean(dim=dim, skipna=True)

        model_error = abs(p_mod - p_obs).mean(dim=dim, keep_attrs=True)
        # Avoid division by zero
        result = xr.where(naive_error == 0, model_error, model_error / naive_error)
        return _update_history(result, "MASE_mod")
    else:
        # Calculate naive forecast error (using previous observation)
        obs_arr = np.ma.masked_invalid(np.asarray(obs, dtype=float))
        if obs_arr.count() == 0:
            return np.nan
        if axis is not None:
            naive_diff = np.ma.diff(obs_arr, axis=axis)
            naive_error = np.ma.mean(np.ma.abs(naive_diff), axis=axis)
        else:
            naive_diff = np.ma.diff(obs_arr, axis=0)
            naive_error = np.ma.mean(np.ma.abs(naive_diff))
        o_, m_ = _nanmask_inputs(obs, mod)
        model_error = np.ma.mean(np.ma.abs(m_ - o_), axis=axis)
        # Avoid division by zero
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.where(naive_error == 0, model_error, model_error / naive_error)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def RMSE_norm(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Normalized Root Mean Square Error (RMSE_norm).

    Normalizes RMSE by the range of observations.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute normalized RMSE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Normalized root mean square error (unitless).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("RMSE_NORM",), dim=axis)["RMSE_NORM"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "RMSE_norm")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        rmse = ((mod - obs) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        obs_min = obs.min(dim=dim)
        obs_max = obs.max(dim=dim)
        obs_range = obs_max - obs_min
        # Avoid division by zero

        result = xr.where(obs_range == 0, rmse, rmse / obs_range)
        return _update_history(result, "RMSE_norm")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        if o_.count() == 0:
            return np.nan
        rmse = np.ma.sqrt(np.ma.mean((m_ - o_) ** 2, axis=axis))
        obs_min = np.ma.min(o_, axis=axis)
        obs_max = np.ma.max(o_, axis=axis)
        obs_range = obs_max - obs_min
        # Avoid division by zero
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.where(obs_range == 0, rmse, rmse / obs_range)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def MAE_norm(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Normalized Mean Absolute Error (MAE_norm).

    Normalizes MAE by the range of observations.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute normalized MAE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Normalized mean absolute error (unitless).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("MAE_NORM",), dim=axis)["MAE_NORM"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "MAE_norm")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        mae = abs(mod - obs).mean(dim=dim, keep_attrs=True)
        obs_min = obs.min(dim=dim)
        obs_max = obs.max(dim=dim)
        obs_range = obs_max - obs_min
        # Avoid division by zero
        result = xr.where(obs_range == 0, mae, mae / obs_range)
        return _update_history(result, "MAE_norm")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        if o_.count() == 0:
            return np.nan
        mae = np.ma.mean(np.ma.abs(m_ - o_), axis=axis)
        obs_min = np.ma.min(o_, axis=axis)
        obs_max = np.ma.max(o_, axis=axis)
        obs_range = obs_max - obs_min
        # Avoid division by zero
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.where(obs_range == 0, mae, mae / obs_range)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def bias_fraction(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Bias Fraction (BF).

    Quantifies the fraction of total error that is due to systematic bias.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute bias fraction.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Bias fraction (unitless, 0-1).
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("BIAS_FRACTION",), dim=axis)["BIAS_FRACTION"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "bias_fraction")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        bias = (mod - obs).mean(dim=dim)
        total_error = np.sqrt(((mod - obs) ** 2).mean(dim=dim, keep_attrs=True))
        # Avoid division by zero
        result = xr.where(total_error == 0, 0, (bias**2) / (total_error**2))
        return _update_history(result, "bias_fraction")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        bias = np.ma.mean(m_ - o_, axis=axis)
        total_error = np.ma.sqrt(np.ma.mean((m_ - o_) ** 2, axis=axis))
        # Avoid division by zero
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.where(total_error == 0, 0.0, (bias**2) / (total_error**2))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


# Add missing functions from the specification


def NMSE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Normalized Mean Square Error (NMSE).

    Typical Use Cases
    -----------------
    - Quantifying the normalized squared error between model and observations.
    - Used in model evaluation to compare performance across different variables
      or sites with different scales.
    - Provides dimensionless error metric for cross-comparison.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute NMSE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Normalized mean square error (unitless).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import NMSE
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 2, 2, 2])
    >>> NMSE(obs, mod)
    0.25
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("NMSE",), dim=axis)["NMSE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "NMSE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        mse = ((mod - obs) ** 2).mean(dim=dim, keep_attrs=True)
        obs_var = obs.var(dim=dim)
        # Handle case where variance is 0 (perfect agreement)
        result = xr.where(obs_var == 0, 0, mse / obs_var)
        return _update_history(result, "NMSE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        if obs_m.count() == 0:
            return np.nan
        mse = np.ma.mean((mod_m - obs_m) ** 2, axis=axis)
        obs_var = np.ma.var(_nanmask_inputs(obs, mod)[0], axis=axis)
        # Handle case where variance is 0 (perfect agreement)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(obs_var == 0, np.nan, mse / obs_var)
            if np.ndim(result) == 0 and mse == 0 and obs_var == 0:
                result = np.array(0.0)
            elif np.ndim(result) > 0:
                result = np.where((mse == 0) & (obs_var == 0), 0.0, result)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def LOG_ERROR(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Logarithmic Error Metric.

    Typical Use Cases
    -----------------
    - Quantifying errors for variables that span several orders of magnitude.
    - Used in atmospheric sciences for concentration data (e.g., pollutants).
    - Helpful when relative rather than absolute errors are important.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values (should be positive).
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values (should be positive).
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute log error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Logarithmic error metric.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import LOG_ERROR
    >>> obs = np.array([1, 100])
    >>> mod = np.array([2, 200])
    >>> LOG_ERROR(obs, mod)
    0.34657359027997264
    """
    obs, mod = _align_mixed_pair(obs, mod)
    # Add small epsilon to avoid log(0) and handle negative values
    epsilon = 1e-10

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("LOG_ERROR",), dim=axis)["LOG_ERROR"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "LOG_ERROR")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        # Use abs to handle potential negative values, then add epsilon
        obs_safe = abs(obs) + epsilon
        mod_safe = abs(mod) + epsilon
        obs_log = np.log(obs_safe)
        mod_log = np.log(mod_safe)
        result = ((mod_log - obs_log) ** 2).mean(dim=dim, keep_attrs=True) ** 0.5
        return _update_history(result, "LOG_ERROR")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        if obs_m.count() == 0:
            return np.nan
        # Use abs to handle potential negative values, then add epsilon
        obs_safe = np.ma.abs(obs_m) + epsilon
        mod_safe = np.ma.abs(mod_m) + epsilon
        obs_log = np.ma.log(obs_safe)
        mod_log = np.ma.log(mod_safe)

        result = np.ma.sqrt(np.ma.mean(np.ma.masked_invalid(mod_log - obs_log) ** 2, axis=axis))
        # Return 0 for perfect agreement
        if np.array_equal(obs_m, mod_m):
            return 0.0
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def COE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Center of Mass Error (COE).

    The COE measures the displacement between the centroids (centers of mass)
    of two fields. For spatial data, this represents the shift in the center
    of a feature (e.g., a storm or a pollutant plume).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values (typically 2D spatial field).
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values (typically 2D spatial field).
    axis : int, str, or iterable of such, optional
        Axis or dimension(s) over which to compute the centroid.
        If None, computes over all axes.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Center of mass error (Euclidean distance between centroids).

    Notes
    -----
    Units differ by backend by design: the xarray path computes centroids
    in numeric *coordinate* units when coordinates exist for the reduced
    dimensions (falling back to dimensionless indices otherwise), while the
    NumPy path always uses dimensionless array indices. With coordinate
    spacing ``s``, xarray results therefore scale by ``s`` per dimension
    relative to the NumPy path.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import COE
    >>> obs = np.zeros((5, 5))
    >>> obs[2, 2] = 1.0  # Peak at center (2, 2)
    >>> mod = np.zeros((5, 5))
    >>> mod[3, 3] = 1.0  # Peak shifted to (3, 3)
    >>> # Displacement is sqrt(1^2 + 1^2) = sqrt(2) approx 1.414
    >>> np.allclose(COE(obs, mod), np.sqrt(2))
    True
    """
    obs, mod = _align_mixed_pair(obs, mod)

    def _get_centroid(da: xr.DataArray, dims: Iterable[str]) -> List[xr.DataArray]:
        """Helper to calculate centroid of a DataArray."""
        total = da.sum(dim=dims)
        # Handle zero sum to avoid division by zero
        total_safe = xr.where(total == 0, 1e-10, total)
        coords_list = []
        for d in dims:
            # Check if coord exists and is numeric
            if d in da.coords and np.issubdtype(da.coords[d].dtype, np.number):
                coord = da.coords[d]
            else:
                # Fallback to dimension indices
                coord = xr.DataArray(np.arange(da.sizes[d]), dims=d, name=d)
            # Weighted mean of coordinate
            c = (da * coord).sum(dim=dims) / total_safe
            coords_list.append(c)
        return coords_list

    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        if dim is None:
            dims = list(obs.dims)
        elif isinstance(dim, str):
            dims = [dim]
        else:
            dims = list(dim)

        c_obs = _get_centroid(obs, dims)
        c_mod = _get_centroid(mod, dims)

        # Euclidean distance
        dist_sq = sum((cm - co) ** 2 for cm, co in zip(c_mod, c_obs))
        result = dist_sq**0.5

        return _update_history(result, "Center of Mass Error (COE)")

    # Fallback to numpy
    obs_arr = np.ma.masked_invalid(obs)
    mod_arr = np.ma.masked_invalid(mod)

    if obs_arr.count() == 0:
        return np.nan

    if axis is None:
        axes = tuple(range(obs_arr.ndim))
    elif isinstance(axis, int):
        axes = (axis,)
    elif isinstance(axis, str):
        # Handle single string axis for consistency with xarray path
        axes = (obs_arr.ndim - 1,)  # Best guess for numpy if only string provided
    else:
        axes = tuple(axis)

    def _get_numpy_centroid(arr: np.ndarray, axes_tuple: Tuple[int, ...]) -> List[np.ndarray]:
        """Helper to calculate centroid of a NumPy array."""
        total = np.sum(arr, axis=axes_tuple)
        total_safe = np.where(total == 0, 1e-10, total)
        c_list = []
        for ax in axes_tuple:
            # Create coordinate array for this axis
            shape = [1] * arr.ndim
            shape[ax] = arr.shape[ax]
            coord = np.arange(arr.shape[ax]).reshape(shape)
            c = np.sum(arr * coord, axis=axes_tuple) / total_safe
            c_list.append(c)
        return c_list

    c_obs_np = _get_numpy_centroid(obs_arr, axes)
    c_mod_np = _get_numpy_centroid(mod_arr, axes)

    dist_sq_np = sum((cm - co) ** 2 for cm, co in zip(c_mod_np, c_obs_np))
    result = dist_sq_np**0.5
    if hasattr(result, "item") and np.ndim(result) == 0:
        return np.nan if np.ma.is_masked(result) else result.item()
    return result


def VOLUMETRIC_ERROR(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Volumetric Error Metric.

    Typical Use Cases
    -----------------
    - Quantifying the volume difference between observed and modeled features.
    - Used in hydrology for flood extent verification.
    - Applied in meteorology for precipitation volume verification.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute volumetric error.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Volumetric error metric.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import VOLUMETRIC_ERROR
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 2, 4])
    >>> VOLUMETRIC_ERROR(obs, mod)
    0.2
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("VOLUMETRIC_ERROR",), dim=axis)["VOLUMETRIC_ERROR"]
            return _update_history(
                _r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "VOLUMETRIC_ERROR"
            )
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        obs_sum = obs.sum(dim=dim)
        mod_sum = mod.sum(dim=dim)
        result = abs(mod_sum - obs_sum) / abs(obs_sum)
        return _update_history(result, "VOLUMETRIC_ERROR")
    else:
        o_, m_ = _nanmask_inputs(obs, mod)
        obs_sum = np.ma.sum(o_, axis=axis)
        mod_sum = np.ma.sum(m_, axis=axis)
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.ma.abs(mod_sum - obs_sum) / np.ma.abs(obs_sum)
        if np.ndim(result) == 0:
            return result.item() if not np.ma.is_masked(result) else np.nan
        return np.ma.filled(result, np.nan)


def CORR_INDEX(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Correlation Index (CORR_INDEX).

    Typical Use Cases

    -----------------
    - Measuring the linear relationship between observed and modeled values.
    - Used as a component in model evaluation.
    - Quantifies how well model captures observed patterns.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute correlation index.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Correlation index (unitless, -1 to 1).

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import CORR_INDEX
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([2, 4, 6, 8])
    >>> CORR_INDEX(obs, mod)
    1.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("CORR_INDEX",), dim=axis)["CORR_INDEX"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "CORR_INDEX")
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        # Using xarray's built-in correlation function
        result = xr.corr(obs, mod, dim=dim)
        return _update_history(result, "CORR_INDEX")
    else:
        # Fallback to numpy-compatible logic
        obs_m = np.ma.masked_invalid(obs)
        if obs_m.count() < 2:
            return np.nan
        if axis is None:
            from scipy.stats import pearsonr

            _o_cm, _m_cm = _nanmask_inputs(obs, mod)
            if _o_cm.count() < 2:
                return np.nan
            result = pearsonr(_o_cm.compressed(), _m_cm.compressed())[0]
            return result.item() if hasattr(result, "item") else float(result)
        else:
            # Manual vectorized correlation over axis for robustness across scipy versions
            o_, m_ = _nanmask_inputs(obs, mod)
            obs_mean = np.ma.mean(o_, axis=axis, keepdims=True)
            mod_mean = np.ma.mean(m_, axis=axis, keepdims=True)
            obs_std = o_ - obs_mean
            mod_std = m_ - mod_mean
            num = np.ma.sum(obs_std * mod_std, axis=axis)
            den = np.ma.sqrt(np.ma.sum(obs_std**2, axis=axis) * np.ma.sum(mod_std**2, axis=axis))
            with np.errstate(invalid="ignore", divide="ignore"):
                result = num / den
            if hasattr(result, "item") and np.ndim(result) == 0:
                return np.nan if np.ma.is_masked(result) else result.item()
            return result


def FAC2(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Fraction of predictions within a factor of two (FAC2).

    Typical Use Cases
    -----------------
    - Air quality model evaluation (e.g., PM2.5, NO2).
    - Robust to outliers as it only cares about the ratio.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute FAC2.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Fraction of data where 0.5 <= mod/obs <= 2.0.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import FAC2
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([1.5, 5, 2.5])
    >>> FAC2(obs, mod)
    0.6666666666666666
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("FAC2",), dim=axis)["FAC2"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "FAC2")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        mask = obs.notnull() & mod.notnull()
        # Avoid division by zero warnings
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = mod / obs
            in_range = (ratio >= 0.5) & (ratio <= 2.0)
        # Only count valid pairs in the fraction
        result = in_range.where(mask).mean(dim=dim)
        return _update_history(result, "FAC2")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        mask = ~np.ma.getmaskarray(obs_m) & ~np.ma.getmaskarray(mod_m)
        if not np.any(mask):
            return np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = mod_m / obs_m
            in_range = (ratio >= 0.5) & (ratio <= 2.0)
            # Only count where both are valid
            result = np.ma.mean(np.ma.masked_where(~mask, in_range), axis=axis)
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def RMSLE(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Root Mean Square Logarithmic Error (RMSLE).

    Typical Use Cases
    -----------------
    - When you don't want to penalize huge differences when both values are very large.
    - Useful for variables spanning several orders of magnitude.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute RMSLE.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Root mean square logarithmic error.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.error_metrics import RMSLE
    >>> obs = np.array([1, 10, 100])
    >>> mod = np.array([1.1, 15, 80])
    >>> RMSLE(obs, mod)
    0.2520847936171813
    """
    obs, mod = _align_mixed_pair(obs, mod)
    # Ensure positive values
    epsilon = 1e-10
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine import execute_plan, has_rust_core

        if has_rust_core():
            _r = execute_plan(obs, mod, metrics=("RMSLE",), dim=axis)["RMSLE"]
            return _update_history(_r.assign_attrs(obs.attrs) if isinstance(obs, xr.DataArray) else _r, "RMSLE")
        obs, mod = _finite_pairs(obs, mod)
        dim = _resolve_axis_to_dim(obs, axis)
        log_obs = np.log1p(xr.where(obs < 0, 0, obs) + epsilon)
        log_mod = np.log1p(xr.where(mod < 0, 0, mod) + epsilon)
        result = ((log_mod - log_obs) ** 2).mean(dim=dim) ** 0.5
        return _update_history(result, "RMSLE")
    else:
        obs_m = np.ma.masked_invalid(obs)
        mod_m = np.ma.masked_invalid(mod)
        log_obs = np.ma.log(np.ma.where(obs_m < 0, 0, obs_m) + 1.0 + epsilon)
        log_mod = np.ma.log(np.ma.where(mod_m < 0, 0, mod_m) + 1.0 + epsilon)
        result = np.ma.sqrt(np.ma.mean((log_mod - log_obs) ** 2, axis=axis))
        if hasattr(result, "item") and np.ndim(result) == 0:
            return np.nan if np.ma.is_masked(result) else result.item()
        return result


def vector_rmse(
    obs: xr.DataArray,
    mod: xr.DataArray,
    *,
    component_dim: str = "component",
    dim=None,
    weights=None,
) -> xr.DataArray:
    """Compute weighted RMSE of vector errors in the same coordinate frame."""
    if component_dim not in obs.dims or component_dim not in mod.dims:
        raise ValueError("Both inputs must include the vector component dimension.")
    if obs.sizes[component_dim] == 0 or not obs.get_index(component_dim).equals(mod.get_index(component_dim)):
        raise ValueError("Vector components must have matching nonempty indexes.")
    obs, mod = _finite_pairs(obs.astype("float64"), mod.astype("float64"))
    error = ((mod - obs) ** 2).sum(component_dim, skipna=False)
    weights = _prepare_weights(weights, error)
    mean = error.mean(dim) if weights is None else error.weighted(weights).mean(dim)
    return _update_history(np.sqrt(mean), "Vector RMSE")
