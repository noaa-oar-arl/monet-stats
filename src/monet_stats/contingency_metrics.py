from typing import Iterable, Optional, Tuple, Union

import numpy as np
import xarray as xr

from .utils_stats import _align_mixed_pair, _is_dask_backed, _resolve_axis_to_dim, _update_history


def HSS(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Heidke Skill Score (HSS).

    Typical Use Cases
    -----------------
    - Evaluating categorical forecast skill (e.g., precipitation, air quality
      events).
    - Used in meteorology and environmental modeling to assess binary event
      prediction accuracy.

    Typical Values and Range
    ------------------------
    - Range: -∞ to 1
    - 1: Perfect forecast
    - 0: No skill (random forecast)
    - Negative values: Worse than random

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Modeled values.
    minval : float
        Minimum threshold value for event detection.
    maxval : float, optional
        Maximum threshold value for event detection.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        HSS value for the given threshold.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import HSS
    >>> obs = np.array([1, 0, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> HSS(obs, mod, minval=0.5)
    -0.3333333333333333
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _hss_from_counts(obs, a, b, c, d)


def ETS(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Equitable Threat Score (ETS).

    Typical Use Cases
    -----------------
    - Evaluating forecast skill for rare events (e.g., precipitation, air quality
      exceedances).
    - Used in meteorology and environmental modeling to assess binary event
      prediction accuracy.

    Typical Values and Range
    ------------------------
    - Range: -1/3 to 1
    - 1: Perfect forecast
    - 0: No skill (random forecast)
    - Negative values: Worse than random

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Modeled values.
    minval : float
        Minimum threshold value for event detection.
    maxval : float, optional
        Maximum threshold value for event detection.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        ETS value for the given threshold.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import ETS
    >>> obs = np.array([1, 0, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> ETS(obs, mod, minval=0.5)
    -0.2
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _ets_from_counts(obs, a, b, c, d)


def CSI(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Critical Success Index (CSI).

    Typical Use Cases
    -----------------
    - Evaluating forecast skill for rare or binary events (e.g., precipitation,
      air quality exceedances).
    - Used in meteorology and environmental modeling to assess event prediction
      accuracy.

    Typical Values and Range
    ------------------------
    - Range: 0 to 1
    - 1: Perfect forecast
    - 0: No skill (no correct predictions)

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Modeled values.
    minval : float
        Minimum threshold value for event detection.
    maxval : float, optional
        Maximum threshold value for event detection.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        CSI value for the given threshold.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import CSI
    >>> obs = np.array([1, 0, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> CSI(obs, mod, minval=0.5)
    0.3333333333333333
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _csi_from_counts(obs, a, b, c, d)


def scores(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Tuple[
    Union[np.number, np.ndarray, xr.DataArray],
    Union[np.number, np.ndarray, xr.DataArray],
    Union[np.number, np.ndarray, xr.DataArray],
    Union[np.number, np.ndarray, xr.DataArray],
]:
    """
    Calculate the 2x2 contingency table (Aero Protocol).

    Typical Use Cases
    -----------------
    - Obtaining the raw counts of hits, misses, false alarms, and correct negatives
      to compute custom categorical scores.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observation values ("truth").
    mod : numpy.ndarray or xarray.DataArray
        Model values ("prediction").
    minval : float
        Minimum threshold for event detection.
    maxval : float, optional
        Maximum threshold for event detection.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the scores.

    Returns
    -------
    Tuple[Union[np.number, np.ndarray, xr.DataArray], ...]
        A tuple of (hits, misses, false alarms, correct negatives).

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.5, 1.8, 3.2, 3.8])
    >>> a, b, c, d = scores(obs, mod, minval=2.5)
    >>> print(f"Hits: {a}")
    Hits: 2
    """
    res = _contingency_table(obs, mod, minval, maxval, axis=axis)
    if isinstance(res[0], xr.DataArray):
        return (
            _update_history(res[0], "Hits (a)"),
            _update_history(res[1], "Misses (b)"),
            _update_history(res[2], "False Alarms (c)"),
            _update_history(res[3], "Correct Negatives (d)"),
        )
    return res


def POD(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Probability of Detection (POD) for a given event threshold.

    Typical Use Cases
    -----------------
    - Evaluating how well a model detects events above a critical threshold
      (e.g., pollution exceedances, precipitation events).
    - Used in contingency table analysis for categorical forecast verification.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval : float
        Minimum event threshold.
    maxval : float, optional
        Maximum event threshold.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    pod : numpy.number, numpy.ndarray, or xarray.DataArray
        Probability of detection.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import POD
    >>> obs = np.array([0, 1, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> POD(obs, mod, minval=0.5)
    0.5
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _pod_from_counts(obs, a, b, c, d)


def FAR(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    False Alarm Rate (FAR) for a given event threshold.

    Typical Use Cases
    -----------------

    - Evaluating the frequency of false alarms in categorical forecasts (e.g.,
      precipitation, air quality events).
    - Used in meteorology and environmental modeling to assess forecast
      reliability.

    Typical Values and Range
    ------------------------
    - Range: 0 to 1
    - 0: No false alarms (perfect reliability)
    - 1: All alarms are false (no reliability)

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval : float
        Minimum event threshold.
    maxval : float, optional
        Maximum event threshold.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        False alarm rate.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import FAR
    >>> obs = np.array([0, 1, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> FAR(obs, mod, minval=0.5)
    0.5
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _far_from_counts(obs, a, b, c, d)


def FBI(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Frequency Bias Index (FBI) for a given event threshold.

    Typical Use Cases
    -----------------
    - Evaluating whether the model over- or under-predicts the frequency of events.
    - Used in air quality and weather forecasting to assess systematic bias in
      categorical predictions.

    Typical Values and Range
    ------------------------
    - Range: 0 to ∞
    - 1: Perfect (events occur with same frequency in model and observations)
    - > 1: Over-prediction (model predicts events more often than observed)
    - < 1: Under-prediction (model predicts events less often than observed)

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval : float
        Minimum event threshold.
    maxval : float, optional
        Maximum event threshold.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    fbi : numpy.number, numpy.ndarray, or xarray.DataArray
        Frequency bias index.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import FBI
    >>> obs = np.array([0, 1, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> FBI(obs, mod, minval=0.5)
    1.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _fbi_from_counts(obs, a, b, c, d)


def TSS(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: float,
    maxval: Optional[float] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Hanssen-Kuipers Discriminant (True Skill Statistic, TSS).

    Typical Use Cases
    -----------------
    - Assessing the ability of the model to distinguish between event and non-event
      occurrences.
    - Preferred over other scores for its independence from event frequency
      (prevalence).

    Typical Values and Range
    ------------------------
    - Range: -1 to 1
    - 1: Perfect forecast
    - 0: No skill
    - -1: Perfect mis-forecast (always wrong)

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval : float
        Minimum event threshold.
    maxval : float, optional
        Maximum event threshold.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the metric.

    Returns
    -------
    tss : numpy.number, numpy.ndarray, or xarray.DataArray
        True skill statistic.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import TSS
    >>> obs = np.array([0, 1, 1, 0])
    >>> mod = np.array([1, 1, 0, 0])
    >>> TSS(obs, mod, minval=0.5)
    0.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    a, b, c, d = _contingency_table(obs, mod, minval, maxval, axis=axis)
    return _tss_from_counts(obs, a, b, c, d)


def BSS_binary(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    threshold: float,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Binary Brier Skill Score for deterministic forecasts.

    Typical Use Cases
    -----------------
    - Evaluating the accuracy of deterministic binary forecasts (e.g.,
      precipitation yes/no).
    - Used in meteorology and environmental modeling to assess forecast skill
      relative to a reference.

    Typical Values and Range
    ------------------------
    - Range: -∞ to 1
    - 1: Perfect forecast
    - 0: Same skill as reference forecast
    - Negative: Worse than reference forecast

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed binary outcomes or continuous values.
    mod : numpy.ndarray or xarray.DataArray
        Forecast binary outcomes or continuous values.
    threshold : float
        Threshold value to convert continuous forecasts to binary.
    axis : int, str, or iterable of such, optional
        Axis along which to compute the score.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Binary Brier Skill Score.

    Examples
    --------
    >>> import numpy as np
    >>> from monet_stats.contingency_metrics import BSS_binary
    >>> obs = np.array([0, 1, 1, 0])
    >>> mod = np.array([0, 1, 0, 0])
    >>> BSS_binary(obs, mod, threshold=0.5)
    0.5
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if (
        isinstance(obs, xr.DataArray)
        and isinstance(mod, xr.DataArray)
        and _is_dask_backed(obs)
        and _is_dask_backed(mod)
    ):
        # One-pass partials [n, Σobs_event, Σmod_event, hits] over the paired
        # notnull mask derive all four table counts.
        dim = _resolve_axis_to_dim(obs, axis)
        dims_list = [dim] if isinstance(dim, str) else list(dim)
        if mod.dims != obs.dims:
            mod = mod.transpose(*obs.dims)
        obs_b, mod_b = xr.broadcast(obs, mod)
        noncore = [d for d in obs_b.dims if d not in dims_list]
        order = [*noncore, *dims_list]
        o_t = obs_b.transpose(*order)
        m_t = mod_b.transpose(*order)
        n_non = len(noncore)
        core_axes = tuple(range(n_non, n_non + len(dims_list)))
        coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}

        def _bb_p(o_blk, m_blk):
            o = np.asarray(o_blk, dtype=np.float64)
            m = np.asarray(m_blk, dtype=np.float64)
            valid = ~np.isnan(o) & ~np.isnan(m)
            oe = np.where(valid, (o >= threshold).astype(np.float64), 0.0)
            me = np.where(valid, (m >= threshold).astype(np.float64), 0.0)
            return np.stack(
                [
                    valid.sum(axis=core_axes, keepdims=True).astype(float),
                    oe.sum(axis=core_axes, keepdims=True),
                    me.sum(axis=core_axes, keepdims=True),
                    (oe * me).sum(axis=core_axes, keepdims=True),
                ],
                axis=-1,
            )

        _out_chunks = tuple(
            (1,) * len(o_t.chunksizes[d]) if d in dims_list else tuple(o_t.chunksizes[d]) for d in order
        ) + ((4,),)
        partials = xr.DataArray(
            o_t.data.map_blocks(
                _bb_p,
                m_t.data,
                dtype=float,
                new_axis=[len(order)],
                chunks=_out_chunks,
            ),
            dims=[*order, "partial"],
            coords={**coords, "partial": np.arange(4)},
        ).sum(dims_list)
        n_valid = partials.isel(partial=0).drop_vars("partial", errors="ignore")
        sum_oe = partials.isel(partial=1).drop_vars("partial", errors="ignore")
        sum_me = partials.isel(partial=2).drop_vars("partial", errors="ignore")
        hits = partials.isel(partial=3).drop_vars("partial", errors="ignore")
        misses = sum_oe - hits
        false_alarms = sum_me - hits
        correct_negatives = n_valid - hits - misses - false_alarms
        return _bss_binary_from_counts(obs, hits, misses, false_alarms, correct_negatives)
    counts = _contingency_table(obs, mod, threshold, axis=axis)

    return _bss_binary_from_counts(obs, *counts)


def _bss_binary_from_counts(obs, a, b, c, d):
    total = a + b + c + d
    if isinstance(total, xr.DataArray):
        total = total.where(total > 0)
        rate = (a + b) / total
        reference = rate * (1 - rate)
        result = 1 - ((b + c) / total) / reference.where(reference > 0)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "Binary Brier Skill Score (BSS_binary)")
    safe_total = np.where(total > 0, total, np.nan)
    rate = (a + b) / safe_total
    reference = rate * (1 - rate)
    result = 1 - ((b + c) / safe_total) / np.where(reference > 0, reference, np.nan)
    return result.item() if np.ndim(result) == 0 else result


def _hss_from_counts(obs, a, b, c, d):
    denom = (a + c) * (c + d) + (a + b) * (b + d)
    if isinstance(denom, xr.DataArray):
        result = xr.where(denom > 0, 2 * (a * d - b * c) / denom, np.nan)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "Heidke Skill Score (HSS)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denom > 0, 2 * (a * d - b * c) / denom, np.nan)
            return result.item() if np.ndim(result) == 0 else result


def _ets_from_counts(obs, a, b, c, d):
    total = a + b + c + d
    safe_total = total.where(total > 0) if isinstance(total, xr.DataArray) else np.where(total > 0, total, np.nan)
    random_hits = ((a + b) * (a + c)) / safe_total
    denom = a + b + c - random_hits
    if isinstance(denom, xr.DataArray):
        result = xr.where(denom > 0, (a - random_hits) / denom, np.nan)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "Equitable Threat Score (ETS)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denom > 0, (a - random_hits) / denom, np.nan)
            return result.item() if np.ndim(result) == 0 else result


def _csi_from_counts(obs, a, b, c, d):
    denom = a + b + c
    if isinstance(denom, xr.DataArray):
        result = xr.where(denom > 0, a / denom, np.nan)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "Critical Success Index (CSI)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denom > 0, a / denom, np.nan)
            return result.item() if np.ndim(result) == 0 else result


def _pod_from_counts(obs, a, b, c, d):
    denom = a + b
    if isinstance(denom, xr.DataArray):
        result = xr.where(denom > 0, a / denom, np.nan)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "Probability of Detection (POD)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denom > 0, a / denom, np.nan)
            return result.item() if np.ndim(result) == 0 else result


def _far_from_counts(obs, a, b, c, d):
    denom = a + c
    if isinstance(denom, xr.DataArray):
        result = xr.where(denom > 0, c / denom, np.nan)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "False Alarm Rate (FAR)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denom > 0, c / denom, np.nan)
            return result.item() if np.ndim(result) == 0 else result


def _fbi_from_counts(obs, a, b, c, d):
    denom = a + b
    if isinstance(denom, xr.DataArray):
        result = xr.where(denom > 0, (a + c) / denom, np.nan)
        result.attrs = obs.attrs.copy()
        return _update_history(result, "Frequency Bias Index (FBI)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(denom > 0, (a + c) / denom, np.nan)
            return result.item() if np.ndim(result) == 0 else result


def _tss_from_counts(obs, a, b, c, d):
    pod_denom = a + b
    pofd_denom = c + d

    if isinstance(pod_denom, xr.DataArray):
        pod = xr.where(pod_denom > 0, a / pod_denom, np.nan)
        pofd = xr.where(pofd_denom > 0, c / pofd_denom, np.nan)
        result = pod - pofd
        result.attrs = obs.attrs.copy()
        return _update_history(result, "True Skill Statistic (TSS)")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            pod = np.where(pod_denom > 0, a / pod_denom, np.nan)
            pofd = np.where(pofd_denom > 0, c / pofd_denom, np.nan)
            result = pod - pofd
            return result.item() if np.ndim(result) == 0 else result


def _contingency_table(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval: Union[float, np.ndarray, xr.DataArray],
    maxval: Optional[Union[float, np.ndarray, xr.DataArray]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Tuple[
    Union[np.number, np.ndarray, xr.DataArray],
    Union[np.number, np.ndarray, xr.DataArray],
    Union[np.number, np.ndarray, xr.DataArray],
    Union[np.number, np.ndarray, xr.DataArray],
]:
    """
    Compute the 2x2 contingency table for event-based metrics (Aero Protocol).

    Supports vectorized thresholding. If `minval` is an array, it returns
    counts with a 'threshold' dimension.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval : float or array-like
        Minimum threshold value(s) for event detection.
    maxval : float or array-like, optional
        Maximum threshold value(s) for event detection (for range-based events).
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the table counts.

    Returns
    -------
    a : hits
    b : misses
    c : false alarms
    d : correct negatives

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3, 4])
    >>> mod = np.array([1.5, 1.8, 3.2, 3.8])
    >>> # Single threshold
    >>> a, b, c, d = _contingency_table(obs, mod, minval=2.5)
    >>> # Multiple thresholds (Vectorized)
    >>> thresholds = [1.0, 2.0, 3.0]
    >>> a, b, c, d = _contingency_table(obs, mod, minval=thresholds)
    >>> print(a.shape)
    (3,)
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        from ._engine.planner import BASE_LEN, FLAG_COUNTS_ONLY, FLAG_RANGE_THRESH, FLAG_THRESHOLDS
        from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core

        labeled_thresholds = (
            isinstance(minval, xr.DataArray)
            and minval.dims == ("threshold",)
            and isinstance(minval.data, np.ndarray)
            and np.isfinite(minval.data).all()
            and "threshold" not in obs.dims
            and "threshold" not in mod.dims
            and maxval is None
        )
        if has_rust_core() and (
            labeled_thresholds or np.isscalar(minval) or isinstance(minval, (list, tuple, np.ndarray))
        ):
            thr_arr = np.atleast_1d(np.asarray(minval, dtype=np.float64)).reshape(-1)
            is_vec = not np.isscalar(minval)
            max_arr = (
                np.atleast_1d(np.asarray(maxval, dtype=np.float64)).reshape(-1)
                if maxval is not None
                else np.empty(0, dtype=np.float64)
            )
            if thr_arr.size > 0 and (max_arr.size == 0 or max_arr.size == thr_arr.size):
                obs_a, mod_a = xr.align(obs, mod, join="inner", copy=False)
                obs_b, mod_b = xr.broadcast(obs_a, mod_a)
                rdim = _resolve_axis_to_dim(obs_b, axis)
                d_list = list(obs_b.dims) if rdim is None else ([rdim] if isinstance(rdim, str) else list(rdim))
                noncore = [d for d in obs_b.dims if d not in d_list]
                order = [*noncore, *d_list]
                o_t, m_t = obs_b.transpose(*order), mod_b.transpose(*order)
                n_non, n_core = len(noncore), len(d_list)
                has_rng = max_arr.size > 0
                if not has_rng:
                    s_ord = np.argsort(thr_arr)
                    inv_ord = np.argsort(s_ord)
                    t_pass = np.ascontiguousarray(thr_arr[s_ord], dtype=np.float64)
                else:
                    inv_ord = None
                    t_pass = np.ascontiguousarray(thr_arr, dtype=np.float64)
                fl = FLAG_COUNTS_ONLY | (FLAG_RANGE_THRESH if has_rng else FLAG_THRESHOLDS)
                n_sl = BASE_LEN + 3 * t_pass.size
                coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
                if _is_dask_backed(o_t) or _is_dask_backed(m_t):
                    import dask.array as da

                    o_t, m_t = _align_mixed_pair(o_t, m_t)
                    use_f32 = o_t.dtype == np.float32 and m_t.dtype == np.float32
                    dt = np.float32 if use_f32 else np.float64
                    fn = rust_core.accumulate_grouped_f32 if use_f32 else rust_core.accumulate_grouped_f64

                    d_ind = tuple(range(n_non + n_core))
                    c_ind = tuple(range(n_non, n_non + n_core))

                    def _ct_map(ob, mb):
                        nb_s = ob.shape[:n_non]
                        no = int(np.prod(nb_s, dtype=int)) if n_non else 1
                        cl = int(np.prod(ob.shape[n_non:], dtype=int)) if n_core else 1
                        st = fn(
                            np.ascontiguousarray(ob, dtype=dt).reshape(no, cl),
                            np.ascontiguousarray(mb, dtype=dt).reshape(no, cl),
                            np.empty(0, dtype=dt),
                            False,
                            np.array([0], dtype=np.int32),
                            np.array([1], dtype=np.uint64),
                            t_pass,
                            max_arr,
                            fl,
                            1,
                            1,
                            allow_rayon_in_task(True),
                        )
                        return st[:, 0, [5, *range(BASE_LEN, n_sl)]].reshape(
                            *nb_s, *([1] * n_core), 1 + 3 * t_pass.size
                        )

                    part = da.blockwise(
                        _ct_map,
                        (*d_ind, n_non + n_core),
                        o_t.data,
                        d_ind,
                        m_t.data,
                        d_ind,
                        adjust_chunks={ax: 1 for ax in c_ind},
                        new_axes={n_non + n_core: 1 + 3 * t_pass.size},
                        align_arrays=True,
                        concatenate=True,
                        dtype=np.float64,
                        meta=np.empty(0, dtype=np.float64),
                    ).sum(axis=c_ind)
                    st_da = xr.DataArray(part, dims=[*noncore, "slot"], coords=coords)
                else:
                    nb_s = tuple(o_t.sizes[d] for d in noncore)
                    no = int(np.prod(nb_s, dtype=int)) if n_non else 1
                    cl = int(np.prod([o_t.sizes[d] for d in d_list], dtype=int)) if n_core else 1
                    use_f32 = o_t.dtype == np.float32 and m_t.dtype == np.float32
                    dt = np.float32 if use_f32 else np.float64
                    fn = rust_core.accumulate_grouped_f32 if use_f32 else rust_core.accumulate_grouped_f64
                    st = fn(
                        np.ascontiguousarray(o_t.values, dtype=dt).reshape(no, cl),
                        np.ascontiguousarray(m_t.values, dtype=dt).reshape(no, cl),
                        np.empty(0, dtype=dt),
                        False,
                        np.array([0], dtype=np.int32),
                        np.array([1], dtype=np.uint64),
                        t_pass,
                        max_arr,
                        fl,
                        1,
                        1,
                        True,
                    )
                    st_da = xr.DataArray(
                        st[:, 0, [5, *range(BASE_LEN, n_sl)]].reshape(*nb_s, 1 + 3 * t_pass.size),
                        dims=[*noncore, "slot"],
                        coords=coords,
                    )
                n_u = st_da.isel(slot=0, drop=True)
                hits = st_da.isel(slot=slice(1, None, 3)).rename(slot="threshold")
                oe = st_da.isel(slot=slice(2, None, 3)).rename(slot="threshold")
                me = st_da.isel(slot=slice(3, None, 3)).rename(slot="threshold")
                if inv_ord is not None:
                    hits, oe, me = hits.isel(threshold=inv_ord), oe.isel(threshold=inv_ord), me.isel(threshold=inv_ord)
                threshold_coords = minval.coords if labeled_thresholds else {"threshold": thr_arr}
                hits = hits.assign_coords(threshold_coords)
                oe = oe.assign_coords(threshold_coords)
                me = me.assign_coords(threshold_coords)
                if not is_vec:
                    hits, oe, me = (
                        hits.isel(threshold=0, drop=True),
                        oe.isel(threshold=0, drop=True),
                        me.isel(threshold=0, drop=True),
                    )
                b_m = oe - hits
                c_fa = me - hits
                d_cn = n_u - hits - b_m - c_fa
                for r_da in (hits, b_m, c_fa, d_cn):
                    r_da.attrs = obs.attrs.copy()
                return hits, b_m, c_fa, d_cn
        obs, mod = xr.align(obs, mod, join="inner")

        # Threshold vectorization for xarray
        if isinstance(minval, (list, np.ndarray, xr.DataArray)) and not isinstance(minval, float):
            if not isinstance(minval, xr.DataArray):
                minval = xr.DataArray(minval, dims="threshold", coords={"threshold": minval})
            if maxval is not None and not isinstance(maxval, xr.DataArray):
                maxval = xr.DataArray(maxval, dims="threshold", coords={"threshold": maxval})

        dim = _resolve_axis_to_dim(obs, axis)

        mask = np.isfinite(obs) & np.isfinite(mod)

        if maxval is not None:
            obs_event = (obs >= minval) & (obs < maxval)
            mod_event = (mod >= minval) & (mod < maxval)
        else:
            obs_event = obs >= minval
            mod_event = mod >= minval

        # Important: only count where both have valid data
        obs_event = obs_event & mask
        mod_event = mod_event & mask

        a = (obs_event & mod_event).sum(dim=dim)
        b = (obs_event & ~mod_event).sum(dim=dim)
        c = (~obs_event & mod_event).sum(dim=dim)
        d = (~obs_event & ~mod_event & mask).sum(dim=dim)

        # Preserve attributes for provenance tracking
        for res in [a, b, c, d]:
            res.attrs = obs.attrs.copy()

        return a, b, c, d
    else:
        obs = np.asarray(obs)
        mod = np.asarray(mod)
        mask = np.isfinite(obs) & np.isfinite(mod)

        # Threshold vectorization for numpy
        if isinstance(minval, (list, np.ndarray)) and not isinstance(minval, (float, int)):
            minval = np.asarray(minval)
            # Add new axes to minval for broadcasting: (T, 1, 1, ...)
            minval_b = minval.reshape((len(minval),) + (1,) * obs.ndim)
            if maxval is not None:
                maxval_b = np.asarray(maxval).reshape((len(maxval),) + (1,) * obs.ndim)
            else:
                maxval_b = None
            # We will sum over the original axes, which are now shifted by 1
            if axis is None:
                calc_axis = tuple(range(1, obs.ndim + 1))
            elif isinstance(axis, int):
                calc_axis = axis + 1 if axis >= 0 else axis
            else:
                calc_axis = tuple(ax + 1 if ax >= 0 else ax for ax in axis)
        else:
            minval_b = minval
            maxval_b = maxval
            calc_axis = axis

        if maxval_b is not None:
            obs_event = (obs >= minval_b) & (obs < maxval_b)
            mod_event = (mod >= minval_b) & (mod < maxval_b)
        else:
            obs_event = obs >= minval_b
            mod_event = mod >= minval_b

        obs_event = obs_event & mask
        mod_event = mod_event & mask

        a = np.sum(obs_event & mod_event, axis=calc_axis)
        b = np.sum(obs_event & ~mod_event, axis=calc_axis)
        c = np.sum(~obs_event & mod_event, axis=calc_axis)
        d = np.sum(~obs_event & ~mod_event & mask, axis=calc_axis)

        return a, b, c, d


def _threshold_block_scores(obs, mod, thresholds, kind: str, block_size: int = 64):
    """
    Contingency scores for many thresholds in bounded-memory blocks.

    A single vectorized table broadcasts to ``len(thresholds) × data``,
    so per-task memory grows with the sweep size. Computing the table in
    threshold blocks keeps each task bounded by ``block_size × chunk``;
    results are concatenated along the threshold dimension.
    """
    helpers = {
        "POD": _pod_from_counts,
        "FAR": _far_from_counts,
        "HSS": _hss_from_counts,
        "CSI": _csi_from_counts,
        "TSS": _tss_from_counts,
        "ETS": _ets_from_counts,
        "FBI": _fbi_from_counts,
    }
    if kind not in helpers:
        raise ValueError(f"Unknown contingency score kind: {kind!r}")
    obs, mod = _align_mixed_pair(obs, mod)
    helper = helpers[kind]
    if len(thresholds) > 0 and not (_is_dask_backed(obs) or _is_dask_backed(mod)):
        # Sort-based sweep for in-memory inputs: hits are exactly the pairs
        # with min(obs, mod) >= t, so all counts follow from three sorted
        # survival functions in O(N log N + T). Dask inputs keep the blocked
        # lazy path above (sorting would need a single-chunk gather).
        if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
            obs_a, mod_a = xr.align(obs, mod, join="inner")
            o_raw, m_raw = obs_a.values, mod_a.values
        else:
            o_raw = obs.values if isinstance(obs, xr.DataArray) else np.asarray(obs)
            m_raw = mod.values if isinstance(mod, xr.DataArray) else np.asarray(mod)
        o_b, m_b = np.broadcast_arrays(o_raw, m_raw)
        mask = ~np.isnan(o_b) & ~np.isnan(m_b)
        n_valid = np.count_nonzero(mask)
        # Skip the full masked copies when the blocked path is required.
        if n_valid <= 5_000_000:
            o_vals, m_vals = o_b[mask], m_b[mask]
            thr = np.asarray(thresholds)
            min_vals = np.minimum(o_vals, m_vals)
            min_vals.sort()
            o_vals.sort()
            m_vals.sort()
            hits = n_valid - np.searchsorted(min_vals, thr, side="left")
            obs_ge = n_valid - np.searchsorted(o_vals, thr, side="left")
            mod_ge = n_valid - np.searchsorted(m_vals, thr, side="left")
            misses = obs_ge - hits
            false_alarms = mod_ge - hits
            correct_negatives = n_valid - hits - misses - false_alarms
            if isinstance(obs, xr.DataArray):
                coords = {"threshold": thr}
                a = xr.DataArray(hits, dims="threshold", coords=coords)
                b = xr.DataArray(misses, dims="threshold", coords=coords)

                c = xr.DataArray(false_alarms, dims="threshold", coords=coords)
                d = xr.DataArray(correct_negatives, dims="threshold", coords=coords)
            else:
                a, b, c, d = hits, misses, false_alarms, correct_negatives
            return helper(obs, a, b, c, d)
    from ._engine.runtime import has_rust_core

    if has_rust_core() and len(thresholds) > 0 and isinstance(obs, xr.DataArray):
        a, b, c, d = _contingency_table(obs, mod, minval=np.asarray(thresholds))
        return helper(obs, a, b, c, d)
    parts = []
    for start in range(0, len(thresholds), block_size):
        th = thresholds[start : start + block_size]
        a, b, c, d = _contingency_table(obs, mod, minval=th)
        parts.append(helper(obs, a, b, c, d))
    if isinstance(parts[0], xr.DataArray):
        return xr.concat(parts, dim="threshold")
    return np.concatenate([np.atleast_1d(part) for part in parts], axis=0)


def HSS_max_threshold(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval_range: float,
    maxval_range: float,
    step_size: float = 1.0,
) -> Tuple[float, float]:
    """
    Find the threshold that maximizes the Heidke Skill Score (HSS) over a range.

    Vectorized implementation (Aero Protocol).

    Typical Use Cases
    -----------------
    - Automated tuning of model thresholds to achieve the best possible
      overall categorical predictive skill.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval_range : float
        Minimum value of threshold range to test.
    maxval_range : float
        Maximum value of threshold range to test.
    step_size : float, optional
        Step size for testing thresholds. Default is 1.0.

    Returns
    -------
    optimal_threshold : float
        Threshold value that maximizes HSS.
    max_hss : float
        Maximum HSS value achieved.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3, 4, 5])
    >>> mod = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
    >>> HSS_max_threshold(obs, mod, 1, 5, 0.5)
    (2.5, 1.0)
    """
    thresholds = np.arange(minval_range, maxval_range, step_size)
    hss_values = _threshold_block_scores(obs, mod, thresholds, "HSS")

    if isinstance(hss_values, xr.DataArray):
        max_idx = hss_values.argmax(dim="threshold")
        max_hss = hss_values.max(dim="threshold")
        # Re-attach thresholds as coordinates to use idxmax if needed, or index directly
        hss_da = xr.DataArray(hss_values, coords={"threshold": thresholds}, dims="threshold")
        opt_thresh = hss_da.idxmax(dim="threshold")
        return opt_thresh, max_hss
    else:
        max_idx = np.nanargmax(hss_values)
        max_hss = hss_values[max_idx]
        return float(thresholds[max_idx]), float(max_hss)


def ETS_max_threshold(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval_range: float,
    maxval_range: float,
    step_size: float = 1.0,
) -> Tuple[float, float]:
    """
    Find the threshold that maximizes the Equitable Threat Score (ETS) over a range.

    Vectorized implementation (Aero Protocol).

    Typical Use Cases
    -----------------
    - Automated tuning of model thresholds to achieve the best possible
      predictive skill for rare events.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval_range : float
        Minimum value of threshold range to test.
    maxval_range : float
        Maximum value of threshold range to test.
    step_size : float, optional
        Step size for testing thresholds. Default is 1.0.

    Returns
    -------
    optimal_threshold : float
        Threshold value that maximizes ETS.
    max_ets : float
        Maximum ETS value achieved.
    """
    thresholds = np.arange(minval_range, maxval_range, step_size)
    ets_values = _threshold_block_scores(obs, mod, thresholds, "ETS")

    if isinstance(ets_values, xr.DataArray):
        max_idx = ets_values.argmax(dim="threshold")
        max_ets = ets_values.max(dim="threshold")
        ets_da = xr.DataArray(ets_values, coords={"threshold": thresholds}, dims="threshold")
        opt_thresh = ets_da.idxmax(dim="threshold")
        return opt_thresh, max_ets
    else:
        max_idx = np.nanargmax(ets_values)
        max_ets = ets_values[max_idx]
        return float(thresholds[max_idx]), float(max_ets)


def POD_max_threshold(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval_range: float,
    maxval_range: float,
    step_size: float = 1.0,
) -> Tuple[float, float]:
    """
    Find the threshold that maximizes the Probability of Detection (POD) over a range.

    Vectorized implementation (Aero Protocol).

    Typical Use Cases
    -----------------
    - Determining the most sensitive threshold for event detection,
      prioritizing hits over all other categories.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval_range : float
        Minimum value of threshold range to test.
    maxval_range : float
        Maximum value of threshold range to test.
    step_size : float, optional
        Step size for testing thresholds. Default is 1.0.

    Returns
    -------
    optimal_threshold : float
        Threshold value that maximizes POD.
    max_pod : float
        Maximum POD value achieved.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3, 4, 5])
    >>> mod = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
    >>> POD_max_threshold(obs, mod, 1, 5, 0.5)
    (1.0, 1.0)
    """
    thresholds = np.arange(minval_range, maxval_range, step_size)
    pod_values = _threshold_block_scores(obs, mod, thresholds, "POD")

    if isinstance(pod_values, xr.DataArray):
        max_idx = pod_values.argmax(dim="threshold")
        max_val = pod_values.max(dim="threshold")
        pod_da = xr.DataArray(pod_values, coords={"threshold": thresholds}, dims="threshold")
        opt_thresh = pod_da.idxmax(dim="threshold")
        return opt_thresh, max_val
    else:
        max_idx = np.nanargmax(pod_values)
        max_val = pod_values[max_idx]
        return float(thresholds[max_idx]), float(max_val)


def FAR_min_threshold(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval_range: float,
    maxval_range: float,
    step_size: float = 1.0,
) -> Tuple[float, float]:
    """
    Find the threshold that minimizes the False Alarm Rate (FAR) over a range.

    Vectorized implementation (Aero Protocol).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval_range : float
        Minimum value of threshold range to test.
    maxval_range : float
        Maximum value of threshold range to test.
    step_size : float, optional
        Step size for testing thresholds. Default is 1.0.

    Returns
    -------
    optimal_threshold : float
        Threshold value that minimizes FAR.
    min_far : float
        Minimum FAR value achieved.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3, 4, 5])
    >>> mod = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
    >>> FAR_min_threshold(obs, mod, 1, 5, 0.5)
    (1.5, 0.0)
    """
    thresholds = np.arange(minval_range, maxval_range, step_size)
    far_values = _threshold_block_scores(obs, mod, thresholds, "FAR")

    if isinstance(far_values, xr.DataArray):
        min_idx = far_values.argmin(dim="threshold")
        min_val = far_values.min(dim="threshold")
        far_da = xr.DataArray(far_values, coords={"threshold": thresholds}, dims="threshold")
        opt_thresh = far_da.idxmin(dim="threshold")
        return opt_thresh, min_val
    else:
        min_idx = np.nanargmin(far_values)
        min_val = far_values[min_idx]
        return float(thresholds[min_idx]), float(min_val)


def CSI_max_threshold(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval_range: float,
    maxval_range: float,
    step_size: float = 1.0,
) -> Tuple[float, float]:
    """
    Find the threshold that maximizes the Critical Success Index (CSI) over a range.

    Vectorized implementation (Aero Protocol).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval_range : float
        Minimum value of threshold range to test.
    maxval_range : float

        Maximum value of threshold range to test.
    step_size : float, optional
        Step size for testing thresholds. Default is 1.0.

    Returns
    -------
    optimal_threshold : float
        Threshold value that maximizes CSI.
    max_csi : float
        Maximum CSI value achieved.
    """
    thresholds = np.arange(minval_range, maxval_range, step_size)
    csi_values = _threshold_block_scores(obs, mod, thresholds, "CSI")

    if isinstance(csi_values, xr.DataArray):
        max_idx = csi_values.argmax(dim="threshold")
        max_val = csi_values.max(dim="threshold")
        csi_da = xr.DataArray(csi_values, coords={"threshold": thresholds}, dims="threshold")
        opt_thresh = csi_da.idxmax(dim="threshold")
        return opt_thresh, max_val
    else:
        max_idx = np.nanargmax(csi_values)
        max_val = csi_values[max_idx]
        return float(thresholds[max_idx]), float(max_val)


def BS(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Brier Score (BS).

    Typical Use Cases
    -----------------
    - Evaluating the accuracy of probabilistic binary forecasts.
    - Measure of the mean squared error of probability forecasts.

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed binary outcomes (0 or 1).
    mod : numpy.ndarray or xarray.DataArray
        Forecast probabilities (0 to 1).
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute the score.

    Returns
    -------
    numpy.number, numpy.ndarray, or xarray.DataArray
        Brier Score.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        dim = _resolve_axis_to_dim(obs, axis)
        result = ((mod - obs) ** 2).mean(dim=dim)
        return _update_history(result, "Brier Score (BS)")
    else:
        obs = np.asarray(obs)
        mod = np.asarray(mod)
        result = np.nanmean((mod - obs) ** 2, axis=axis)
        return result.item() if np.ndim(result) == 0 else result


def TSS_max_threshold(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    minval_range: float,
    maxval_range: float,
    step_size: float = 1.0,
) -> Tuple[float, float]:
    """
    Find the threshold that maximizes the True Skill Statistic (TSS) over a range.

    Vectorized implementation (Aero Protocol).

    Parameters
    ----------
    obs : numpy.ndarray or xarray.DataArray
        Observed values.
    mod : numpy.ndarray or xarray.DataArray
        Model or predicted values.
    minval_range : float
        Minimum value of threshold range to test.
    maxval_range : float
        Maximum value of threshold range to test.
    step_size : float, optional
        Step size for testing thresholds. Default is 1.0.

    Returns
    -------
    optimal_threshold : float
        Threshold value that maximizes TSS.
    max_tss : float
        Maximum TSS value achieved.
    """
    thresholds = np.arange(minval_range, maxval_range, step_size)
    tss_values = _threshold_block_scores(obs, mod, thresholds, "TSS")

    if isinstance(tss_values, xr.DataArray):
        max_idx = tss_values.argmax(dim="threshold")
        max_val = tss_values.max(dim="threshold")
        tss_da = xr.DataArray(tss_values, coords={"threshold": thresholds}, dims="threshold")
        opt_thresh = tss_da.idxmax(dim="threshold")
        return opt_thresh, max_val
    else:
        max_idx = np.nanargmax(tss_values)
        max_val = tss_values[max_idx]
        return float(thresholds[max_idx]), float(max_val)
