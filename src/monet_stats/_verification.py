"""Dispatch Xarray scorecards to the optional native engine."""

from ._engine import ALL_RUST_PLAN_METRICS, execute_plan, has_rust_core
from ._verification_legacy import _CATEGORICAL, _EVENT_SCORES, SUMMARY_METRICS, VERIFY_METRICS
from ._verification_legacy import _build_scorecard as _reference_scorecard
from .utils_stats import _prepare_pairs, _resolve_axis_to_dim, _update_history


def _build_scorecard(
    obs,
    mod,
    *,
    axis,
    weights,
    join,
    threshold,
    metrics,
    defaults,
    minval=None,
    maxval=None,
    approx_quantiles=False,
):
    chosen = (
        (*defaults, *(_EVENT_SCORES if threshold is not None else ()))
        if metrics is None
        else ((metrics,) if isinstance(metrics, str) else tuple(metrics))
    )
    allowed = set(SUMMARY_METRICS) | set(VERIFY_METRICS) | set(_EVENT_SCORES)
    for name in chosen:
        if name not in allowed:
            raise ValueError(f"Unknown verification metric {name!r}.")
    if threshold is None and any(name in _CATEGORICAL for name in chosen):
        raise ValueError("Categorical scores require a threshold.")

    dims = _resolve_axis_to_dim(obs, axis)
    native_names = []
    if has_rust_core():
        native_names = [name for name in chosen if name.upper() in ALL_RUST_PLAN_METRICS]
    approximate = approx_quantiles and "MdnB" in chosen
    reference_names = [name for name in chosen if name not in native_names and not (approximate and name == "MdnB")]
    if reference_names or approximate or not native_names:
        result, obs_m, mod_m, dims = _reference_scorecard(
            obs,
            mod,
            axis=axis,
            weights=weights,
            join=join,
            threshold=threshold,
            metrics=reference_names,
            defaults=defaults,
            minval=minval,
            maxval=maxval,
        )
    else:
        result = {}
        obs_m, mod_m, _, _, _ = _prepare_pairs(obs, mod, join=join, weights=weights, minval=minval, maxval=maxval)

    if native_names:
        native_thresholds = (float(threshold),) if any(name in _CATEGORICAL for name in native_names) else ()
        native = execute_plan(
            obs,
            mod,
            metrics=native_names,
            dim=dims,
            weights=weights,
            join=join,
            thresholds=native_thresholds,
            minval=minval,
            maxval=maxval,
            weight_contingency=False,
            weight_ioa=False,
            finalize_scorecard=True,
        )
        for name, value in native.items():
            result[name] = value if name in _CATEGORICAL else _update_history(value.assign_attrs(obs.attrs), name)

    if approximate:
        from .distribution_metrics import streaming_quantile_metric

        result["MdnB"] = streaming_quantile_metric(obs_m, mod_m, dim=dims, label="MdnB")

    return {name: result[name] for name in chosen}, obs_m, mod_m, dims
