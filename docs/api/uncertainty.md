---
type: reference
category: reference
tags: [uncertainty, bootstrap]
---

# Uncertainty Metrics

Tools for quantifying uncertainty and calculating confidence intervals via bootstrapping.

## Paired model comparisons

`paired_block_bootstrap(obs, forecast, control, ...)` uses a common finite triplet mask and shared initialization-date blocks for both forecasts. Coordinates are aligned with an inner join. The seeded call is repeatable, and retained dimensions label independent comparisons.

The result keeps the raw forecast-minus-control `difference`, `lower`, and `upper` fields, and adds `forecast_score`, `control_score`, `loss_difference`, `loss_lower`, `loss_upper`, `paired_count`, `resample_count`, `status`, `availability_reason`, and `significance_strength`. Lower loss favors the forecast. Select `direction="lower"` for metrics where smaller is better, `direction="higher"` where larger is better, or `direction="target"` with a finite target for metrics such as bias. Target loss compares each model's absolute distance from the target.

The bounds are percentile bounds over paired block resamples at `confidence_level`; one resample uses the same date blocks for both models. `block_size` should reflect temporal dependence. The default `min_pairs=2` is only a computational safeguard and is not a scientific sample-size recommendation. A result is unavailable when fewer than `min_pairs` common cases or two valid resamples remain, or when the score or interval is non-finite. The `availability_reason` field reports which condition failed.

`significance_strength` is a 0–1 bootstrap directional-support measure based on the proportion of resampled differences on each side of zero, with an add-one correction. It is intended for visual arrow-size tiers, not as a calibrated p-value. Confidence intervals that touch zero should be interpreted as non-significant. Comparisons across many metrics or groups do not receive a multiple-comparison correction.

~~~python
result = paired_block_bootstrap(
    obs, forecast, control, metric="RMSE", dim="init",
    block_size=3, confidence_level=0.95, n_boot=1000, seed=7,
)
~~~

::: monet_stats.uncertainty
