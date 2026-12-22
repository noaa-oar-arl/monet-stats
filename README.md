# MONET Stats 🍃⚡

A comprehensive statistics and utility library for atmospheric sciences, optimized for the Pangeo ecosystem and fully **Aero Protocol** compliant.

[![CI/CD Pipeline](https://github.com/noaa-oar-arl/monet-stats/actions/workflows/ci.yml/badge.svg)](https://github.com/noaa-oar-arl/monet-stats/actions/workflows/ci.yml)
[![Docs](https://github.com/noaa-oar-arl/monet-stats/actions/workflows/docs.yml/badge.svg)](https://github.com/noaa-oar-arl/monet-stats/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/noaa-oar-arl/monet-stats/branch/main/graph/badge.svg)](https://codecov.io/gh/noaa-oar-arl/monet-stats)
[![Documentation](https://img.shields.io/badge/docs-noaa--oar--arl.github.io-blue.svg)](https://noaa-oar-arl.github.io/monet-stats)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Core Mission

Architect scientific pipelines that balance three competing goals:
- **Speed**: Aggressive vectorization (Numpy/Xarray) and lazy evaluation (Dask).
- **Maintainability**: Strictly typed code with NumPy-style docstrings.
- **Provenance**: Automatically track data lineage (what happened to the data) via `attrs['history']`.

## Installation

```bash
pip install monet-stats
```

### Optional Rust companion

The Python package builds with setuptools. For local development, install the Python package and build the matching companion from its project directory.

```bash
python -m pip install -e '.[test,dask]'
python -m pip install maturin
(cd crates/monet-stats-py && maturin develop --release)
MONET_STATS_ENGINE=rust python -m pytest
```

Use an active virtual environment for `maturin develop`. A published matching wheel can be installed with `monet-stats[rust]`. The integration candidate defaults to Python. Set `MONET_STATS_ENGINE=rust` to require the companion or `MONET_STATS_ENGINE=auto` to use it when available. Install the same companion on the client and each Dask worker. Dask tasks run native kernels on one thread by default. On dedicated workers, set `MONET_STATS_DASK_RAYON=1` and a suitable `RAYON_NUM_THREADS` value to enable native parallelism.


Optional dependencies for Pangeo stack:
```bash
pip install monet-stats[dask,docs,test]
```

## Quick Start

### Error Metrics

```python
import xarray as xr
import numpy as np
from monet_stats.error_metrics import MB, RMSE

# Assume all data > RAM. Use dask chunks immediately.
obs = xr.open_dataset('obs.nc', chunks={'time': 100})['variable']
mod = xr.open_dataset('mod.nc', chunks={'time': 100})['variable']

# Compute Mean Bias map over the time dimension
bias = MB(obs, mod, axis='time')

# Automatic provenance tracking
print(bias.attrs['history'])
```

### Categorical Skill Scores

```python
from monet_stats.contingency_metrics import HSS, ETS

# Evaluate Heidke Skill Score at a specific threshold
skill = HSS(obs, mod, minval=50.0)
```

### Scaling to Large Datasets (Dask)

Metrics stay lazy on Dask-backed inputs. Decomposable statistics (means,
quantiles on modern backends, correlations, contingency counts, and — when
both inputs are Dask-backed — histogram-based divergences) tree-reduce over
chunks; slice-global statistics (e.g. Wasserstein distance, SAL, ranks)
compute one slice per task and warn when the estimated per-input slice
exceeds ~256 MiB. Size chunks by bytes, not element counts:

```python
import xarray as xr
from monet_stats import recommend_chunks

obs = xr.open_dataset("obs.nc")["variable"]
obs = obs.chunk(recommend_chunks(obs))  # ~128 MiB target per chunk
bias = MB(obs, mod, axis="time")  # lazy until .compute() / write
```

See the [Scaling with Dask](https://noaa-oar-arl.github.io/monet-stats/scaling/)
guide for details.

### Xarray Accessor

Chain operations directly on Xarray objects using the `.monet_stats` namespace:

```python
# Compute monthly climatology and area-weighted mean in one go
result = obs.monet_stats.climatology(freq='month').monet_stats.weighted_spatial_mean()
```

## Documentation

Full API documentation and tutorials are available at:
**[https://noaa-oar-arl.github.io/monet-stats](https://noaa-oar-arl.github.io/monet-stats)**

## CI/CD and Code Quality

This project uses a comprehensive CI/CD pipeline with the following quality checks:

- **Testing**: Multi-Python version testing (3.11-3.12) with 60%+ coverage
- **Code Formatting**: Black and Ruff formatting enforcement
- **Linting**: Ruff and Pycodestyle linting
- **Type Checking**: MyPy static type analysis
- **Provenance**: Mandatory `history` attribute updates on all transformations

### Lazy xarray verification

```python
scorecard = model.monet_stats.verify(
    obs, dim=["time", "cell"], join="exact", weights=cell_area,
    metrics=["MB", "RMSE", "CRMSE", "R", "paired_count"],
)
```

The result retains unreduced dimensions and remains lazy for Dask-backed
inputs. Select only the metrics needed for routine scorecards. The default
bundles retain their historical metric selections, including exact
Spearman in `verify()` and exact median bias in `stats()`.
