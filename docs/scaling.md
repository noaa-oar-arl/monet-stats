# Scaling with Dask

MONET-Stats metrics are lazy: on Dask-backed xarray inputs they build a task
graph and return a lazy result instead of computing eagerly. How well a
metric parallelizes depends on whether its statistic can be decomposed over
chunks.

## Choosing chunks

Requires the Dask extra: `pip install monet-stats[dask]`.

Chunk so that one chunk is tens to a few hundred MiB uncompressed, leaving
headroom for the several live arrays a metric holds per worker (inputs,
differences, squares, masks):

```python
import xarray as xr
from monet_stats import recommend_chunks, chunk_bytes

ds = xr.open_dataset("model.nc", chunks={})  # read metadata only
chunks = recommend_chunks(ds["temperature"], target_bytes=128 * 1024**2)
print(chunk_bytes(ds["temperature"], chunks) / 1024**2, "MiB per chunk")
obs = ds["temperature"].chunk(chunks)
```

Align chunks with the reduction you will perform: if you reduce over
`time`, splitting `time` across chunks is fine for decomposable metrics and
lets Dask tree-reduce; if you reduce over space per time step, keep spatial
blocks intact where the metric needs neighborhoods.

## Decomposable metrics (chunk-parallel reductions)

These combine per-chunk partial results, so any chunking along the
reduction axis works and task size stays bounded by the input chunk size:

- Mean-type error metrics (`MB`, `RMSE`, `MSE`, weighted variants, …) —
  sums/means via xarray tree reductions.
- Median/quantile metrics (`MdnB`, `MdnO`, `NMdnB`, `percentile`, robust
  normalization) — xarray's multi-chunk quantile on modern backends (older
  backends fall back to a single chunk, with the warning below). Output loop
  dimensions keep the input chunking.
- Correlation/regression (`pearsonr`, `R2`, `KGE`, `taylor_skill`, `CCC`,
  `AC`, `RMSEs`, `RMSEu`, …) — paired moment partials per chunk (counts and
  sums in pass 1, centered sums of squares/cross-products in pass 2).
- Contingency metrics (`HSS`, `ETS`, …) — per-chunk contingency counts.
- Histogram-based distribution metrics (`KLDivergence`,
  `JensenShannonDivergence`, `MutualInformation`) — per-chunk histograms
  summed over the reduction axis whenever **either** input is Dask-backed
  (the eager partner is wrapped as lazily-chunked Dask over the in-memory
  array). Bin edges remain per-slice (combined obs/mod min/max) unless
  `bin_range` is given. The reliability diagram is decomposable for all
  inputs: per-bin sums over fixed [0, 1] probability bins.

## Slice-global metrics (single chunk per slice)

Some statistics need the whole reduction slice at once (sorted samples,
ranks, whole fields). For these, the reduction dimension is computed as one
chunk per output slice; all other dimensions still parallelize. When the
estimated per-input slice (reduction dims × first non-core chunk ×
itemsize) exceeds 256 MiB, a `UserWarning` is issued — shrink chunks along
the non-reduction dimensions to bound task memory. Note the estimate covers
one input array; total task memory (both inputs, copies — e.g. Sinkhorn's
cost matrix) can be much larger:

- `WassersteinDistance`, `EnergyDistance`, `SinkhornDistance`
- `SAL` (whole spatial field per time), `find_storm_centers` (whole-field filter)
- `CRPS` / `rank_histogram` (ensemble axis), `spearmanr`, `kendalltau`
- `DynamicTimeWarping`, `CrossWaveletTransform`, `PhaseError`, block bootstrap,
  FFT/Welch filtering and linear detrend along a series (KZ filtering uses
  overlapped blocks on Dask and only single-chunks on fallback; constant
  detrend is a decomposable mean subtraction)

Mixed inputs are fine for shape-matching pairs: pairing a lazy DataArray
with an ndarray (or vice versa) wraps the ndarray with the DataArray's
dims/coords and stays on the lazy path instead of materializing (ensemble
metrics require an integer `axis` for the ndarray-ensemble direction).
(`find_storm_center` — singular — is a tree reduction over the stacked
spatial axis and needs no single chunk, but it computes its index
reduction at call time to return concrete center coordinates.)

## Rules of thumb

1. Select variables and time ranges *before* opening with chunks; don't
   carry unused dimensions through metric graphs.
2. Give paired obs/mod the same chunking along shared dimensions to avoid
   implicit rechunking during arithmetic.
3. Compute at the application boundary: call `.compute()` (or write to
   disk) once, at the end — not inside library-style workflows.
4. Check `result.data.chunks` and, for large jobs, the Dask dashboard
   (task count, worker memory, spill) before scaling up.
