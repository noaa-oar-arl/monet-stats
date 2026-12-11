"""
Utility Functions for Statistics (Aero Protocol Compliant).
"""

import warnings
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike


def is_lazy(obj: Any) -> bool:
    """
    Check if an xarray object or array is lazy (Dask-backed) (Aero Protocol).

    Parameters
    ----------
    obj : Any
        Object to check (DataArray, Dataset, or array).

    Returns
    -------
    bool
        True if the object contains chunks (Dask), False otherwise.
    """
    if isinstance(obj, xr.DataArray):
        data = obj.data
        return hasattr(data, "chunks") and data.chunks is not None
    if isinstance(obj, xr.Dataset):
        return any(hasattr(obj[v].data, "chunks") and obj[v].data.chunks is not None for v in obj.data_vars)
    return hasattr(obj, "chunks") and obj.chunks is not None


# Warn when forcing core dimensions into a single chunk would create a task
# larger than this (256 MiB). Such operations are inherently slice-bound:
# they still parallelize over the remaining dimensions, but each task must
# hold the full reduction slice for one non-core chunk.
_SINGLE_CHUNK_WARN_BYTES = 256 * 1024 * 1024


def _is_dask_backed(obj: Any) -> bool:
    """Return True if an xarray object is backed by Dask arrays."""
    if isinstance(obj, xr.DataArray):
        return type(obj.data).__module__.startswith("dask")
    if isinstance(obj, xr.Dataset):
        return any(type(obj[v].data).__module__.startswith("dask") for v in obj.data_vars)
    return type(obj).__module__.startswith("dask")


def _max_itemsize(obj: Any) -> int:
    """Return the largest dtype itemsize among an object's variables."""
    if isinstance(obj, xr.Dataset):
        sizes = [obj[v].dtype.itemsize for v in obj.data_vars]
        return max(sizes) if sizes else 8
    if isinstance(obj, xr.DataArray):
        return obj.dtype.itemsize
    return np.dtype(np.asarray(obj).dtype).itemsize


def _core_task_bytes(obj: Any, dims: Iterable[str]) -> int:
    """Estimate bytes one task must hold if `dims` are forced to a single chunk."""
    dims_set = set(dims)

    def _da_bytes(da: xr.DataArray) -> int:
        chunks = getattr(da.data, "chunks", None)
        total = 1
        for ax, d in enumerate(da.dims):
            if d in dims_set:
                total *= int(da.sizes[d])
            elif chunks:
                total *= int(chunks[ax][0]) if chunks[ax] else int(da.sizes[d])
            else:
                total *= int(da.sizes[d])
        return total * da.dtype.itemsize

    if isinstance(obj, xr.Dataset):
        return max((_da_bytes(obj[v]) for v in obj.data_vars), default=0)
    return _da_bytes(obj)  # type: ignore[arg-type]


def _warn_if_core_chunk_large(obj: Any, dims: Union[str, Iterable[str]]) -> None:
    """Warn if single-chunking `dims` would create an oversized task."""
    dims_list = [dims] if isinstance(dims, str) else list(dims)
    nbytes = _core_task_bytes(obj, dims_list)
    if nbytes > _SINGLE_CHUNK_WARN_BYTES:
        warnings.warn(
            f"monet-stats: forcing dimension(s) {dims_list} into a single chunk needs ~"
            f"{nbytes / 1024**2:.0f} MiB per task, which limits parallelism and worker "
            "memory. Consider smaller chunks along the remaining dimensions "
            "(see monet_stats.recommend_chunks), or a decomposable metric "
            "(sum/mean/histogram-based) where available.",
            UserWarning,
            stacklevel=3,
        )


def _already_single_chunk(obj: Any, dims: Iterable[str]) -> bool:
    """Return True if every requested dimension is already a single chunk."""

    def _da_single(da: xr.DataArray) -> bool:
        chunks = getattr(da.data, "chunks", None)
        if not chunks:
            return True
        return all(len(chunks[da.get_axis_num(d)]) <= 1 for d in dims if d in da.dims)

    if isinstance(obj, xr.Dataset):
        return all(_da_single(obj[v]) for v in obj.data_vars)
    return _da_single(obj)  # type: ignore[arg-type]


def ensure_single_chunk(
    obj: Union[xr.DataArray, xr.Dataset], dim: Union[str, Iterable[str]]
) -> Union[xr.DataArray, xr.Dataset]:
    """
    Ensure specific dimensions are in a single chunk for lazy objects (Aero Protocol).

    Required for operations like apply_ufunc(dask='parallelized') that cannot
    handle chunks along core dimensions. No-op (returns the object
    unchanged) when the dimensions are already single-chunked. Emits a
    ``UserWarning`` when the estimated per-input task slice (core dims ×
    first non-core chunk × itemsize) exceeds 256 MiB, since total task
    memory will be larger still.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Object to rechunk.
    dim : str or iterable of str
        Dimension(s) to rechunk to a single chunk (-1).

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        The object with specified dimensions rechunked to single chunks if it was lazy.
    """
    if not is_lazy(obj):
        return obj

    if isinstance(dim, str):
        dims_to_rechunk = [dim]
    else:
        dims_to_rechunk = list(dim)

    _warn_if_core_chunk_large(obj, dims_to_rechunk)
    if _already_single_chunk(obj, dims_to_rechunk):
        return obj

    # Dask/Xarray rechunking
    dims_to_chunk = {d: -1 for d in dims_to_rechunk}
    return obj.chunk(dims_to_chunk)


def lazy_quantile(obj: Any, q: Any, dim: Any = None, **kwargs: Any) -> Any:
    """
    Compute a quantile without forcing the reduction dimension into one chunk.

    Modern Xarray/Dask can evaluate ``quantile`` over multiple chunks
    (tree/blockwise reduction), which keeps tasks bounded by the input chunk
    size and parallelizes over the reduction axis. Older versions and some
    backends require a single chunk along the core dimension;
    in that case this helper falls back to ``ensure_single_chunk`` (which
    warns if the resulting task would be oversized).

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Object to reduce.
    q : float or iterable of float
        Quantile(s) in [0, 1], passed to ``obj.quantile``.
    dim : str, iterable of str, or None, optional
        Dimension(s) along which to compute the quantile.
    **kwargs
        Additional keyword arguments passed to ``obj.quantile``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        The quantile result, with the same semantics as ``obj.quantile``.
    """
    # Reducing over no dimensions (e.g. a 0-d intermediate after a global
    # max): quantile is the identity. Xarray's Dask quantile path rejects
    # dim=[] for lazy objects, so short-circuit before it.
    if dim is not None and not isinstance(dim, str) and len(list(dim)) == 0:
        return obj

    def _restore_loop_chunks(result: Any) -> Any:
        # Xarray's multi-chunk quantile collapses non-reduced dimensions
        # into a single output chunk; restore the input chunking there.
        if dim is None or not is_lazy(obj):
            return result
        reduce_dims = [dim] if isinstance(dim, str) else list(dim)
        keep = {
            d: int(obj.chunksizes[d][0])
            for d in result.dims
            if d in getattr(obj, "chunksizes", {}) and d not in reduce_dims
        }
        return result.chunk(keep) if keep else result

    try:
        return _restore_loop_chunks(obj.quantile(q, dim=dim, **kwargs))
    except (ValueError, TypeError) as exc:
        if "chunk" not in str(exc).lower():
            raise
    if dim is None:
        dims: Any = list(obj.dims)
    elif isinstance(dim, str):
        dims = [dim]
    else:
        dims = list(dim)
    return _restore_loop_chunks(ensure_single_chunk(obj, dims).quantile(q, dim=dim, **kwargs))


def chunk_bytes(
    obj: Union[xr.DataArray, xr.Dataset],
    chunks: Optional[Dict[str, int]] = None,
) -> int:
    """
    Estimate the uncompressed bytes in the largest chunk of an object.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Object to measure.
    chunks : dict, optional
        Hypothetical chunk sizes per dimension. If None, the object's
        current chunking is used (full size for non-lazy objects).

    Returns
    -------
    int
        Estimated bytes in the largest chunk.
    """
    itemsize = _max_itemsize(obj)
    total = 1
    if chunks is not None:
        for d, size in obj.sizes.items():
            total *= min(int(chunks.get(d, size)), int(size))
        return total * itemsize

    def _da_bytes(da: xr.DataArray) -> int:
        da_chunks = getattr(da.data, "chunks", None)
        n = 1
        for ax, d in enumerate(da.dims):
            if da_chunks and da_chunks[ax]:
                n *= int(max(da_chunks[ax]))
            else:
                n *= int(da.sizes[d])
        return n * da.dtype.itemsize

    if isinstance(obj, xr.Dataset):
        return max((_da_bytes(obj[v]) for v in obj.data_vars), default=0)
    return _da_bytes(obj)


def recommend_chunks(
    obj: Union[xr.DataArray, xr.Dataset],
    target_bytes: int = 128 * 1024 * 1024,
) -> Dict[str, int]:
    """
    Recommend Dask chunk sizes targeting ``target_bytes`` per chunk.

    Dimensions are reduced largest-first: each dimension in turn is shrunk
    to the size that would hit the target given the others, until the
    estimated chunk fits. This is the single implementation behind both
    ``recommend_chunks`` and ``performance.get_chunk_recommendation``.
    The result can be passed directly to
    ``obj.chunk(recommend_chunks(obj))``. Aim for tens to a few hundred MiB
    per chunk, leaving headroom for the several live arrays a metric
    (inputs, differences, squares, ...) may hold at once in a worker.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Object whose dimensions should be chunked.
    target_bytes : int, optional
        Target maximum uncompressed bytes per chunk. Default is 128 MiB.

    Returns
    -------
    dict
        Mapping of dimension name to chunk length, covering every dimension.

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> from monet_stats.utils_stats import recommend_chunks
    >>> da = xr.DataArray(np.zeros((10000, 100, 100)), dims=["time", "lat", "lon"])
    >>> recommend_chunks(da)["time"] < 10000  # time is split
    True
    """
    if target_bytes <= 0:
        raise ValueError("target_bytes must be positive")
    itemsize = _max_itemsize(obj)
    sizes: Dict[str, int] = {d: int(s) for d, s in obj.sizes.items()}
    total_elements = 1
    for length in sizes.values():
        total_elements *= length
    target_elements = target_bytes / itemsize
    if target_elements >= total_elements:
        return dict(sizes)

    chunks = dict(sizes)
    current = float(total_elements)
    # Largest dimensions first (stable for ties: declaration order).
    for dim, size in sorted(sizes.items(), key=lambda kv: kv[1], reverse=True):
        if current <= target_elements:
            break
        other = current / size
        ideal = max(1, int(target_elements / other))
        chunks[dim] = min(ideal, size)
        current = (current / size) * chunks[dim]
    return chunks


def _wrap_partner(arr: Any, dims: Any, coords: Any) -> xr.DataArray:
    """Wrap an ndarray/raw-chunked-array partner as a DataArray (no compute)."""
    sub_coords = {d: coords[d] for d in dims if d in coords}
    if hasattr(arr, "chunks"):
        return xr.DataArray(arr, dims=dims, coords=sub_coords)
    return xr.DataArray(np.asanyarray(arr), dims=dims, coords=sub_coords)


def _partner_ndim(arr: Any) -> int:
    return int(arr.ndim) if hasattr(arr, "ndim") else int(np.ndim(arr))


def _align_mixed_pair(obs: Any, mod: Any) -> Tuple[Any, Any]:
    """
    Wrap an ndarray/raw-chunked-array partner as a DataArray when needed.

    Paired metrics branch on *both* inputs being DataArrays; without this,
    mixed inputs (e.g. lazy obs + ndarray mod) fall into the NumPy path,
    which materializes the DataArray (``np.asarray`` triggers compute) and
    rejects string axes. Wrapping with the DataArray's dims/coords keeps
    mixed calls on the lazy xarray path. Lower-rank partners are wrapped
    with the trailing dimensions (NumPy broadcasting alignment), and pairs
    of raw chunked arrays (e.g. Dask arrays) get invented dim names.
    No-op for Dataset partners.
    """
    try:
        obs_is_da = isinstance(obs, xr.DataArray)
        mod_is_da = isinstance(mod, xr.DataArray)
        obs_is_ds = isinstance(obs, xr.Dataset)
        mod_is_ds = isinstance(mod, xr.Dataset)
        if obs_is_da and not mod_is_da and not mod_is_ds:
            nd = _partner_ndim(mod)
            if nd < obs.ndim:
                dims = list(obs.dims[obs.ndim - nd :]) if nd else []
                mod = _wrap_partner(mod, dims, obs.coords)
            elif nd == obs.ndim:
                if getattr(mod, "shape", None) != obs.shape:
                    try:
                        mod = np.broadcast_to(mod, obs.shape)
                    except Exception:
                        pass
                mod = _wrap_partner(mod, list(obs.dims), obs.coords)
            else:
                lead = [f"dim_{i}" for i in range(nd - obs.ndim)]
                mod = _wrap_partner(mod, lead + list(obs.dims), obs.coords)
        elif mod_is_da and not obs_is_da and not obs_is_ds:
            nd = _partner_ndim(obs)
            if nd < mod.ndim:
                dims = list(mod.dims[mod.ndim - nd :]) if nd else []
                obs = _wrap_partner(obs, dims, mod.coords)
            elif nd == mod.ndim:
                if getattr(obs, "shape", None) != mod.shape:
                    try:
                        obs = np.broadcast_to(obs, mod.shape)
                    except Exception:
                        pass
                obs = _wrap_partner(obs, list(mod.dims), mod.coords)
            else:
                lead = [f"dim_{i}" for i in range(nd - mod.ndim)]
                obs = _wrap_partner(obs, lead + list(mod.dims), mod.coords)
        elif not obs_is_da and not mod_is_da and not obs_is_ds and not mod_is_ds:
            obs_raw = hasattr(obs, "chunks")
            mod_raw = hasattr(mod, "chunks")
            if obs_raw or mod_raw:
                ond, mnd = _partner_ndim(obs), _partner_ndim(mod)
                nd_max = max(ond, mnd)
                dims = [f"dim_{i}" for i in range(nd_max)]
                try:
                    target_shape = np.broadcast_shapes(np.shape(obs), np.shape(mod))
                except Exception:
                    target_shape = None
                if target_shape is not None:
                    if ond == nd_max and getattr(obs, "shape", None) != target_shape:
                        obs = np.broadcast_to(obs, target_shape)
                    if mnd == nd_max and getattr(mod, "shape", None) != target_shape:
                        mod = np.broadcast_to(mod, target_shape)
                obs = _wrap_partner(obs, dims[nd_max - ond :], {})
                mod = _wrap_partner(mod, dims[nd_max - mnd :], {})
    except Exception:
        pass

    # Unify chunking for lazy pairs: arithmetic on mismatched chunks makes
    # Dask refine to the union partition (e.g. chunk sizes 97 vs 31 become
    # 43 irregular blocks), exploding task counts. Rechunking mod to obs's
    # spec is one clean pass and keeps block sizes predictable.
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        try:
            if _is_dask_backed(obs) and _is_dask_backed(mod):
                shared = [d for d in obs.dims if d in mod.dims]
                obs_spec = {d: obs.chunksizes[d] for d in shared}
                if obs_spec != {d: mod.chunksizes[d] for d in shared}:
                    mod = mod.chunk(obs_spec)
        except Exception:
            pass
    return obs, mod


def _align_ensemble_pair(ensemble: Any, obs: Any, axis: Any) -> Tuple[Any, Any]:
    """
    Wrap an ndarray partner for ensemble metrics (CRPS, rank histogram, …).

    ``obs`` has one fewer dimension than ``ensemble`` (no ensemble axis).
    Wrapping keeps mixed calls (lazy ensemble + ndarray obs, or vice versa
    with an integer ``axis``) on the lazy xarray path instead of falling
    back to eager NumPy.
    """
    try:
        if isinstance(ensemble, xr.DataArray) and not isinstance(obs, (xr.DataArray, xr.Dataset)):
            ens_dim = ensemble.dims[axis] if isinstance(axis, int) else axis
            if ens_dim in ensemble.dims:
                obs_dims = [d for d in ensemble.dims if d != ens_dim]
                if _partner_ndim(obs) == len(obs_dims):
                    obs = _wrap_partner(obs, obs_dims, ensemble.coords)
        elif (
            isinstance(obs, xr.DataArray)
            and not isinstance(ensemble, (xr.DataArray, xr.Dataset))
            and isinstance(axis, int)
        ):
            ax = axis if axis >= 0 else obs.ndim + axis
            if 0 <= ax <= obs.ndim and _partner_ndim(ensemble) == obs.ndim + 1:
                ens_dims = list(obs.dims)
                ens_dims.insert(ax, "ensemble")
                ensemble = _wrap_partner(ensemble, ens_dims, obs.coords)
        elif (
            hasattr(ensemble, "chunks")
            and not isinstance(ensemble, (xr.DataArray, xr.Dataset))
            and isinstance(axis, int)
        ):
            # Raw chunked ensemble (e.g. Dask array): invent dim names.
            ax = axis if axis >= 0 else ensemble.ndim + axis
            if 0 <= ax < ensemble.ndim:
                ens_dims = [f"dim_{i}" for i in range(ensemble.ndim)]
                obs_dims = [d for i, d in enumerate(ens_dims) if i != ax]
                if _partner_ndim(obs) == len(obs_dims) and not isinstance(obs, (xr.DataArray, xr.Dataset)):
                    ensemble = _wrap_partner(ensemble, ens_dims, {})
                    obs = _wrap_partner(obs, obs_dims, {})
                elif isinstance(obs, xr.DataArray) and _partner_ndim(obs) == len(obs_dims):
                    ensemble = _wrap_partner(ensemble, ens_dims, obs.coords)
    except Exception:
        pass

    # Unify non-ensemble chunking for lazy pairs (see _align_mixed_pair).
    if isinstance(ensemble, xr.DataArray) and isinstance(obs, xr.DataArray):
        try:
            if _is_dask_backed(ensemble) and _is_dask_backed(obs):
                ens_dim = ensemble.dims[axis] if isinstance(axis, int) else axis
                shared = [d for d in obs.dims if d in ensemble.dims and d != ens_dim]
                ens_spec = {d: ensemble.chunksizes[d] for d in shared}
                if ens_spec != {d: obs.chunksizes[d] for d in shared}:
                    obs = obs.chunk(ens_spec)
        except Exception:
            pass
    return ensemble, obs


def _numpy_axis(ref: Any, axis: Any) -> Any:
    """
    Resolve an axis specification to integer position(s) for NumPy paths.

    Single-input metrics (e.g. ``MP`` uses only mod, ``NO`` only obs) fall
    back to NumPy when their *used* input is an ndarray, even if the unused
    partner is a DataArray carrying dimension names. This maps string
    axes (or names resolved from ``ref``) to positions in ``ref.dims``.
    Returns ``axis`` unchanged when ``ref`` is not a DataArray.
    """
    if not isinstance(ref, xr.DataArray):
        return axis
    resolved = _resolve_axis_to_dim(ref, axis)
    if resolved is None:
        return None
    if isinstance(resolved, str):
        return ref.dims.index(resolved)
    return tuple(ref.dims.index(d) for d in resolved)


def _ioa_sums(obs, mod, dim, *, mean_paired, mask_kind, num_kind, denom_mode, denom_kind="sq", circular=False):
    """
    Two-pass IOA-family sums for aligned Dask-backed DataArrays.

    Pass 1 computes the observation mean (paired-finite when ``mean_paired``
    else unpaired over valid obs). Pass 2 computes numerator and denominator
    partials with centering inside the block. ``mask_kind`` is ``"finite"``
    (both-finite pairing) or ``"notnan"`` (skipna pairing, inf included),
    matching each caller's historical lazy masking. ``denom_mode="both"``
    sums ``(|cm|+|co|)²`` over paired samples; ``"obs"`` sums ``|co|`` over
    valid obs samples. ``circular`` wraps differences to [-180, 180).
    Returns ``(mean_obs, num, denom)`` DataArrays over the non-core dims.
    """
    dims = [dim] if isinstance(dim, str) else list(dim)
    noncore = [d for d in obs.dims if d not in dims]
    if mod.dims != obs.dims and set(mod.dims) == set(obs.dims):
        mod = mod.transpose(*obs.dims)
    obs_b, mod_b = xr.broadcast(obs, mod)
    order = [*noncore, *dims]
    o_t = obs_b.transpose(*order)
    m_t = mod_b.transpose(*order)
    n_non = len(noncore)
    n_core = len(dims)
    core_axes = tuple(range(n_non, n_non + n_core))
    coords = {d: o_t.coords[d] for d in noncore if d in o_t.coords}
    out_chunks = tuple((1,) * len(o_t.chunksizes[d]) if d in dims else tuple(o_t.chunksizes[d]) for d in order)

    def _wrap(da, ncomp):
        return xr.DataArray(da, dims=[*order, "partial"], coords={**coords, "partial": np.arange(ncomp)}).sum(dims)

    def _paired_mask(o, m):
        if mask_kind == "finite":
            return np.isfinite(o) & np.isfinite(m)
        return ~np.isnan(o) & ~np.isnan(m)

    def _obs_mask(o):
        return np.isfinite(o) if mask_kind == "finite" else ~np.isnan(o)

    def _p1(o_blk, m_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        mask = _paired_mask(o, m) if mean_paired else _obs_mask(o)
        return np.stack(
            [
                mask.sum(axis=core_axes, keepdims=True).astype(float),
                np.where(mask, o, 0.0).sum(axis=core_axes, keepdims=True),
            ],
            axis=-1,
        ).astype(float)

    p1 = _wrap(o_t.data.map_blocks(_p1, m_t.data, dtype=float, new_axis=[len(order)], chunks=out_chunks + ((2,),)), 2)
    n_mean = p1.isel(partial=0).drop_vars("partial", errors="ignore")
    mean_o = (p1.isel(partial=1) / n_mean.where(n_mean > 0)).drop_vars("partial", errors="ignore")

    def _expand_mean(arr):
        out = arr
        for _ in range(n_core):
            out = out[..., None]
        return out

    if noncore:
        _spec = tuple(o_t.chunksizes[d] for d in noncore)
        mean_data = _expand_mean(mean_o.data.rechunk(_spec))
    else:
        mean_data = _expand_mean(mean_o.data)

    def _cb(x):
        return (x + 180.0) % 360.0 - 180.0 if circular else x

    def _p2(o_blk, m_blk, mo_blk):
        o = np.asarray(o_blk, dtype=np.float64)
        m = np.asarray(m_blk, dtype=np.float64)
        mo_arr = np.asarray(mo_blk, dtype=np.float64)
        mo = mo_arr.reshape(*mo_arr.shape[:n_non], *([1] * n_core))
        paired = _paired_mask(o, m)
        with np.errstate(invalid="ignore"):
            d = _cb(np.where(paired, o - m, 0.0))
            co = _cb(o - mo)
            cm = _cb(m - mo)
        num_vals = d * d if num_kind == "sq" else np.abs(d)
        num = np.where(paired, num_vals, 0.0).sum(axis=core_axes, keepdims=True)
        if denom_mode == "both":
            denom_vals = (np.abs(cm) + np.abs(co)) ** 2 if denom_kind == "sq" else (np.abs(cm) + np.abs(co))
            denom = np.where(paired, denom_vals, 0.0).sum(axis=core_axes, keepdims=True)
        else:
            omask = paired if mean_paired else _obs_mask(o)
            denom = np.where(omask, np.abs(co), 0.0).sum(axis=core_axes, keepdims=True)
        return np.stack([num, denom], axis=-1).astype(float)

    p2 = _wrap(
        o_t.data.map_blocks(_p2, m_t.data, mean_data, dtype=float, new_axis=[len(order)], chunks=out_chunks + ((2,),)),
        2,
    )
    num = p2.isel(partial=0).drop_vars("partial", errors="ignore")
    denom = p2.isel(partial=1).drop_vars("partial", errors="ignore")
    return mean_o, num, denom


def _resolve_axis_to_dim(
    obj: Any, axis: Optional[Union[int, str, Iterable[Union[int, str]]]]
) -> Optional[Union[str, Iterable[str]]]:
    """
    Resolve axis index or name(s) to Xarray dimension name(s).

    Parameters
    ----------
    obj : Any
        Xarray DataArray or Dataset.
    axis : int, str, or iterable of such, optional
        Axis or dimension along which to compute.

    Returns
    -------
    str or iterable of str, optional
        Dimension name(s) corresponding to the axis.
    """
    # Centralized resolution for Aero Protocol compliance
    if not hasattr(obj, "dims"):
        return axis

    if axis is None:
        return obj.dims

    if isinstance(axis, int):
        return obj.dims[axis]

    if isinstance(axis, str):
        return axis

    if isinstance(axis, Iterable):
        return [obj.dims[a] if isinstance(a, int) else a for a in axis]

    return axis


def matchedcompressed(a1: ArrayLike, a2: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return compressed (non-masked) values from two matched arrays.

    Note: For Xarray DataArrays, this function will trigger a computation if
    the data is Dask-backed, as it returns NumPy ndarrays. For lazy operations,
    prefer using Xarray-native methods with `skipna=True`.

    Parameters
    ----------
    a1 : ArrayLike
        First input array.
    a2 : ArrayLike
        Second input array.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Tuple of (a1_compressed, a2_compressed), both 1D arrays of valid values.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([1, np.nan, 3])
    >>> b = np.array([4, 5, 6])
    >>> matchedcompressed(a, b)
    (array([1., 3.]), array([4., 6.]))
    """
    # Handle Xarray objects by extracting values (triggers computation for Dask)
    if isinstance(a1, (xr.DataArray, xr.Dataset)):
        if hasattr(a1, "data") and hasattr(a1.data, "chunks"):
            warnings.warn(
                "matchedcompressed triggered computation on Dask-backed array. "
                "Consider using backend-agnostic xarray operations instead.",
                UserWarning,
                stacklevel=2,
            )
        a1 = a1.values
    if isinstance(a2, (xr.DataArray, xr.Dataset)):
        if hasattr(a2, "data") and hasattr(a2.data, "chunks"):
            warnings.warn(
                "matchedcompressed triggered computation on Dask-backed array. "
                "Consider using backend-agnostic xarray operations instead.",
                UserWarning,
                stacklevel=2,
            )
        a2 = a2.values

    # Convert to masked arrays to handle existing masks and NaNs
    a1_m = np.ma.masked_invalid(a1)
    a2_m = np.ma.masked_invalid(a2)

    # Handle mismatched shapes by truncating both to the minimum size
    if a1_m.shape != a2_m.shape:
        min_size = min(a1_m.size, a2_m.size)
        a1_m = a1_m.flat[:min_size]
        a2_m = a2_m.flat[:min_size]

    mask = np.ma.getmaskarray(a1_m) | np.ma.getmaskarray(a2_m)
    a1_matched = np.ma.masked_where(mask, a1_m)
    a2_matched = np.ma.masked_where(mask, a2_m)

    return a1_matched.compressed(), a2_matched.compressed()


def _update_history(obj: Any, metric_name: str) -> Any:
    """
    Update the scientific history attribute of an xarray object.

    Parameters
    ----------
    obj : Any
        The object to update.
    metric_name : str
        The name of the metric or operation performed.

    Returns
    -------
    Any
        The original object with an updated history attribute if applicable.
    """
    if hasattr(obj, "attrs"):
        try:
            timestamp = pd.Timestamp.now().isoformat()
            new_entry = f"[{timestamp}] Calculated {metric_name} using monet-stats."
            if obj.attrs is not None:
                history = obj.attrs.get("history", "")
                obj.attrs["history"] = f"{history}\n{new_entry}".strip()
            else:
                obj.attrs = {"history": new_entry}
        except Exception:
            pass
    return obj


def matchmasks(a1: Any, a2: Any) -> Tuple[Any, Any]:
    """
    Match and combine masks from two arrays or align Xarray objects (Aero Protocol).

    Parameters
    ----------
    a1 : Any
        First input array or DataArray.
    a2 : Any
        Second input array or DataArray.

    Returns
    -------
    Tuple[Any, Any]
        Tuple of (a1_matched, a2_matched).
    """
    if isinstance(a1, (xr.DataArray, xr.Dataset)) and isinstance(a2, (xr.DataArray, xr.Dataset)):
        return xr.align(a1, a2, join="inner")

    a1_arr = np.asanyarray(a1)
    a2_arr = np.asanyarray(a2)

    # Unify mask handling for numpy
    a1_m = np.ma.masked_invalid(a1_arr)
    a2_m = np.ma.masked_invalid(a2_arr)

    common_mask = np.ma.getmaskarray(a1_m) | np.ma.getmaskarray(a2_m)
    return np.ma.masked_where(common_mask, a1_m), np.ma.masked_where(common_mask, a2_m)


def circlebias(b: ArrayLike) -> Any:
    """
    Circular bias (wrapped to [-180, 180] degrees) (Aero Protocol).

    Handles both dense and masked arrays, as well as Xarray/Dask objects.

    Parameters
    ----------
    b : ArrayLike
        Difference between two wind directions (degrees).

    Returns
    -------
    Any
        Circularly wrapped difference (degrees).

    Examples
    --------
    >>> circlebias(190)
    -170
    >>> circlebias(-190)
    170
    """
    if isinstance(b, (xr.DataArray, xr.Dataset)):
        res = (b + 180) % 360 - 180
        return _update_history(res, "circlebias")

    # Handle both dense and masked numpy arrays
    b_arr = np.ma.masked_invalid(b)
    res_arr = (b_arr + 180) % 360 - 180

    if not np.ma.is_masked(res_arr) and not isinstance(b, np.ma.MaskedArray):
        if np.issubdtype(res_arr.dtype, np.floating):
            return res_arr.filled(np.nan)
        return np.ma.getdata(res_arr)

    return res_arr


def _nanmask_inputs(
    obs: Any,
    mod: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return a matched, NaN-masked pair of NumPy arrays (non-lazy path).

    Both arrays are converted to float, invalid values (NaN, Inf) are masked
    pairwise so that any position invalid in either array is masked in both.
    This is the canonical helper for NumPy fallback paths that need consistent
    NaN handling without triggering Dask computation on xarray inputs.

    Parameters
    ----------
    obs : array-like
        Observed values.
    mod : array-like
        Model or predicted values.

    Returns
    -------
    Tuple[np.ma.MaskedArray, np.ma.MaskedArray]
        Pairwise-masked arrays with a combined mask applied to both.

    Notes
    -----
    NaN policy: pairwise deletion — any position where *either* input is NaN/Inf
    is excluded from both outputs.
    """
    o = np.ma.masked_invalid(np.asarray(obs, dtype=float))
    m = np.ma.masked_invalid(np.asarray(mod, dtype=float))
    combined = np.ma.getmaskarray(o) | np.ma.getmaskarray(m)
    return np.ma.masked_where(combined, o, copy=False), np.ma.masked_where(combined, m, copy=False)


def circlebias_m(b: ArrayLike) -> Any:
    """
    Robust circular bias for wind direction (Alias for circlebias).

    Parameters
    ----------
    b : ArrayLike
        Difference between two wind directions (degrees).

    Returns
    -------
    Any
        Circularly wrapped difference.
    """
    return circlebias(b)


def angular_difference(angle1: ArrayLike, angle2: ArrayLike, units: str = "degrees") -> Any:
    """
    Calculate the smallest angular difference between two angles (Aero Protocol).

    Backend-agnostic (supports NumPy and Xarray/Dask).

    Parameters
    ----------
    angle1 : ArrayLike
        First angle(s).
    angle2 : ArrayLike
        Second angle(s).
    units : str, optional
        Units of angles ('degrees' or 'radians'). Default is 'degrees'.

    Returns
    -------
    Any
        Smallest angular difference between the two angles.
    """
    if units == "degrees":
        max_val = 360.0
    elif units == "radians":
        max_val = 2 * np.pi
    else:
        raise ValueError("units must be 'degrees' or 'radians'")

    if isinstance(angle1, (xr.DataArray, xr.Dataset)) or isinstance(angle2, (xr.DataArray, xr.Dataset)):
        if isinstance(angle1, (xr.DataArray, xr.Dataset)) and isinstance(angle2, (xr.DataArray, xr.Dataset)):
            angle1, angle2 = xr.align(angle1, angle2, join="inner")

        diff = abs(angle1 - angle2)
        result = xr.where(diff > max_val / 2, max_val - diff, diff)
        return _update_history(result, "angular_difference")

    angle1_arr = np.asanyarray(angle1)
    angle2_arr = np.asanyarray(angle2)
    diff = np.abs(angle1_arr - angle2_arr)
    return np.minimum(diff, max_val - diff)


def rmse(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Calculate Root Mean Square Error (Alias for error_metrics.RMSE).

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model or predicted values.
    axis : Union[int, str, Iterable], optional
        Axis along which to compute RMSE.

    Returns
    -------
    Union[np.number, np.ndarray, xr.DataArray]
        Root mean square error.
    """
    from .error_metrics import RMSE

    res = RMSE(obs, mod, axis=axis)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, "rmse")
    return res


def mae(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Calculate Mean Absolute Error (Alias for error_metrics.MAE).

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model or predicted values.
    axis : Union[int, str, Iterable], optional
        Axis along which to compute MAE.

    Returns
    -------
    Union[np.number, np.ndarray, xr.DataArray]
        Mean absolute error.
    """
    from .error_metrics import MAE

    res = MAE(obs, mod, axis=axis)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, "mae")
    return res


def correlation(
    x: Union[np.ndarray, xr.DataArray],
    y: Union[np.ndarray, xr.DataArray],
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[np.number, np.ndarray, xr.DataArray]:
    """
    Calculate Pearson correlation coefficient (Alias for correlation_metrics.pearsonr).

    Parameters
    ----------
    x : Union[np.ndarray, xr.DataArray]
        First variable.
    y : Union[np.ndarray, xr.DataArray]
        Second variable.
    axis : Union[int, str, Iterable], optional
        Axis along which to compute correlation.

    Returns
    -------
    Union[np.number, np.ndarray, xr.DataArray]
        Pearson correlation coefficient.

    Raises
    ------
    ValueError
        If input arrays are empty.
    """
    if hasattr(x, "size") and x.size == 0:
        raise ValueError("Input arrays cannot be empty")
    if hasattr(y, "size") and y.size == 0:
        raise ValueError("Input arrays cannot be empty")

    from .correlation_metrics import pearsonr

    res = pearsonr(x, y, axis=axis)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, "correlation")
    return res


def _validate_weights(values):
    if np.any((values < 0) | np.isinf(values)):
        raise ValueError("Weights must be finite and nonnegative where present.")
    return np.where(np.isnan(values), 0.0, values)


def _prepare_weights(weights, template, *, join="exact"):
    if weights is None:
        return None
    if not isinstance(weights, xr.DataArray):
        from itertools import combinations

        values = weights if hasattr(weights, "chunks") else np.asarray(weights)
        matches = [
            dims
            for dims in combinations(template.dims, values.ndim)
            if tuple(template.sizes[dim] for dim in dims) == values.shape
        ]
        if len(matches) != 1:
            raise ValueError("Weight shape is ambiguous or incompatible. Supply weights as a labeled DataArray.")
        weights = xr.DataArray(values, dims=matches[0])
    if not set(weights.dims).issubset(template.dims):
        raise ValueError("Weight dimensions must be a subset of the paired input dimensions.")
    if join == "inner":
        shared_indexes = weights.indexes.keys() & template.indexes.keys() & set(weights.dims)
        selection = {name: template.indexes[name] for name in shared_indexes}
        try:
            weights = weights.sel(selection)
        except KeyError as exc:
            raise ValueError("Labeled weights must cover all aligned sample coordinates.") from exc
    weights, _ = xr.align(weights, template, join="exact", copy=False)
    return xr.apply_ufunc(_validate_weights, weights, dask="parallelized", output_dtypes=[float])


def _prepare_pairs(obs, mod, *, join="inner", weights=None, minval=None, maxval=None):
    if join not in ("inner", "exact"):
        raise ValueError("join must be 'inner' or 'exact'.")
    obs, mod = xr.align(obs, mod, join=join, copy=False)
    obs, mod = xr.broadcast(obs, mod)
    weights = _prepare_weights(weights, obs, join=join)
    observed = np.isfinite(obs)
    if minval is not None:
        observed = observed & (obs >= minval)
    if maxval is not None:
        observed = observed & (obs <= maxval)
    paired = observed & np.isfinite(mod)
    usable = paired if weights is None else paired & (weights > 0)
    return obs.where(usable), mod.where(usable), weights, observed, paired


def _finite_pairs(obs, mod):
    obs, mod = xr.align(obs, mod, join="inner", copy=False)
    valid = np.isfinite(obs) & np.isfinite(mod)
    return obs.where(valid), mod.where(valid)


def _skill_score(forecast_error, reference_error):
    return 1.0 - forecast_error / reference_error.where(reference_error > 0)


def _reference_pairs(obs, mod, reference, weights):
    obs, mod, reference = xr.align(obs, mod, reference, join="inner", copy=False)
    obs, mod, reference = xr.broadcast(obs, mod, reference)
    obs, mod, weights, _, paired = _prepare_pairs(obs.where(np.isfinite(reference)), mod, weights=weights)
    return obs.astype("float64"), mod.astype("float64"), reference.where(paired).astype("float64"), weights
