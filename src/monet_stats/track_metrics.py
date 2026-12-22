"""
Hurricane and Tropical Cyclone Track Statistics (Aero Protocol Compliant).
"""

from typing import Optional, Union

import numpy as np
import xarray as xr

from .utils_stats import _align_mixed_pair, _update_history, ensure_single_chunk


def haversine_distance(
    lat1: Union[xr.DataArray, np.ndarray],
    lon1: Union[xr.DataArray, np.ndarray],
    lat2: Union[xr.DataArray, np.ndarray],
    lon2: Union[xr.DataArray, np.ndarray],
    radius: float = 6371.0,
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the great-circle distance between two points on the Earth (Haversine formula).

    Parameters
    ----------
    lat1, lon1 : Union[xr.DataArray, np.ndarray]
        Latitude and longitude of the first point(s) in decimal degrees.
    lat2, lon2 : Union[xr.DataArray, np.ndarray]
        Latitude and longitude of the second point(s) in decimal degrees.
    radius : float, optional
        Radius of the Earth in km. Default is 6371.0 km.

    Returns
    -------
    Union[xr.DataArray, np.ndarray]
        Great-circle distance in km (or same units as radius).
    """

    def _haversine_numpy(l1, ln1, l2, ln2, r):
        from ._engine.runtime import has_rust_core, rust_core

        if has_rust_core():
            b1, b2, b3, b4 = np.broadcast_arrays(l1, ln1, l2, ln2)
            shp = b1.shape
            res = rust_core.haversine_f64(
                np.ascontiguousarray(b1, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(b2, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(b3, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(b4, dtype=np.float64).reshape(-1),
                float(r),
            )
            return res.reshape(shp) if shp else float(res[0])
        p1, lm1 = np.radians(l1), np.radians(ln1)
        p2, lm2 = np.radians(l2), np.radians(ln2)
        dp = p2 - p1
        dlm = lm2 - lm1
        a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlm / 2.0) ** 2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        return r * c

    if any(isinstance(x, xr.DataArray) for x in [lat1, lon1, lat2, lon2]):
        return xr.apply_ufunc(
            _haversine_numpy,
            lat1,
            lon1,
            lat2,
            lon2,
            kwargs={"r": radius},
            dask="parallelized",
            output_dtypes=[float],
        )

    return _haversine_numpy(lat1, lon1, lat2, lon2, radius)


def track_error(
    obs_lat: Union[xr.DataArray, np.ndarray],
    obs_lon: Union[xr.DataArray, np.ndarray],
    mod_lat: Union[xr.DataArray, np.ndarray],
    mod_lon: Union[xr.DataArray, np.ndarray],
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the track error (distance) between observed and modeled positions.

    Parameters
    ----------
    obs_lat, obs_lon : Union[xr.DataArray, np.ndarray]
        Observed latitude and longitude.
    mod_lat, mod_lon : Union[xr.DataArray, np.ndarray]
        Model/predicted latitude and longitude.

    Returns
    -------
    Union[xr.DataArray, np.ndarray]
        Track error in km.
    """
    res = haversine_distance(obs_lat, obs_lon, mod_lat, mod_lon)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, "track_error")
    return res


def bearing(
    lat1: Union[xr.DataArray, np.ndarray],
    lon1: Union[xr.DataArray, np.ndarray],
    lat2: Union[xr.DataArray, np.ndarray],
    lon2: Union[xr.DataArray, np.ndarray],
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the initial bearing (forward azimuth) from point 1 to point 2.

    Parameters
    ----------
    lat1, lon1 : Union[xr.DataArray, np.ndarray]
        Latitude and longitude of the starting point(s).
    lat2, lon2 : Union[xr.DataArray, np.ndarray]
        Latitude and longitude of the destination point(s).

    Returns
    -------
    Union[xr.DataArray, np.ndarray]
        Initial bearing in degrees (0 to 360).
    """

    def _bearing_numpy(l1, ln1, l2, ln2):
        from ._engine.runtime import has_rust_core, rust_core

        if has_rust_core():
            b1, b2, b3, b4 = np.broadcast_arrays(l1, ln1, l2, ln2)
            shp = b1.shape
            res = rust_core.bearing_f64(
                np.ascontiguousarray(b1, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(b2, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(b3, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(b4, dtype=np.float64).reshape(-1),
            )
            return res.reshape(shp) if shp else float(res[0])
        p1, lm1 = np.radians(l1), np.radians(ln1)
        p2, lm2 = np.radians(l2), np.radians(ln2)
        dlm = lm2 - lm1
        y = np.sin(dlm) * np.cos(p2)
        x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlm)
        theta = np.degrees(np.arctan2(y, x))
        return (theta + 360) % 360

    if any(isinstance(x, xr.DataArray) for x in [lat1, lon1, lat2, lon2]):
        return xr.apply_ufunc(_bearing_numpy, lat1, lon1, lat2, lon2, dask="parallelized", output_dtypes=[float])

    return _bearing_numpy(lat1, lon1, lat2, lon2)


def along_track_error(
    obs_lat: Union[xr.DataArray, np.ndarray],
    obs_lon: Union[xr.DataArray, np.ndarray],
    mod_lat: Union[xr.DataArray, np.ndarray],
    mod_lon: Union[xr.DataArray, np.ndarray],
    prev_obs_lat: Union[xr.DataArray, np.ndarray],
    prev_obs_lon: Union[xr.DataArray, np.ndarray],
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the along-track error component.

    Parameters
    ----------
    obs_lat, obs_lon : Union[xr.DataArray, np.ndarray]
        Observed positions at time t.
    mod_lat, mod_lon : Union[xr.DataArray, np.ndarray]
        Model positions at time t.
    prev_obs_lat, prev_obs_lon : Union[xr.DataArray, np.ndarray]
        Observed positions at time t-1 (defines motion vector).

    Returns
    -------
    Union[xr.DataArray, np.ndarray]
        Along-track error in km. Positive means model is ahead of observations.
    """
    # Distance from obs to mod
    d_om = haversine_distance(obs_lat, obs_lon, mod_lat, mod_lon)

    # Bearing from obs to mod
    theta_om = np.deg2rad(bearing(obs_lat, obs_lon, mod_lat, mod_lon))

    # Bearing of motion (from prev_obs to obs)
    theta_motion = np.deg2rad(bearing(prev_obs_lat, prev_obs_lon, obs_lat, obs_lon))

    # Relative angle
    delta_theta = theta_om - theta_motion

    res = d_om * np.cos(delta_theta)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, "along_track_error")
    return res


def cross_track_error(
    obs_lat: Union[xr.DataArray, np.ndarray],
    obs_lon: Union[xr.DataArray, np.ndarray],
    mod_lat: Union[xr.DataArray, np.ndarray],
    mod_lon: Union[xr.DataArray, np.ndarray],
    prev_obs_lat: Union[xr.DataArray, np.ndarray],
    prev_obs_lon: Union[xr.DataArray, np.ndarray],
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the cross-track error component.

    Parameters
    ----------
    obs_lat, obs_lon : Union[xr.DataArray, np.ndarray]
        Observed positions at time t.
    mod_lat, mod_lon : Union[xr.DataArray, np.ndarray]
        Model positions at time t.
    prev_obs_lat, prev_obs_lon : Union[xr.DataArray, np.ndarray]
        Observed positions at time t-1 (defines motion vector).

    Returns
    -------
    Union[xr.DataArray, np.ndarray]
        Cross-track error in km. Positive means model is to the right of observations.
    """
    # Distance from obs to mod
    d_om = haversine_distance(obs_lat, obs_lon, mod_lat, mod_lon)

    # Bearing from obs to mod
    theta_om = np.deg2rad(bearing(obs_lat, obs_lon, mod_lat, mod_lon))

    # Bearing of motion (from prev_obs to obs)
    theta_motion = np.deg2rad(bearing(prev_obs_lat, prev_obs_lon, obs_lat, obs_lon))

    # Relative angle
    delta_theta = theta_om - theta_motion

    res = d_om * np.sin(delta_theta)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, "cross_track_error")
    return res


def find_storm_centers(
    data: xr.DataArray,
    lat_dim: str = "lat",
    lon_dim: str = "lon",
    method: str = "min",
    window_size: int = 5,
    threshold: Optional[float] = None,
) -> xr.DataArray:
    """
    Find multiple storm centers (local extrema) in a field.

    Returns a boolean mask where True indicates a detected center.

    Parameters
    ----------
    data : xarray.DataArray
        Input field (e.g., MSLP or wind speed).
    lat_dim, lon_dim : str
        Names of spatial dimensions.
    method : str, optional
        'min' for local minima, 'max' for local maxima. Default is 'min'.
    window_size : int, optional
        Size of the neighborhood for local extremum detection. Default is 5.
    threshold : float, optional
        Value threshold to filter centers (e.g., min pressure < threshold).

    Returns
    -------
    xarray.DataArray
        Boolean mask of detected centers.
    """
    from scipy.ndimage import maximum_filter, minimum_filter

    def _find_centers_np(arr, method, size, thresh):
        if method == "min":
            extrema = minimum_filter(arr, size=size) == arr
            if thresh is not None:
                extrema &= arr <= thresh
        else:
            extrema = maximum_filter(arr, size=size) == arr
            if thresh is not None:
                extrema &= arr >= thresh
        return extrema

    from ._engine.runtime import allow_rayon_in_task, has_rust_core, rust_core
    from .utils_stats import _is_dask_backed

    # SciPy's separable filters are faster when a complete plane fits in a
    # modest task. Keep the tiled halo path for larger Dask planes.
    plane_bytes = data.sizes.get(lat_dim, 0) * data.sizes.get(lon_dim, 0) * data.dtype.itemsize
    use_rust = has_rust_core()
    if use_rust and _is_dask_backed(data) and plane_bytes > 32 * 1024**2:
        noncore = [d for d in data.dims if d not in (lat_dim, lon_dim)]
        d_t = data.transpose(*noncore, lat_dim, lon_dim)
        n_non = len(noncore)
        pad = window_size // 2
        is_min = method == "min"
        thr_opt = None if threshold is None else float(threshold)
        if (
            _is_dask_backed(d_t)
            and pad > 0
            and min(d_t.chunksizes[lat_dim]) >= pad
            and min(d_t.chunksizes[lon_dim]) >= pad
        ):
            import dask.array as da

            y_ax, x_ax = n_non, n_non + 1
            ov = da.overlap.overlap(
                d_t.astype(np.float64).data,
                depth={ax: (pad if ax in (y_ax, x_ax) else 0) for ax in range(d_t.ndim)},
                boundary={ax: ("reflect" if ax in (y_ax, x_ax) else 0) for ax in range(d_t.ndim)},
            )

            def _sc_blk(blk):
                nb_s = blk.shape[:n_non]
                no = int(np.prod(nb_s, dtype=int)) if n_non else 1
                res_b = rust_core.storm_centers_f64(
                    np.ascontiguousarray(blk, dtype=np.float64).reshape(no, blk.shape[y_ax], blk.shape[x_ax]),
                    int(window_size),
                    is_min,
                    pad,
                    pad,
                    allow_rayon_in_task(True),
                    thr_opt,
                )
                return res_b.reshape(*nb_s, blk.shape[y_ax] - 2 * pad, blk.shape[x_ax] - 2 * pad)

            out_chunks = tuple(d_t.chunksizes[d] for d in d_t.dims)
            res_da = ov.map_blocks(_sc_blk, dtype=bool, chunks=out_chunks)
            res = xr.DataArray(res_da, dims=d_t.dims, coords=d_t.coords, attrs=data.attrs).transpose(*data.dims)
            return _update_history(res, f"find_storm_centers ({method})")
    # Ensure spatial dimensions are together for the filter
    data = ensure_single_chunk(data, [lat_dim, lon_dim])

    if (
        use_rust
        and isinstance(data.data, np.ndarray)
        and window_size >= 31
        and data.dtype.kind == "f"
        and data.dtype.itemsize <= 8
        and (threshold is None or np.isfinite(threshold))
    ):

        def _whole_plane_centers(block):
            # Keep SciPy's established behavior for NaNs in the whole-plane path.
            if np.isnan(block).any():
                result = np.empty(block.shape, dtype=bool)
                for index in np.ndindex(block.shape[:-2]):
                    result[index] = _find_centers_np(block[index], method, window_size, threshold)
                return result
            ny, nx = block.shape[-2:]
            if ny == 0 or nx == 0:
                return np.zeros(block.shape, dtype=bool)
            batch = np.ascontiguousarray(block, dtype=np.float64).reshape(-1, ny, nx)
            return rust_core.storm_centers_f64(
                batch,
                window_size,
                method == "min",
                0,
                0,
                True,
                threshold,
            ).reshape(block.shape)

        result = xr.apply_ufunc(
            _whole_plane_centers,
            data,
            input_core_dims=[[lat_dim, lon_dim]],
            output_core_dims=[[lat_dim, lon_dim]],
            dask="parallelized",
            output_dtypes=[bool],
            keep_attrs=True,
        )
        return _update_history(result, f"find_storm_centers ({method})")

    # vectorize=True: the filter must run per 2D (lat, lon) slice. Without
    # it, scipy filters along every block axis, so results would depend on
    # loop-dimension chunking (and eagerly filter across time as well).
    res = xr.apply_ufunc(
        _find_centers_np,
        data,
        input_core_dims=[[lat_dim, lon_dim]],
        output_core_dims=[[lat_dim, lon_dim]],
        kwargs={"method": method, "size": window_size, "thresh": threshold},
        vectorize=True,
        dask="parallelized",
        output_dtypes=[bool],
        keep_attrs=True,
    )

    return _update_history(res, f"find_storm_centers ({method})")


def find_storm_center(
    data: xr.DataArray,
    lat_dim: str = "lat",
    lon_dim: str = "lon",
    method: str = "min",
    dim: Optional[Union[str, list]] = None,
) -> xr.Dataset:
    """
    Find the storm center coordinates (lat, lon) lazily without mid-graph Dask `.compute()`.
    """
    if method not in ("min", "max"):
        raise ValueError("method must be 'min' or 'max'")

    nx = data.sizes[lon_dim]
    reduce_dims = [lat_dim, lon_dim]
    if not nx or not data.sizes[lat_dim]:
        empty = xr.full_like(data.sum(reduce_dims), np.nan, dtype=float)
        return _update_history(xr.Dataset({"lat": empty, "lon": empty}), f"find_storm_center ({method})")

    pixel_dim = "__monet_pixel"
    while pixel_dim in data.coords or pixel_dim in data.dims:
        pixel_dim += "_"
    pixels = data.stack({pixel_dim: reduce_dims}, create_index=False)
    extreme = pixels.min(pixel_dim, skipna=True) if method == "min" else pixels.max(pixel_dim, skipna=True)
    # Equality gives the first actual match even when the extremum is infinite.
    index = (pixels == extreme).argmax(pixel_dim)
    lat_vals = np.asarray(data.coords[lat_dim].values) if lat_dim in data.coords else np.arange(data.sizes[lat_dim])
    lon_vals = np.asarray(data.coords[lon_dim].values) if lon_dim in data.coords else np.arange(nx)

    def _center_coords(flat_idx, value):
        iy, ix = np.divmod(flat_idx, nx)
        lat = lat_vals[iy] if lat_vals.ndim == 1 else lat_vals[iy, ix]
        lon = lon_vals[ix] if lon_vals.ndim == 1 else lon_vals[iy, ix]
        valid = ~np.isnan(value)
        return np.where(valid, lat, np.nan), np.where(valid, lon, np.nan)

    res_lat, res_lon = xr.apply_ufunc(
        _center_coords, index, extreme, output_core_dims=[[], []], dask="parallelized", output_dtypes=[float, float]
    )
    return _update_history(xr.Dataset({"lat": res_lat, "lon": res_lon}), f"find_storm_center ({method})")


def translation_speed(
    lat: Union[xr.DataArray, np.ndarray],
    lon: Union[xr.DataArray, np.ndarray],
    time: Optional[Union[xr.DataArray, np.ndarray]] = None,
    dim: str = "time",
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the translation speed of a track.

    Parameters
    ----------
    lat, lon : Union[xr.DataArray, np.ndarray]
        Latitudes and longitudes of the track.
    time : Union[xr.DataArray, np.ndarray], optional
        Timestamps. If None, assumes lat/lon are Xarray and uses 'time' coordinate.
    dim : str, optional
        Dimension along which to compute speed. Default is 'time'.

    Returns
    -------
    Union[xr.DataArray, np.ndarray]
        Translation speed in km/h. Returns same length as input, with NaN at the start.
    """
    lat, lon = _align_mixed_pair(lat, lon)
    if isinstance(lat, xr.DataArray):
        if time is None:
            time = lat[dim]
        elif not isinstance(time, xr.DataArray):
            time = xr.DataArray(
                time if hasattr(time, "chunks") else np.asanyarray(time), dims=lat.dims, coords=lat.coords
            )

        # Use shift to get previous positions
        lat_prev = lat.shift({dim: 1})
        lon_prev = lon.shift({dim: 1})

        dist = haversine_distance(lat_prev, lon_prev, lat, lon)

        # Calculate time difference in hours
        dt = time.diff(dim)
        # Ensure dt is in hours
        if np.issubdtype(dt.dtype, np.timedelta64):
            dt_hours = dt / np.timedelta64(1, "h")
        else:
            # Assume it's already numeric and in some unit, but better to be safe
            dt_hours = dt

        # Positional division (dt has n-1 entries); prepend NaN to restore
        # the original length. Label alignment would fail when the time
        # labels are absent or offset by the diff.
        speed_inner = dist.isel({dim: slice(1, None)}) / dt_hours
        speed = xr.concat([dist.isel({dim: 0}) * np.nan, speed_inner], dim=dim)
        return _update_history(speed, "translation_speed")

    # NumPy path
    lat_arr = np.asanyarray(lat)
    lon_arr = np.asanyarray(lon)

    dist = haversine_distance(lat_arr[:-1], lon_arr[:-1], lat_arr[1:], lon_arr[1:])

    if time is not None:
        time_arr = np.asanyarray(time)
        dt = np.diff(time_arr)
        if np.issubdtype(dt.dtype, np.timedelta64):
            dt_hours = dt / np.timedelta64(1, "h")
        else:
            dt_hours = dt
    else:
        raise ValueError("time must be provided for translation_speed when using NumPy arrays.")

    # Prepend NaN to match input length
    speed = np.zeros_like(lat_arr, dtype=float)
    speed[0] = np.nan
    speed[1:] = dist / dt_hours
    return speed


__all__ = [
    "haversine_distance",
    "track_error",
    "bearing",
    "along_track_error",
    "cross_track_error",
    "translation_speed",
    "find_storm_center",
    "find_storm_centers",
]
