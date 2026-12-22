use monet_stats_core::kernels::*;
use monet_stats_core::{
    accumulate_grouped_batch, accumulate_grouped_pass2, merge_state_slice, num_rayon_threads,
    Layout, Pass2Flags, Pass2Layout, PlanFlags, SampleFloat,
};
use numpy::ndarray::{Array2, Array3, Array4};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyUntypedArrayMethods,
    PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn shape_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn require(condition: bool, message: &'static str) -> PyResult<()> {
    if condition { Ok(()) } else { Err(PyValueError::new_err(message)) }
}

fn checked_elements(shape: &[usize]) -> PyResult<usize> {
    shape.iter().try_fold(1_usize, |size, &dim| {
        size.checked_mul(dim)
            .filter(|&n| n <= (isize::MAX as usize) / std::mem::size_of::<f64>())
            .ok_or_else(|| PyValueError::new_err("Native buffer dimensions are too large"))
    })
}

fn grouped_buffers(
    shape: (usize, usize), weights: usize, has_weights: bool,
    groups: usize, regions: usize, n_groups: usize, n_regions: usize,
) -> PyResult<usize> {
    let (outer, core) = shape;
    let samples = checked_elements(&[outer, core])?;
    require(!has_weights || weights == core || weights == samples, "Invalid weight buffer length")?;
    require([1, core, samples].contains(&groups), "Invalid group buffer length")?;
    require([1, core, samples].contains(&regions), "Invalid region buffer length")?;
    require((1..=64).contains(&n_regions), "Expected between 1 and 64 regions")?;
    checked_elements(&[n_groups, n_regions])
}

#[allow(clippy::too_many_arguments)]
fn run_grouped<'py, T: SampleFloat + Element>(
    py: Python<'py>,
    obs: PyReadonlyArray2<'py, T>,
    mod_arr: PyReadonlyArray2<'py, T>,
    weights: PyReadonlyArray1<'py, T>,
    has_weights: bool,
    group_ids: PyReadonlyArray1<'py, i32>,
    region_bits: PyReadonlyArray1<'py, u64>,
    thresholds: PyReadonlyArray1<'py, f64>,
    maxvals: PyReadonlyArray1<'py, f64>,
    flags_bits: u32,
    n_groups: usize,
    n_regions: usize,
    parallel: bool,
    minval: Option<f64>,
    maxval: Option<f64>,
    pc_tol: f64,
    idx_offset: usize,
    weight_contingency: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (n_outer, n_core) = obs.as_array().dim();
    let (o_s, m_s, w_s, g_s, r_s, t_s, mx_s) = (
        obs.as_slice()?, mod_arr.as_slice()?, weights.as_slice()?,
        group_ids.as_slice()?, region_bits.as_slice()?,
        thresholds.as_slice()?, maxvals.as_slice()?,
    );
    require(mod_arr.shape() == obs.shape(), "Observation and model shapes must match")?;
    let buckets = grouped_buffers((n_outer, n_core), w_s.len(), has_weights, g_s.len(), r_s.len(), n_groups, n_regions)?;
    let flags = PlanFlags::from_bits(flags_bits).ok_or_else(|| PyValueError::new_err("Invalid reduction flags"))?;
    require(mx_s.is_empty() || mx_s.len() == t_s.len(), "Threshold ranges must have matching lengths")?;
    require(!mx_s.is_empty() || t_s.windows(2).all(|pair| pair[0] <= pair[1]), "Thresholds must be sorted")?;
    checked_elements(&[3, buckets, t_s.len().saturating_add(1)])?;
    let layout = Layout::new(flags, t_s.len());
    checked_elements(&[n_outer, buckets, layout.total_slots])?;
    require(idx_offset.checked_add(n_core).is_some(), "Invalid index offset")?;
    let vec = py
        .detach(|| {
            accumulate_grouped_batch(
                o_s, m_s, w_s, has_weights, g_s, r_s, t_s, mx_s, minval, maxval,
                pc_tol, idx_offset, weight_contingency, n_outer, n_core, n_groups, n_regions, layout, parallel,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(Array3::from_shape_vec((n_outer, buckets, layout.total_slots), vec)
        .map_err(shape_err)?
        .into_pyarray(py))
}

#[allow(clippy::too_many_arguments)]
fn run_grouped_p2<'py, T: SampleFloat + Element>(
    py: Python<'py>,
    obs: PyReadonlyArray2<'py, T>,
    mod_arr: PyReadonlyArray2<'py, T>,
    weights: PyReadonlyArray1<'py, T>,
    has_weights: bool,
    weight_ioa: bool,
    group_ids: PyReadonlyArray1<'py, i32>,
    region_bits: PyReadonlyArray1<'py, u64>,
    means: PyReadonlyArray3<'py, f64>,
    p2_flags_bits: u32,
    n_groups: usize,
    n_regions: usize,
    parallel: bool,
    minval: Option<f64>,
    maxval: Option<f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (n_outer, n_core) = obs.as_array().dim();
    let (o_s, m_s, w_s, g_s, r_s, mn_s) = (
        obs.as_slice()?, mod_arr.as_slice()?, weights.as_slice()?,
        group_ids.as_slice()?, region_bits.as_slice()?, means.as_slice()?,
    );
    require(mod_arr.shape() == obs.shape(), "Observation and model shapes must match")?;
    let buckets = grouped_buffers((n_outer, n_core), w_s.len(), has_weights, g_s.len(), r_s.len(), n_groups, n_regions)?;
    let flags = Pass2Flags::from_bits(p2_flags_bits).ok_or_else(|| PyValueError::new_err("Invalid pass 2 flags"))?;
    let p2 = Pass2Layout::new(flags);
    require(means.as_array().dim() == (n_outer, buckets, 4), "Invalid pass 2 means shape")?;
    checked_elements(&[n_outer, buckets, p2.total_slots])?;
    let vec = py.detach(|| {
        accumulate_grouped_pass2(
            o_s, m_s, w_s, has_weights, weight_ioa, g_s, r_s, mn_s,
            minval, maxval, n_outer, n_core, n_groups, n_regions, p2, parallel,
        )
    });
    Ok(Array3::from_shape_vec((n_outer, buckets, p2.total_slots), vec)
        .map_err(shape_err)?
        .into_pyarray(py))
}

#[pyo3::pymodule]
mod _core {
    use super::*;

    #[pyfunction]
    pub fn binding_version() -> u32 { 4 }

    #[pyfunction]
    pub fn rayon_threads() -> usize { num_rayon_threads() }

    #[pyfunction]
    pub fn ddsketch_num_slots() -> usize { DDSKETCH_SLOTS }

    #[pyfunction]
    pub fn get_bootstrap_metric_code(name: &str) -> Option<u8> { bootstrap_metric_code(name) }

    #[pyfunction]
    #[pyo3(signature = (obs, mod_arr, weights, has_weights, group_ids, region_bits, thresholds, maxvals, flags_bits, n_groups, n_regions, parallel, minval=None, maxval=None, pc_tol=0.1, idx_offset=0, weight_contingency=false))]
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_grouped_f32<'py>(
        py: Python<'py>, obs: PyReadonlyArray2<'py, f32>, mod_arr: PyReadonlyArray2<'py, f32>,
        weights: PyReadonlyArray1<'py, f32>, has_weights: bool, group_ids: PyReadonlyArray1<'py, i32>,
        region_bits: PyReadonlyArray1<'py, u64>, thresholds: PyReadonlyArray1<'py, f64>,
        maxvals: PyReadonlyArray1<'py, f64>, flags_bits: u32, n_groups: usize, n_regions: usize,
        parallel: bool, minval: Option<f64>, maxval: Option<f64>, pc_tol: f64, idx_offset: usize,
        weight_contingency: bool,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        run_grouped(py, obs, mod_arr, weights, has_weights, group_ids, region_bits, thresholds, maxvals, flags_bits, n_groups, n_regions, parallel, minval, maxval, pc_tol, idx_offset, weight_contingency)
    }

    #[pyfunction]
    #[pyo3(signature = (obs, mod_arr, weights, has_weights, group_ids, region_bits, thresholds, maxvals, flags_bits, n_groups, n_regions, parallel, minval=None, maxval=None, pc_tol=0.1, idx_offset=0, weight_contingency=false))]
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_grouped_f64<'py>(
        py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>,
        weights: PyReadonlyArray1<'py, f64>, has_weights: bool, group_ids: PyReadonlyArray1<'py, i32>,
        region_bits: PyReadonlyArray1<'py, u64>, thresholds: PyReadonlyArray1<'py, f64>,
        maxvals: PyReadonlyArray1<'py, f64>, flags_bits: u32, n_groups: usize, n_regions: usize,
        parallel: bool, minval: Option<f64>, maxval: Option<f64>, pc_tol: f64, idx_offset: usize,
        weight_contingency: bool,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        run_grouped(py, obs, mod_arr, weights, has_weights, group_ids, region_bits, thresholds, maxvals, flags_bits, n_groups, n_regions, parallel, minval, maxval, pc_tol, idx_offset, weight_contingency)
    }

    #[pyfunction]
    #[pyo3(signature = (obs, mod_arr, weights, has_weights, weight_ioa, group_ids, region_bits, means, p2_flags_bits, n_groups, n_regions, parallel, minval=None, maxval=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_pass2_f32<'py>(
        py: Python<'py>, obs: PyReadonlyArray2<'py, f32>, mod_arr: PyReadonlyArray2<'py, f32>,
        weights: PyReadonlyArray1<'py, f32>, has_weights: bool, weight_ioa: bool,
        group_ids: PyReadonlyArray1<'py, i32>, region_bits: PyReadonlyArray1<'py, u64>,
        means: PyReadonlyArray3<'py, f64>, p2_flags_bits: u32, n_groups: usize, n_regions: usize,
        parallel: bool, minval: Option<f64>, maxval: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        run_grouped_p2(py, obs, mod_arr, weights, has_weights, weight_ioa, group_ids, region_bits, means, p2_flags_bits, n_groups, n_regions, parallel, minval, maxval)
    }

    #[pyfunction]
    #[pyo3(signature = (obs, mod_arr, weights, has_weights, weight_ioa, group_ids, region_bits, means, p2_flags_bits, n_groups, n_regions, parallel, minval=None, maxval=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_pass2_f64<'py>(
        py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>,
        weights: PyReadonlyArray1<'py, f64>, has_weights: bool, weight_ioa: bool,
        group_ids: PyReadonlyArray1<'py, i32>, region_bits: PyReadonlyArray1<'py, u64>,
        means: PyReadonlyArray3<'py, f64>, p2_flags_bits: u32, n_groups: usize, n_regions: usize,
        parallel: bool, minval: Option<f64>, maxval: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        run_grouped_p2(py, obs, mod_arr, weights, has_weights, weight_ioa, group_ids, region_bits, means, p2_flags_bits, n_groups, n_regions, parallel, minval, maxval)
    }

    #[pyfunction]
    pub fn merge_states<'py>(
        py: Python<'py>, states: PyReadonlyArray4<'py, f64>, flags_bits: u32, n_thresholds: usize,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let (n_outer, n_k, n_buckets, n_slots) = states.as_array().dim();
        let raw = states.as_slice()?;
        let flags = PlanFlags::from_bits(flags_bits).ok_or_else(|| PyValueError::new_err("Invalid reduction flags"))?;
        checked_elements(&[3, n_thresholds])?;
        let layout = Layout::new(flags, n_thresholds);
        require(n_slots == layout.total_slots, "Invalid state slot count")?;
        checked_elements(&[n_outer, n_buckets, n_slots])?;
        let merged = py.detach(|| {
            let mut out = vec![0.0_f64; n_outer * n_buckets * n_slots];
            layout.init_buffer(&mut out);
            for i in 0..n_outer {
                for k in 0..n_k {
                    for b in 0..n_buckets {
                        let dst_off = (i * n_buckets + b) * n_slots;
                        let src_off = ((i * n_k + k) * n_buckets + b) * n_slots;
                        merge_state_slice(&mut out[dst_off..dst_off + n_slots], &raw[src_off..src_off + n_slots], &layout);
                    }
                }
            }
            out
        });
        Ok(Array4::from_shape_vec((n_outer, 1, n_buckets, n_slots), merged).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    pub fn fss_multiscale_f32<'py>(
        py: Python<'py>, obs: PyReadonlyArray3<'py, f32>, mod_arr: PyReadonlyArray3<'py, f32>,
        y_in_domain: PyReadonlyArray1<'py, bool>, x_in_domain: PyReadonlyArray1<'py, bool>,
        windows: PyReadonlyArray1<'py, usize>, thresholds: PyReadonlyArray1<'py, f64>,
        min_coverage: f64, require_full_window: bool, pad_y: usize, pad_x: usize, parallel: bool,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let (n_outer, ny_p, nx_p) = obs.as_array().dim();
        let (o_s, m_s, yd, xd, ws, ts) = (obs.as_slice()?, mod_arr.as_slice()?, y_in_domain.as_slice()?, x_in_domain.as_slice()?, windows.as_slice()?, thresholds.as_slice()?);
        require(obs.shape() == mod_arr.shape() && yd.len() == ny_p && xd.len() == nx_p, "Invalid FSS grid shape")?;
        require(pad_y <= ny_p / 2 && pad_x <= nx_p / 2, "Invalid FSS padding")?;
        require(ws.iter().all(|&w| w > 0 && w.checked_mul(w).is_some()), "Invalid FSS window size")?;
        require(checked_elements(&[ny_p, nx_p])? <= u32::MAX as usize, "FSS tile exceeds counter capacity")?;
        checked_elements(&[n_outer, ws.len(), ts.len(), 7])?;
        let (nw, nt) = (ws.len(), ts.len());
        let vec = py.detach(|| fss_multiscale_2d(o_s, m_s, yd, xd, ws, ts, min_coverage, require_full_window, n_outer, ny_p, nx_p, pad_y, pad_x, parallel));
        Ok(Array4::from_shape_vec((n_outer, nw, nt, 7), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    pub fn fss_multiscale_f64<'py>(
        py: Python<'py>, obs: PyReadonlyArray3<'py, f64>, mod_arr: PyReadonlyArray3<'py, f64>,
        y_in_domain: PyReadonlyArray1<'py, bool>, x_in_domain: PyReadonlyArray1<'py, bool>,
        windows: PyReadonlyArray1<'py, usize>, thresholds: PyReadonlyArray1<'py, f64>,
        min_coverage: f64, require_full_window: bool, pad_y: usize, pad_x: usize, parallel: bool,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let (n_outer, ny_p, nx_p) = obs.as_array().dim();
        let (o_s, m_s, yd, xd, ws, ts) = (obs.as_slice()?, mod_arr.as_slice()?, y_in_domain.as_slice()?, x_in_domain.as_slice()?, windows.as_slice()?, thresholds.as_slice()?);
        require(obs.shape() == mod_arr.shape() && yd.len() == ny_p && xd.len() == nx_p, "Invalid FSS grid shape")?;
        require(pad_y <= ny_p / 2 && pad_x <= nx_p / 2, "Invalid FSS padding")?;
        require(ws.iter().all(|&w| w > 0 && w.checked_mul(w).is_some()), "Invalid FSS window size")?;
        require(checked_elements(&[ny_p, nx_p])? <= u32::MAX as usize, "FSS tile exceeds counter capacity")?;
        checked_elements(&[n_outer, ws.len(), ts.len(), 7])?;
        let (nw, nt) = (ws.len(), ts.len());
        let vec = py.detach(|| fss_multiscale_2d(o_s, m_s, yd, xd, ws, ts, min_coverage, require_full_window, n_outer, ny_p, nx_p, pad_y, pad_x, parallel));
        Ok(Array4::from_shape_vec((n_outer, nw, nt, 7), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    #[pyo3(signature = (data, window_size, is_min, pad_y, pad_x, parallel, threshold=None))]
    pub fn storm_centers_f64<'py>(
        py: Python<'py>, data: PyReadonlyArray3<'py, f64>, window_size: usize, is_min: bool,
        pad_y: usize, pad_x: usize, parallel: bool, threshold: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<bool>>> {
        let (n_outer, ny_p, nx_p) = data.as_array().dim();
        let ds = data.as_slice()?;
        require(window_size > 0 && pad_y <= ny_p / 2 && pad_x <= nx_p / 2, "Invalid storm center window or padding")?;
        let vec = py.detach(|| find_storm_centers_2d(ds, window_size, is_min, threshold, n_outer, ny_p, nx_p, pad_y, pad_x, parallel));
        Ok(Array3::from_shape_vec((n_outer, ny_p - 2 * pad_y, nx_p - 2 * pad_x), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    #[pyo3(signature = (obs, mod_arr, parallel, threshold=None))]
    pub fn sal_2d_f64<'py>(
        py: Python<'py>, obs: PyReadonlyArray3<'py, f64>, mod_arr: PyReadonlyArray3<'py, f64>,
        parallel: bool, threshold: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, ny, nx) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        let vec = py.detach(|| sal_2d_batch(os, ms, threshold, n_outer, ny, nx, parallel));
        Ok(Array2::from_shape_vec((n_outer, 3), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn range_partials_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, paired_range: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        let vec = py.detach(|| range_partials_batch(os, ms, paired_range, n_outer, n_core));
        Ok(Array2::from_shape_vec((n_outer, 4), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn hist1d_f64<'py>(py: Python<'py>, data: PyReadonlyArray2<'py, f64>, lo: PyReadonlyArray1<'py, f64>, hi: PyReadonlyArray1<'py, f64>, bins: usize, parallel: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_core) = data.as_array().dim();
        let (ds, ls, hs) = (data.as_slice()?, lo.as_slice()?, hi.as_slice()?);
        require(bins > 0 && ls.len() == n_outer && hs.len() == n_outer, "Invalid histogram bins or bounds")?;
        checked_elements(&[n_outer, bins])?;
        let vec = py.detach(|| hist1d_batch(ds, ls, hs, bins, n_outer, n_core, parallel));
        Ok(Array2::from_shape_vec((n_outer, bins), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    pub fn hist2d_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, lo_o: PyReadonlyArray1<'py, f64>, hi_o: PyReadonlyArray1<'py, f64>, lo_m: PyReadonlyArray1<'py, f64>, hi_m: PyReadonlyArray1<'py, f64>, bins: usize, parallel: bool) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        let (os, ms, l1, h1, l2, h2) = (obs.as_slice()?, mod_arr.as_slice()?, lo_o.as_slice()?, hi_o.as_slice()?, lo_m.as_slice()?, hi_m.as_slice()?);
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        require(bins > 0 && [l1.len(), h1.len(), l2.len(), h2.len()].iter().all(|&len| len == n_outer), "Invalid histogram bins or bounds")?;
        checked_elements(&[bins, bins])?;
        checked_elements(&[n_outer, bins, bins])?;
        let vec = py.detach(|| hist2d_batch(os, ms, l1, h1, l2, h2, bins, n_outer, n_core, parallel));
        Ok(Array3::from_shape_vec((n_outer, bins, bins), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn reliability_bins_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, prob: PyReadonlyArray2<'py, f64>, thr: f64, n_bins: usize, parallel: bool) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        let (os, ps) = (obs.as_slice()?, prob.as_slice()?);
        require(obs.shape() == prob.shape() && n_bins > 0, "Invalid reliability shape or bin count")?;
        checked_elements(&[n_outer, 3, n_bins])?;
        let vec = py.detach(|| reliability_bins_batch(os, ps, thr, n_bins, n_outer, n_core, parallel));
        Ok(Array3::from_shape_vec((n_outer, 3, n_bins), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn cdf_distance_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, energy: bool, parallel: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        Ok(py.detach(|| cdf_distance_1d_batch(os, ms, energy, n_outer, n_core, parallel)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn sinkhorn_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, epsilon: f64, max_iter: usize, parallel: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        Ok(py.detach(|| sinkhorn_1d_batch(os, ms, epsilon, max_iter, n_outer, n_core, parallel)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn ddsketch_map_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, mode: u8, parallel: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        require(mode <= 4, "Invalid quantile mode")?;
        checked_elements(&[n_outer, DDSKETCH_SLOTS])?;
        let vec = py.detach(|| ddsketch_accumulate_batch(os, ms, mode, n_outer, n_core, parallel))
            .map_err(PyValueError::new_err)?;
        Ok(Array2::from_shape_vec((n_outer, DDSKETCH_SLOTS), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn ddsketch_quantiles<'py>(py: Python<'py>, sketches: PyReadonlyArray2<'py, f64>, qs: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, _) = sketches.as_array().dim();
        let (sk, q_s) = (sketches.as_slice()?, qs.as_slice()?);
        require(sketches.shape()[1] == DDSKETCH_SLOTS, "Invalid quantile sketch shape")?;
        require(q_s.iter().all(|q| (0.0..=1.0).contains(q)), "Quantiles must be in [0, 1]")?;
        checked_elements(&[n_outer, q_s.len()])?;
        let nq = q_s.len();
        let vec = py.detach(|| ddsketch_quantiles_from_bins(sk, q_s, n_outer));
        Ok(Array2::from_shape_vec((n_outer, nq), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn spearman_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, parallel: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        Ok(py.detach(|| spearman_batch(os, ms, n_outer, n_core, parallel)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn kendall_tau_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, parallel: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_outer, n_core) = obs.as_array().dim();
        require(obs.shape() == mod_arr.shape(), "Observation and model shapes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        Ok(py.detach(|| kendall_tau_batch(os, ms, n_outer, n_core, parallel)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn crps_f64<'py>(py: Python<'py>, ens: PyReadonlyArray2<'py, f64>, obs: PyReadonlyArray1<'py, f64>, fair: bool, parallel: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_outer, n_mem) = ens.as_array().dim();
        require(obs.shape()[0] == ens.shape()[0], "Observation and ensemble batch sizes must match")?;
        let (es, os) = (ens.as_slice()?, obs.as_slice()?);
        Ok(py.detach(|| crps_batch(es, os, fair, n_outer, n_mem, parallel)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn ensemble_moments_f64<'py>(py: Python<'py>, ens: PyReadonlyArray2<'py, f64>, require_all_finite: bool, parallel: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_mem) = ens.as_array().dim();
        let es = ens.as_slice()?;
        let vec = py.detach(|| ensemble_moments_batch(es, require_all_finite, n_outer, n_mem, parallel));
        Ok(Array2::from_shape_vec((n_outer, 3), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn rank_histogram_f64<'py>(py: Python<'py>, ens: PyReadonlyArray2<'py, f64>, obs: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_cases, n_mem) = ens.as_array().dim();
        require(obs.shape()[0] == ens.shape()[0], "Observation and ensemble batch sizes must match")?;
        let (es, os) = (ens.as_slice()?, obs.as_slice()?);
        Ok(py.detach(|| rank_histogram_chunk(es, os, n_cases, n_mem)).into_pyarray(py))
    }

    #[pyfunction]
    #[pyo3(signature = (obs, fcst, ctrl, metric_code, n_boot, block_size, confidence_level, starts, min_pairs, parallel, target=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn paired_block_bootstrap_f64<'py>(
        py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, fcst: PyReadonlyArray2<'py, f64>,
        ctrl: PyReadonlyArray2<'py, f64>, metric_code: u8, n_boot: usize, block_size: usize,
        confidence_level: f64, starts: PyReadonlyArray2<'py, i64>, min_pairs: usize, parallel: bool, target: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_time) = obs.as_array().dim();
        let (os, fs, cs) = (obs.as_slice()?, fcst.as_slice()?, ctrl.as_slice()?);
        require(obs.shape() == fcst.shape() && obs.shape() == ctrl.shape(), "Bootstrap input shapes must match")?;
        require(block_size > 0 && block_size <= n_time && n_boot > 0, "Invalid bootstrap size")?;
        require(starts.as_array().dim() == (n_boot, n_time / block_size), "Invalid bootstrap draw shape")?;
        let starts = starts.as_slice()?;
        require(starts.iter().all(|&start| start >= 0 && start as usize <= n_time - block_size), "Bootstrap draw exceeds sample bounds")?;
        checked_elements(&[n_outer, 9])?;
        let vec = py.detach(|| paired_block_bootstrap_batch(os, fs, cs, metric_code, n_boot, block_size, confidence_level, starts, target, min_pairs, n_outer, n_time, parallel));
        Ok(Array2::from_shape_vec((n_outer, 9), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn dtw_f64<'py>(py: Python<'py>, obs: PyReadonlyArray2<'py, f64>, mod_arr: PyReadonlyArray2<'py, f64>, parallel: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_outer, n_obs) = obs.as_array().dim();
        let (_, n_mod) = mod_arr.as_array().dim();
        require(mod_arr.shape()[0] == n_outer, "DTW batch sizes must match")?;
        let (os, ms) = (obs.as_slice()?, mod_arr.as_slice()?);
        Ok(py.detach(|| dtw_batch(os, ms, n_outer, n_obs, n_mod, parallel)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn haversine_f64<'py>(py: Python<'py>, lat1: PyReadonlyArray1<'py, f64>, lon1: PyReadonlyArray1<'py, f64>, lat2: PyReadonlyArray1<'py, f64>, lon2: PyReadonlyArray1<'py, f64>, radius: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (a1, b1, a2, b2) = (lat1.as_slice()?, lon1.as_slice()?, lat2.as_slice()?, lon2.as_slice()?);
        require([b1.len(), a2.len(), b2.len()].iter().all(|&len| len == a1.len()), "Track coordinate lengths must match")?;
        Ok(py.detach(|| haversine_batch(a1, b1, a2, b2, radius)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn bearing_f64<'py>(py: Python<'py>, lat1: PyReadonlyArray1<'py, f64>, lon1: PyReadonlyArray1<'py, f64>, lat2: PyReadonlyArray1<'py, f64>, lon2: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (a1, b1, a2, b2) = (lat1.as_slice()?, lon1.as_slice()?, lat2.as_slice()?, lon2.as_slice()?);
        require([b1.len(), a2.len(), b2.len()].iter().all(|&len| len == a1.len()), "Track coordinate lengths must match")?;
        Ok(py.detach(|| bearing_deg_batch(a1, b1, a2, b2)).into_pyarray(py))
    }

    #[pyfunction]
    pub fn convolve1d_nan_f64<'py>(py: Python<'py>, data: PyReadonlyArray2<'py, f64>, kernel: PyReadonlyArray1<'py, f64>, parallel: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_len) = data.as_array().dim();
        let (ds, ks) = (data.as_slice()?, kernel.as_slice()?);
        let vec = py.detach(|| convolve1d_nan_batch(ds, ks, n_outer, n_len, parallel));
        Ok(Array2::from_shape_vec((n_outer, n_len), vec).map_err(shape_err)?.into_pyarray(py))
    }

    #[pyfunction]
    pub fn detrend_linear_f64<'py>(py: Python<'py>, data: PyReadonlyArray2<'py, f64>, parallel: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_outer, n_len) = data.as_array().dim();
        if n_len == 0 {
            return Ok(Array2::<f64>::zeros((n_outer, 0)).into_pyarray(py));
        }
        if n_len == 0 {
            return Ok(Array2::<f64>::zeros((n_outer, 0)).into_pyarray(py));
        }
        let ds = data.as_slice()?;
        let vec = py.detach(|| detrend_linear_batch(ds, n_outer, n_len, parallel));
        Ok(Array2::from_shape_vec((n_outer, n_len), vec).map_err(shape_err)?.into_pyarray(py))
    }
}
