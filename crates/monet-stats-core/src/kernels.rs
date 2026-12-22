use crate::slots::{merge_state_slice, pebay_step, Layout, PlanFlags};
use crate::SampleFloat;
use rayon::prelude::*;

#[inline(always)]
fn rect_sum(sat: &[u32], stride: usize, y0: usize, x0: usize, y2: usize, x2: usize) -> u32 {
    (sat[y2 * stride + x2].wrapping_add(sat[y0 * stride + x0]))
        .wrapping_sub(sat[y0 * stride + x2].wrapping_add(sat[y2 * stride + x0]))
}

#[allow(clippy::too_many_arguments)]
pub fn fss_multiscale_2d<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], y_in_domain: &[bool], x_in_domain: &[bool],
    windows: &[usize], thresholds: &[f64], min_coverage: f64, require_full_window: bool,
    n_outer: usize, ny_pad: usize, nx_pad: usize, pad_y: usize, pad_x: usize, parallel: bool,
) -> Vec<f64> {
    let (n_win, n_thr) = (windows.len(), thresholds.len());
    let out_stride = n_win * n_thr * 7;
    let mut out = vec![0.0_f64; n_outer * out_stride];
    if ny_pad <= 2 * pad_y || nx_pad <= 2 * pad_x || n_win == 0 || n_thr == 0 {
        return out;
    }

    let (y_start, y_end, x_start, x_end) = (pad_y, ny_pad - pad_y, pad_x, nx_pad - pad_x);
    let (sat_stride, sat_len, plane_len) = (nx_pad + 1, (ny_pad + 1) * (nx_pad + 1), ny_pad * nx_pad);

    let run_plane = |(outer_idx, plane_out): (usize, &mut [f64])| {
        let base = outer_idx * plane_len;
        let (o_p, m_p) = (&obs[base..base + plane_len], &mod_arr[base..base + plane_len]);
        let mut sat_v = vec![0_u32; sat_len];
        for r in 0..ny_pad {
            let mut r_sum = 0_u32;
            for c in 0..nx_pad {
                if y_in_domain[r]
                    && x_in_domain[c]
                    && o_p[r * nx_pad + c].to_f64().is_finite()
                    && m_p[r * nx_pad + c].to_f64().is_finite()
                {
                    r_sum += 1;
                }
                sat_v[(r + 1) * sat_stride + c + 1] = sat_v[r * sat_stride + c + 1] + r_sum;
            }
        }
        let (mut sat_o, mut sat_m) = (vec![0_u32; sat_len], vec![0_u32; sat_len]);
        for (t_idx, &thr) in thresholds.iter().enumerate() {
            sat_o.fill(0);
            sat_m.fill(0);
            for r in 0..ny_pad {
                let (mut ro, mut rm) = (0_u32, 0_u32);
                for c in 0..nx_pad {
                    if y_in_domain[r] && x_in_domain[c] {
                        let (ov, mv) = (o_p[r * nx_pad + c].to_f64(), m_p[r * nx_pad + c].to_f64());
                        if ov.is_finite() && mv.is_finite() {
                            if ov >= thr { ro += 1; }
                            if mv >= thr { rm += 1; }
                        }
                    }
                    let (cur, prv) = ((r + 1) * sat_stride + c + 1, r * sat_stride + c + 1);
                    sat_o[cur] = sat_o[prv] + ro;
                    sat_m[cur] = sat_m[prv] + rm;
                }
            }
            for (w_idx, &size) in windows.iter().enumerate() {
                let (left, right) = (size / 2, size - 1 - size / 2);
                let min_req = min_coverage * ((size * size) as f64);
                let (mut nb, mut df2, mut of2, mut mf2, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for y in y_start..y_end {
                    if require_full_window
                        && !(y >= left && y + right < ny_pad && y_in_domain[y - left] && y_in_domain[y + right])
                    {
                        continue;
                    }
                    let (y0, y2) = (y.saturating_sub(left), (y + right + 1).min(ny_pad));
                    for x in x_start..x_end {
                        if require_full_window
                            && !(x >= left && x + right < nx_pad && x_in_domain[x - left] && x_in_domain[x + right])
                        {
                            continue;
                        }
                        let (x0, x2) = (x.saturating_sub(left), (x + right + 1).min(nx_pad));
                        let vc = rect_sum(&sat_v, sat_stride, y0, x0, y2, x2);
                        if vc > 0 && (vc as f64) + 1e-12 >= min_req {
                            let inv = 1.0 / (vc as f64);
                            let of = (rect_sum(&sat_o, sat_stride, y0, x0, y2, x2) as f64) * inv;
                            let mf = (rect_sum(&sat_m, sat_stride, y0, x0, y2, x2) as f64) * inv;
                            nb += 1.0;
                            df2 += (of - mf).powi(2);
                            of2 += of * of;
                            mf2 += mf * mf;
                            b2 += of * of + mf * mf;
                        }
                    }
                }
                let dst = &mut plane_out[(w_idx * n_thr + t_idx) * 7..(w_idx * n_thr + t_idx + 1) * 7];
                dst[0] = nb; dst[1] = df2; dst[2] = nb; dst[3] = of2; dst[4] = nb; dst[5] = mf2; dst[6] = b2;
            }
        }
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(out_stride).enumerate().for_each(run_plane);
    } else {
        out.chunks_mut(out_stride).enumerate().for_each(run_plane);
    }
    out
}

/// Compute clipped window extrema in a single sweep of a line.
fn sliding_extrema(
    len: usize,
    centers: std::ops::Range<usize>,
    left: usize,
    right: usize,
    is_min: bool,
    queue: &mut std::collections::VecDeque<(usize, f64)>,
    mut get: impl FnMut(usize) -> f64,
    mut put: impl FnMut(usize, f64),
) {
    if left + right < 5 {
        for center in centers {
            let mut extreme = if is_min { f64::INFINITY } else { f64::NEG_INFINITY };
            for index in center.saturating_sub(left)..=center.saturating_add(right).min(len - 1) {
                let value = get(index);
                if value.is_nan() {
                    extreme = f64::NAN;
                    break;
                }
                extreme = if is_min { extreme.min(value) } else { extreme.max(value) };
            }
            put(center, extreme);
        }
        return;
    }
    queue.clear();
    let mut next = centers.start.saturating_sub(left);
    let mut last_nan = None;
    for center in centers {
        let first = center.saturating_sub(left);
        let last = center.saturating_add(right).min(len - 1);
        while queue.front().is_some_and(|&(index, _)| index < first) {
            queue.pop_front();
        }
        while next <= last {
            let value = get(next);
            if value.is_nan() {
                last_nan = Some(next);
            } else {
                while queue.back().is_some_and(|&(_, trailing)| {
                    if is_min { trailing >= value } else { trailing <= value }
                }) {
                    queue.pop_back();
                }
                queue.push_back((next, value));
            }
            next += 1;
        }
        let extreme = if last_nan.is_some_and(|index| index >= first) {
            f64::NAN
        } else {
            queue.front().map_or(f64::NAN, |&(_, value)| value)
        };
        put(center, extreme);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn find_storm_centers_2d<T: SampleFloat>(
    data: &[T], window_size: usize, is_min: bool, threshold: Option<f64>,
    n_outer: usize, ny_pad: usize, nx_pad: usize, pad_y: usize, pad_x: usize, parallel: bool,
) -> Vec<bool> {
    if ny_pad <= 2 * pad_y || nx_pad <= 2 * pad_x {
        return Vec::new();
    }
    let (ny_own, nx_own) = (ny_pad - 2 * pad_y, nx_pad - 2 * pad_x);
    let (own_stride, pad_stride) = (ny_own * nx_own, ny_pad * nx_pad);
    let mut out = vec![false; n_outer * own_stride];
    let (left, right) = (window_size / 2, window_size.saturating_sub(1 + window_size / 2));

    let run_plane = |(outer_idx, plane_out): (usize, &mut [bool])| {
        let src = &data[outer_idx * pad_stride..(outer_idx + 1) * pad_stride];
        let mut h_ext = vec![0.0; ny_pad * nx_own];
        let mut queue = std::collections::VecDeque::with_capacity(window_size.min(ny_pad.max(nx_pad)));
        for (row, out_row) in src.chunks_exact(nx_pad).zip(h_ext.chunks_exact_mut(nx_own)) {
            sliding_extrema(
                nx_pad, pad_x..pad_x + nx_own, left, right, is_min, &mut queue,
                |x: usize| row[x].to_f64(), |x: usize, value| out_row[x - pad_x] = value,
            );
        }
        for col in 0..nx_own {
            sliding_extrema(
                ny_pad, pad_y..pad_y + ny_own, left, right, is_min, &mut queue,
                |y: usize| h_ext[y * nx_own + col],
                |y: usize, extreme| {
                    let value = src[y * nx_pad + pad_x + col].to_f64();
                    let allowed = !threshold.is_some_and(|t| {
                        if is_min { value > t } else { value < t }
                    });
                    plane_out[(y - pad_y) * nx_own + col] = allowed && extreme == value;
                },
            );
        }
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(own_stride).enumerate().for_each(run_plane);
    } else {
        out.chunks_mut(own_stride).enumerate().for_each(run_plane);
    }
    out
}

pub fn sal_2d_batch<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], threshold: Option<f64>, n_outer: usize, ny: usize, nx: usize, parallel: bool,
) -> Vec<f64> {
    let plane_len = ny * nx;
    let mut out = vec![0.0_f64; n_outer * 3];
    if plane_len == 0 {
        return out;
    }
    let max_dist = ((ny * ny + nx * nx) as f64).sqrt();

    fn obj_stats<T: SampleFloat>(f: &[T], ny: usize, nx: usize, thr: f64) -> (f64, f64, [f64; 2], f64) {
        let mut p = vec![usize::MAX; ny * nx];
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i { p[i] = p[p[i]]; i = p[i]; }
            i
        }
        let mut any = false;
        for r in 0..ny {
            for c in 0..nx {
                let idx = r * nx + c;
                if f[idx].to_f64() >= thr {
                    any = true;
                    p[idx] = idx;
                    if r > 0 && p[(r - 1) * nx + c] != usize::MAX {
                        let (a, b) = (find(&mut p, (r - 1) * nx + c), find(&mut p, idx));
                        if a != b { p[b] = a; }
                    }
                    if c > 0 && p[idx - 1] != usize::MAX {
                        let (a, b) = (find(&mut p, idx - 1), find(&mut p, idx));
                        if a != b { p[b] = a; }
                    }
                }
            }
        }
        if !any {
            return (0.0, 0.0, [0.0, 0.0], 0.0);
        }
        let mut r2id = vec![usize::MAX; ny * nx];
        let (mut mass, mut sy, mut sx) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..ny {
            for c in 0..nx {
                let idx = r * nx + c;
                if p[idx] != usize::MAX {
                    let rt = find(&mut p, idx);
                    let id = if r2id[rt] == usize::MAX {
                        r2id[rt] = mass.len();
                        mass.push(0.0); sy.push(0.0); sx.push(0.0);
                        mass.len() - 1
                    } else {
                        r2id[rt]
                    };
                    let v = f[idx].to_f64();
                    mass[id] += v; sy[id] += v * (r as f64); sx[id] += v * (c as f64);
                }
            }
        }
        let tot: f64 = mass.iter().sum();
        let mx = mass.iter().copied().fold(0.0_f64, f64::max);
        if tot == 0.0 {
            return (mx, 0.0, [0.0, 0.0], 0.0);
        }
        let ctr = [sy.iter().sum::<f64>() / tot, sx.iter().sum::<f64>() / tot];
        let spr: f64 = (0..mass.len())
            .filter(|&i| mass[i] != 0.0)
            .map(|i| mass[i] * ((sy[i] / mass[i] - ctr[0]).powi(2) + (sx[i] / mass[i] - ctr[1]).powi(2)).sqrt())
            .sum::<f64>()
            / tot;
        (mx, tot, ctr, spr)
    }

    let run_plane = |(idx, dst): (usize, &mut [f64])| {
        let (op, mp) = (&obs[idx * plane_len..(idx + 1) * plane_len], &mod_arr[idx * plane_len..(idx + 1) * plane_len]);
        let mean_fn = |s: &[T]| -> f64 {
            let (mut sm, mut n) = (0.0, 0_usize);
            for &x in s {
                let v = x.to_f64();
                if !v.is_nan() { sm += v; n += 1; }
            }
            if n == 0 { f64::NAN } else { sm / (n as f64) }
        };
        let (mo, mm) = (mean_fn(op), mean_fn(mp));
        let thr = threshold.unwrap_or(mo);
        dst[1] = if mm + mo != 0.0 { 2.0 * (mm - mo) / (mm + mo) } else { 0.0 };
        let (mx_m, sm_m, cm, rm) = obj_stats(mp, ny, nx, thr);
        let (mx_o, sm_o, co, ro) = obj_stats(op, ny, nx, thr);
        let ds = if sm_m > 0.0 && sm_o > 0.0 { mx_m / sm_m + mx_o / sm_o } else { 0.0 };
        dst[0] = if ds != 0.0 { 2.0 * (mx_m / sm_m - mx_o / sm_o) / ds } else { 0.0 };
        dst[2] = if max_dist > 0.0 {
            (((cm[0] - co[0]).powi(2) + (cm[1] - co[1]).powi(2)).sqrt() + (rm - ro).abs()) / max_dist
        } else {
            0.0
        };
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(3).enumerate().for_each(run_plane);
    } else {
        out.chunks_mut(3).enumerate().for_each(run_plane);
    }
    out
}

// --- Distributions, Histograms, DDSketch & Rank Correlations ---

#[inline(always)]
fn bin_idx(x: f64, lo_raw: f64, hi_raw: f64, bins: usize) -> Option<usize> {
    let (lo, hi) = if !(hi_raw > lo_raw) { (lo_raw - 0.5, hi_raw + 0.5) } else { (lo_raw, hi_raw) };
    if !x.is_finite() || x < lo || x > hi {
        return None;
    }
    let w = (hi - lo) / (bins as f64);
    let mut idx = (((x - lo) / w).floor() as isize).clamp(0, (bins - 1) as isize) as usize;
    for _ in 0..2 {
        if idx < bins - 1 && x >= if idx + 1 == bins { hi } else { lo + w * ((idx + 1) as f64) } {
            idx += 1;
        }
        if idx > 0 && x < lo + w * (idx as f64) {
            idx -= 1;
        }
    }
    Some(idx)
}

pub fn range_partials_batch<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], paired_range: bool, n_outer: usize, n_core: usize,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer * 4];
    for row in 0..n_outer {
        let base = row * n_core;
        let (o_s, m_s) = (&obs[base..base + n_core], &mod_arr[base..base + n_core]);
        let (mut omin, mut omax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut mmin, mut mmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ho, mut hm) = (false, false);
        for i in 0..n_core {
            let (o, m) = (o_s[i].to_f64(), m_s[i].to_f64());
            if paired_range {
                if !o.is_nan() && !m.is_nan() {
                    ho = true; hm = true;
                    omin = omin.min(o); omax = omax.max(o);
                    mmin = mmin.min(m); mmax = mmax.max(m);
                }
            } else {
                if !o.is_nan() { ho = true; omin = omin.min(o); omax = omax.max(o); }
                if !m.is_nan() { hm = true; mmin = mmin.min(m); mmax = mmax.max(m); }
            }
        }
        let dst = &mut out[row * 4..row * 4 + 4];
        if ho { dst[0] = omin; dst[1] = omax; }
        if hm { dst[2] = mmin; dst[3] = mmax; }
    }
    out
}

pub fn hist1d_batch<T: SampleFloat>(
    data: &[T], lo: &[f64], hi: &[f64], bins: usize, n_outer: usize, n_core: usize, parallel: bool,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_outer * bins];
    let uni = lo.len() == 1;
    let run = |(row, dst): (usize, &mut [f64])| {
        let (l, h) = if uni { (lo[0], hi[0]) } else { (lo[row], hi[row]) };
        if !(l.is_finite() && h.is_finite()) {
            return;
        }
        for &v in &data[row * n_core..(row + 1) * n_core] {
            if let Some(b) = bin_idx(v.to_f64(), l, h, bins) {
                dst[b] += 1.0;
            }
        }
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(bins).enumerate().for_each(run);
    } else {
        out.chunks_mut(bins).enumerate().for_each(run);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn hist2d_batch<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], lo_o: &[f64], hi_o: &[f64], lo_m: &[f64], hi_m: &[f64],
    bins: usize, n_outer: usize, n_core: usize, parallel: bool,
) -> Vec<f64> {
    let stride = bins * bins;
    let mut out = vec![0.0_f64; n_outer * stride];
    let uni = lo_o.len() == 1;
    let run = |(row, dst): (usize, &mut [f64])| {
        let (l1, h1, l2, h2) = if uni {
            (lo_o[0], hi_o[0], lo_m[0], hi_m[0])
        } else {
            (lo_o[row], hi_o[row], lo_m[row], hi_m[row])
        };
        if !(l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite()) {
            return;
        }
        let (os, ms) = (&obs[row * n_core..(row + 1) * n_core], &mod_arr[row * n_core..(row + 1) * n_core]);
        for i in 0..n_core {
            if let (Some(bo), Some(bm)) = (bin_idx(os[i].to_f64(), l1, h1, bins), bin_idx(ms[i].to_f64(), l2, h2, bins)) {
                dst[bo * bins + bm] += 1.0;
            }
        }
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(stride).enumerate().for_each(run);
    } else {
        out.chunks_mut(stride).enumerate().for_each(run);
    }
    out
}

pub fn reliability_bins_batch<T: SampleFloat>(
    obs: &[T], prob: &[T], thr: f64, n_bins: usize, n_outer: usize, n_core: usize, parallel: bool,
) -> Vec<f64> {
    let stride = 3 * n_bins;
    let mut out = vec![0.0_f64; n_outer * stride];
    let run = |(row, dst): (usize, &mut [f64])| {
        let (os, ps) = (&obs[row * n_core..(row + 1) * n_core], &prob[row * n_core..(row + 1) * n_core]);
        for i in 0..n_core {
            let (o, p) = (os[i].to_f64(), ps[i].to_f64());
            if o.is_finite() && p.is_finite() && (0.0..=1.0).contains(&p) {
                let b = ((p * (n_bins as f64)).floor() as usize).min(n_bins - 1);
                dst[b] += 1.0;
                dst[n_bins + b] += p;
                if o >= thr {
                    dst[2 * n_bins + b] += 1.0;
                }
            }
        }
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(stride).enumerate().for_each(run);
    } else {
        out.chunks_mut(stride).enumerate().for_each(run);
    }
    out
}

pub fn cdf_distance_1d_batch<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], energy: bool, n_outer: usize, n_core: usize, parallel: bool,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer];
    let run = |(row, res): (usize, &mut f64)| {
        let mut u: Vec<f64> = obs[row * n_core..(row + 1) * n_core].iter().map(|x| x.to_f64()).filter(|x| !x.is_nan()).collect();
        let mut v: Vec<f64> = mod_arr[row * n_core..(row + 1) * n_core].iter().map(|x| x.to_f64()).filter(|x| !x.is_nan()).collect();
        if u.is_empty() || v.is_empty() {
            return;
        }
        u.sort_unstable_by(|a, b| a.total_cmp(b));
        v.sort_unstable_by(|a, b| a.total_cmp(b));
        let (nu, nv) = (u.len() as f64, v.len() as f64);
        let (mut iu, mut iv, mut acc, mut cur) = (0, 0, 0.0_f64, u[0].min(v[0]));
        while iu < u.len() || iv < v.len() {
            let nxt = match (u.get(iu), v.get(iv)) {
                (Some(&a), Some(&b)) => a.min(b),
                (Some(&a), None) => a,
                (None, Some(&b)) => b,
                _ => break,
            };
            if nxt > cur {
                let d = (iu as f64) / nu - (iv as f64) / nv;
                acc += (if energy { d * d } else { d.abs() }) * (nxt - cur);
                cur = nxt;
            }
            while iu < u.len() && u[iu] <= cur { iu += 1; }
            while iv < v.len() && v[iv] <= cur { iv += 1; }
        }
        *res = if energy { (2.0 * acc).max(0.0).sqrt() } else { acc };
    };
    if parallel && n_outer > 1 {
        out.par_iter_mut().enumerate().for_each(run);
    } else {
        out.iter_mut().enumerate().for_each(run);
    }
    out
}

pub fn sinkhorn_1d_batch<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], epsilon: f64, max_iter: usize, n_outer: usize, n_core: usize, parallel: bool,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer];
    let run = |(row, res): (usize, &mut f64)| {
        let ov: Vec<f64> = obs[row * n_core..(row + 1) * n_core].iter().map(|x| x.to_f64()).filter(|x| !x.is_nan()).collect();
        let mv: Vec<f64> = mod_arr[row * n_core..(row + 1) * n_core].iter().map(|x| x.to_f64()).filter(|x| !x.is_nan()).collect();
        let (no, nm) = (ov.len(), mv.len());
        if no == 0 || nm == 0 { return; }
        let (p_val, q_val) = (1.0 / (no as f64), 1.0 / (nm as f64));
        let (mut cost, mut gibbs) = (vec![0.0; no * nm], vec![0.0; no * nm]);
        for i in 0..no {
            for j in 0..nm {
                let c = (ov[i] - mv[j]).powi(2);
                cost[i * nm + j] = c;
                gibbs[i * nm + j] = (-c / epsilon).exp();
            }
        }
        let (mut u, mut v) = (vec![p_val; no], vec![q_val; nm]);
        for _ in 0..max_iter {
            for j in 0..nm {
                let mut ktu = 0.0;
                for i in 0..no { ktu += gibbs[i * nm + j] * u[i]; }
                v[j] = q_val / (ktu + 1e-10);
            }
            for i in 0..no {
                let mut kv = 0.0;
                for j in 0..nm { kv += gibbs[i * nm + j] * v[j]; }
                u[i] = p_val / (kv + 1e-10);
            }
        }
        let mut tot = 0.0;
        for i in 0..no {
            for j in 0..nm {
                tot += u[i] * gibbs[i * nm + j] * v[j] * cost[i * nm + j];
            }
        }
        *res = tot;
    };
    if parallel && n_outer > 1 { out.par_iter_mut().enumerate().for_each(run); }
    else { out.iter_mut().enumerate().for_each(run); }
    out
}

pub const DDSKETCH_HALF_BINS: usize = 4146;
pub const DDSKETCH_SLOTS: usize = 2 * DDSKETCH_HALF_BINS + 1;

pub fn ddsketch_accumulate_batch<T: SampleFloat>(
    obs: &[T], mod_arr: &[T], mode: u8, n_outer: usize, n_core: usize, parallel: bool,
) -> Result<Vec<f64>, &'static str> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let overflow = AtomicBool::new(false);
    let mut out = vec![0.0_f64; n_outer * DDSKETCH_SLOTS];
    let gamma_ln = ((1.0 + 0.005_f64) / (1.0 - 0.005_f64)).ln();
    let run = |(row, sk): (usize, &mut [f64])| {
        let (os, ms) = (&obs[row * n_core..(row + 1) * n_core], &mod_arr[row * n_core..(row + 1) * n_core]);
        for i in 0..n_core {
            let (o, m) = (os[i].to_f64(), ms[i].to_f64());
            let x = match mode {
                0 if o.is_finite() && m.is_finite() => m - o,
                1 if o.is_finite() && m.is_finite() => (m - o).abs(),
                2 if o.is_finite() && m.is_finite() && o != 0.0 => (m - o) / o,
                3 if o.is_finite() && m.is_finite() && o != 0.0 => (m - o).abs() / o,
                4 if o.is_finite() => o,
                _ => continue,
            };
            let ax = x.abs();
            if ax > 1e9 {
                overflow.store(true, Ordering::Relaxed);
                continue;
            }
            let b = if ax < 1e-9 {
                DDSKETCH_HALF_BINS
            } else {
                let k = (((ax / 1e-9).ln() / gamma_ln).ceil() as isize).clamp(0, (DDSKETCH_HALF_BINS - 1) as isize) as usize;
                if x > 0.0 { DDSKETCH_HALF_BINS + 1 + k } else { DDSKETCH_HALF_BINS - 1 - k }
            };
            sk[b] += 1.0;
        }
    };
    if parallel && n_outer > 1 { out.par_chunks_mut(DDSKETCH_SLOTS).enumerate().for_each(run); }
    else { out.chunks_mut(DDSKETCH_SLOTS).enumerate().for_each(run); }
    if overflow.load(Ordering::Relaxed) {
        Err("Streaming quantile magnitude exceeds 1e9.")
    } else {
        Ok(out)
    }
}

pub fn ddsketch_quantiles_from_bins(sketches: &[f64], qs: &[f64], n_outer: usize) -> Vec<f64> {
    let (nq, gamma) = (qs.len(), (1.0 + 0.005_f64) / (1.0 - 0.005_f64));
    let mid = 2.0 / (1.0 + gamma);
    let mut out = vec![f64::NAN; n_outer * nq];
    for row in 0..n_outer {
        let sk = &sketches[row * DDSKETCH_SLOTS..(row + 1) * DDSKETCH_SLOTS];
        let tot: f64 = sk.iter().sum();
        if tot <= 0.0 { continue; }
        for (qi, &q) in qs.iter().enumerate() {
            let tgt = (q.clamp(0.0, 1.0) * tot).max(1.0);
            let (mut cum, mut b_sel) = (0.0, DDSKETCH_HALF_BINS);
            for (b, &c) in sk.iter().enumerate() {
                cum += c;
                if cum >= tgt && c > 0.0 { b_sel = b; break; }
            }
            out[row * nq + qi] = if b_sel == DDSKETCH_HALF_BINS {
                0.0
            } else if b_sel > DDSKETCH_HALF_BINS {
                1e-9 * gamma.powi((b_sel - DDSKETCH_HALF_BINS - 1) as i32) * mid
            } else {
                -1e-9 * gamma.powi((DDSKETCH_HALF_BINS - 1 - b_sel) as i32) * mid
            };
        }
    }
    out
}

pub fn spearman_batch<T: SampleFloat>(obs: &[T], mod_arr: &[T], n_outer: usize, n_core: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer];
    fn ranks(v: &[f64]) -> Vec<f64> {
        let mut ord: Vec<usize> = (0..v.len()).collect();
        ord.sort_unstable_by(|&a, &b| v[a].total_cmp(&v[b]));
        let (mut r, mut i) = (vec![0.0; v.len()], 0);
        while i < v.len() {
            let mut j = i + 1;
            while j < v.len() && v[ord[j]] == v[ord[i]] { j += 1; }
            let avg = 0.5 * ((i + 1 + j) as f64);
            for k in i..j { r[ord[k]] = avg; }
            i = j;
        }
        r
    }
    let run = |(row, res): (usize, &mut f64)| {
        let (os, ms) = (&obs[row * n_core..(row + 1) * n_core], &mod_arr[row * n_core..(row + 1) * n_core]);
        let (mut ov, mut mv) = (Vec::new(), Vec::new());
        for i in 0..n_core {
            let (o, m) = (os[i].to_f64(), ms[i].to_f64());
            if !o.is_nan() && !m.is_nan() { ov.push(o); mv.push(m); }
        }
        if ov.len() < 2 { return; }
        let (ro, rm, mr) = (ranks(&ov), ranks(&mv), 0.5 * ((ov.len() + 1) as f64));
        let (mut cv, mut vo, mut vm) = (0.0, 0.0, 0.0);
        for i in 0..ro.len() {
            let (a, b) = (ro[i] - mr, rm[i] - mr);
            cv += a * b; vo += a * a; vm += b * b;
        }
        if vo * vm > 0.0 { *res = (cv / (vo * vm).sqrt()).clamp(-1.0, 1.0); }
    };
    if parallel && n_outer > 1 { out.par_iter_mut().enumerate().for_each(run); }
    else { out.iter_mut().enumerate().for_each(run); }
    out
}

pub fn kendall_tau_batch<T: SampleFloat>(obs: &[T], mod_arr: &[T], n_outer: usize, n_core: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer];
    fn inv_count(a: &mut [f64], b: &mut [f64]) -> u64 {
        if a.len() <= 1 { return 0; }
        let mid = a.len() / 2;
        let mut inv = inv_count(&mut a[..mid], &mut b[..mid]) + inv_count(&mut a[mid..], &mut b[mid..]);
        let (mut i, mut j, mut k) = (0, mid, 0);
        while i < mid && j < a.len() {
            if a[i] <= a[j] { b[k] = a[i]; i += 1; } else { b[k] = a[j]; inv += (mid - i) as u64; j += 1; }
            k += 1;
        }
        while i < mid { b[k] = a[i]; i += 1; k += 1; }
        while j < a.len() { b[k] = a[j]; j += 1; k += 1; }
        a.copy_from_slice(&b[..a.len()]);
        inv
    }
    let run = |(row, res): (usize, &mut f64)| {
        let (os, ms) = (&obs[row * n_core..(row + 1) * n_core], &mod_arr[row * n_core..(row + 1) * n_core]);
        let mut pairs: Vec<(f64, f64)> = (0..n_core).filter_map(|i| {
            let (o, m) = (os[i].to_f64(), ms[i].to_f64());
            (!o.is_nan() && !m.is_nan()).then_some((o, m))
        }).collect();
        let n = pairs.len() as u64;
        if n < 2 { return; }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let (tot, mut xt, mut xyt, mut i) = (n * (n - 1) / 2, 0_u64, 0_u64, 0);
        while i < pairs.len() {
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == pairs[i].0 { j += 1; }
            let tx = (j - i) as u64;
            if tx > 1 {
                xt += tx * (tx - 1) / 2;
                let mut p = i;
                while p < j {
                    let mut q = p + 1;
                    while q < j && pairs[q].1 == pairs[p].1 { q += 1; }
                    let txy = (q - p) as u64;
                    if txy > 1 { xyt += txy * (txy - 1) / 2; }
                    p = q;
                }
            }
            i = j;
        }
        let mut yv: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let mut buf = vec![0.0; yv.len()];
        let disc = inv_count(&mut yv, &mut buf);
        let (mut yt, mut p) = (0_u64, 0);
        while p < yv.len() {
            let mut q = p + 1;
            while q < yv.len() && yv[q] == yv[p] { q += 1; }
            let ty = (q - p) as u64;
            if ty > 1 { yt += ty * (ty - 1) / 2; }
            p = q;
        }
        if tot > xt && tot > yt {
            *res = ((tot - xt - yt + xyt) as f64 - 2.0 * (disc as f64)) / (((tot - xt) as f64) * ((tot - yt) as f64)).sqrt();
        }
    };
    if parallel && n_outer > 1 { out.par_iter_mut().enumerate().for_each(run); }
    else { out.iter_mut().enumerate().for_each(run); }
    out
}

// --- Ensemble, Block-State Bootstrap, Geodesic Track & Temporal Kernels ---

pub fn crps_batch<T: SampleFloat>(ens: &[T], obs: &[T], fair: bool, n_outer: usize, n_mem: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer];
    if n_mem == 0 || (fair && n_mem < 2) { return out; }
    let mf = n_mem as f64;
    let den = mf * (if fair { (n_mem - 1) as f64 } else { mf });
    let scale = den.recip();
    let run = |(idx, res): (usize, &mut f64)| {
        let y = obs[idx].to_f64();
        if !y.is_finite() { return; }
        let mut local = [0.0; 16];
        let mut large;
        let members = if n_mem <= local.len() {
            &mut local[..n_mem]
        } else {
            large = vec![0.0; n_mem];
            &mut large
        };
        let mut mae = 0.0;
        for (slot, &x) in members.iter_mut().zip(&ens[idx * n_mem..(idx + 1) * n_mem]) {
            let v = x.to_f64();
            if !v.is_finite() { return; }
            mae += (v - y).abs();
            *slot = v;
        }
        if n_mem <= 16 {
            members.sort_unstable_by(f64::total_cmp);
        } else {
            members.sort_unstable_by(|a, b| a.partial_cmp(b).expect("ensemble members are finite"));
        }
        let spread: f64 = members.iter().enumerate()
            .map(|(k, &value)| ((2.0 * (k as f64 + 1.0) - mf - 1.0) * scale) * value)
            .sum();
        *res = (mae / mf - spread).max(0.0);
    };
    if parallel && n_outer > 1 { out.par_iter_mut().enumerate().for_each(run); }
    else { out.iter_mut().enumerate().for_each(run); }
    out
}

pub fn ensemble_moments_batch<T: SampleFloat>(ens: &[T], require_all_finite: bool, n_outer: usize, n_mem: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_outer * 3];
    let run = |(idx, dst): (usize, &mut [f64])| {
        let (mut n, mut mean, mut m2) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &x in &ens[idx * n_mem..(idx + 1) * n_mem] {
            let v = x.to_f64();
            if v.is_finite() {
                n += 1.0;
                let dp = v - mean;
                mean += dp / n;
                m2 += dp * (v - mean);
            } else if require_all_finite {
                dst[0] = 0.0; dst[1] = f64::NAN; dst[2] = f64::NAN;
                return;
            }
        }
        dst[0] = n;
        if n > 0.0 { dst[1] = mean; dst[2] = m2 / n; } else { dst[1] = f64::NAN; dst[2] = f64::NAN; }
    };
    if parallel && n_outer > 1 { out.par_chunks_mut(3).enumerate().for_each(run); }
    else { out.chunks_mut(3).enumerate().for_each(run); }
    out
}

pub fn rank_histogram_chunk<T: SampleFloat>(ens: &[T], obs: &[T], n_cases: usize, n_mem: usize) -> Vec<f64> {
    let mut deltas = vec![0.0_f64; n_mem + 2];
    for c in 0..n_cases {
        let y = obs[c].to_f64();
        if !y.is_finite() { continue; }
        let (mut lower, mut tied, mut ok) = (0_usize, 0_usize, true);
        for &x in &ens[c * n_mem..(c + 1) * n_mem] {
            let v = x.to_f64();
            if !v.is_finite() { ok = false; break; }
            if v < y { lower += 1; } else if v == y { tied += 1; }
        }
        if ok {
            let share = 1.0 / ((tied + 1) as f64);
            deltas[lower] += share;
            deltas[lower + tied + 1] -= share;
        }
    }
    let (mut counts, mut run) = (vec![0.0_f64; n_mem + 1], 0.0_f64);
    for r in 0..=n_mem { run += deltas[r]; counts[r] = run.max(0.0); }
    counts
}

pub fn bootstrap_metric_code(name: &str) -> Option<u8> {
    match name.to_ascii_uppercase().as_str() {
        "MB" | "BIAS" | "MO" => Some(0),
        "MAE" | "ME" => Some(1),
        "MSE" => Some(2),
        "RMSE" | "RM" => Some(3),
        "R" | "PEARSONR" | "CORR" => Some(4),
        "R2" => Some(5),
        "NSE" | "NSC" => Some(6),
        "KGE" => Some(7),
        "CCC" => Some(8),
        "NMB" => Some(9),
        "NME" => Some(10),
        _ => None,
    }
}

fn eval_boot_state(s: &[f64], code: u8, min_p: f64) -> f64 {
    if s[5] < min_p || s[6] <= 0.0 { return f64::NAN; }
    let (w, mo, mm, m2o, m2m, cov, wad) = (s[6], s[7], s[8], s[9], s[10], s[11], s[12]);
    let bias = mm - mo;
    let sse = (m2m + m2o - 2.0 * cov).max(0.0) + w * bias * bias;
    let mse = sse / w;
    match code {
        0 => s[2] / w,
        1 => wad / w,
        2 => mse,
        3 => mse.sqrt(),
        4 | 5 | 7 => {
            let (vo, vm, cv) = (m2o / w, m2m / w, cov / w);
            let sd = (vo * vm).sqrt();
            if !(sd > 0.0) { return f64::NAN; }
            let r = (cv / sd).clamp(-1.0, 1.0);
            match code {
                4 => r,
                5 => r * r,
                7 => if vo > 0.0 && mo != 0.0 {
                    1.0 - ((r - 1.0).powi(2) + ((vm / vo).sqrt() - 1.0).powi(2) + (mm / mo - 1.0).powi(2)).sqrt()
                } else { f64::NAN },
                _ => f64::NAN,
            }
        }
        6 => if m2o > 0.0 { 1.0 - sse / m2o } else if sse == 0.0 { 1.0 } else { f64::NEG_INFINITY },
        8 => {
            let scale = (m2o + m2m) / w + bias * bias;
            if scale > 0.0 { 2.0 * (cov / w) / scale } else { f64::NAN }
        }
        9 => if mo != 0.0 { 100.0 * (s[2] / w) / mo } else { f64::NAN },
        10 => if mo != 0.0 { 100.0 * (wad / w) / mo } else { f64::NAN },
        _ => f64::NAN,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paired_block_bootstrap_batch<T: SampleFloat>(
    obs: &[T], fcst: &[T], ctrl: &[T], metric_code: u8, n_boot: usize, block_size: usize,
    confidence_level: f64, starts: &[i64], target: Option<f64>, min_pairs: usize,
    n_outer: usize, n_time: usize, parallel: bool,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer * 9];
    if block_size == 0 || block_size > n_time || n_time / block_size == 0 || n_boot == 0 { return out; }
    let layout = Layout::new(PlanFlags::BASE, 0);
    let (n_draw, alpha) = (n_time / block_size, 0.5 * (1.0 - confidence_level));

    let run = |(row, dst): (usize, &mut [f64])| {
        let b = row * n_time;
        let (mut full_f, mut full_c) = (vec![0.0; layout.total_slots], vec![0.0; layout.total_slots]);
        // An overlapping window is a suffix of one disjoint block plus a
        // prefix of the next one. Build both in linear time without subtracting
        // nearly equal moment states or walking each window's samples again.
        let mut blk_f = vec![[0.0; Layout::BASE_LEN]; n_time];
        let mut blk_c = vec![[0.0; Layout::BASE_LEN]; n_time];
        let add = |st: &mut [f64], o: f64, m: f64| {
            // Summing residuals directly preserves exact ties in MB and NMB sign tests.
            st[2] += m - o;
            st[3] += 1.0; st[4] += 1.0;
            let (mut wa, mut wmo, mut wmm, mut wm2o, mut wm2m, mut wcov) = (st[6], st[7], st[8], st[9], st[10], st[11]);
            pebay_step(&mut wa, &mut wmo, &mut wmm, &mut wm2o, &mut wm2m, &mut wcov, o, m, 1.0);
            st[5] = wa; st[6] = wa; st[7] = wmo; st[8] = wmm; st[9] = wm2o; st[10] = wm2m; st[11] = wcov; st[12] += (m - o).abs();
        };
        let sample = |i: usize| (obs[b + i].to_f64(), fcst[b + i].to_f64(), ctrl[b + i].to_f64());
        for begin in (0..n_time).step_by(block_size) {
            let end = begin.saturating_add(block_size).min(n_time);
            let mut suffix_f = [0.0; Layout::BASE_LEN];
            let mut suffix_c = [0.0; Layout::BASE_LEN];
            for i in (begin..end).rev() {
                let (o, f, c) = sample(i);
                if o.is_finite() && f.is_finite() && c.is_finite() {
                    add(&mut suffix_f, o, f);
                    add(&mut suffix_c, o, c);
                }
                blk_f[i] = suffix_f;
                blk_c[i] = suffix_c;
            }
            merge_state_slice(&mut full_f, &suffix_f, &layout);
            merge_state_slice(&mut full_c, &suffix_c, &layout);

            if begin > 0 && block_size > 1 {
                let mut prefix_f = [0.0; Layout::BASE_LEN];
                let mut prefix_c = [0.0; Layout::BASE_LEN];
                for (i, window_start) in (begin..end).zip(begin + 1 - block_size..begin) {
                    let (o, f, c) = sample(i);
                    if o.is_finite() && f.is_finite() && c.is_finite() {
                        add(&mut prefix_f, o, f);
                        add(&mut prefix_c, o, c);
                    }
                    merge_state_slice(&mut blk_f[window_start], &prefix_f, &layout);
                    merge_state_slice(&mut blk_c[window_start], &prefix_c, &layout);
                }
            }
        }
        let cnt = full_f[5];
        dst[7] = cnt;
        if cnt < (min_pairs as f64) { dst[6] = 0.0; return; }
        let (fs, cs) = (eval_boot_state(&full_f, metric_code, min_pairs as f64), eval_boot_state(&full_c, metric_code, min_pairs as f64));
        dst[0] = fs - cs; dst[1] = fs; dst[2] = cs;
        dst[8] = target.map_or(fs - cs, |t| (fs - t).abs() - (cs - t).abs());

        let (mut af, mut ac, mut diffs) = (vec![0.0; layout.total_slots], vec![0.0; layout.total_slots], Vec::with_capacity(n_boot));
        for bi in 0..n_boot {
            af.fill(0.0); ac.fill(0.0);
            for &ix in &starts[bi * n_draw..(bi + 1) * n_draw] {
                merge_state_slice(&mut af, &blk_f[ix as usize], &layout);
                merge_state_slice(&mut ac, &blk_c[ix as usize], &layout);
            }
            let (sf, sc) = (eval_boot_state(&af, metric_code, min_pairs as f64), eval_boot_state(&ac, metric_code, min_pairs as f64));
            let d = target.map_or(sf - sc, |t| (sf - t).abs() - (sc - t).abs());
            if d.is_finite() { diffs.push(d); }
        }
        dst[6] = diffs.len() as f64;
        if !diffs.is_empty() {
            let n_d = diffs.len() as f64;
            let below = (diffs.iter().filter(|&&d| d <= 0.0).count() as f64 + 1.0) / (n_d + 1.0);
            let above = (diffs.iter().filter(|&&d| d >= 0.0).count() as f64 + 1.0) / (n_d + 1.0);
            dst[5] = 1.0 - (2.0 * below.min(above)).min(1.0);
            diffs.sort_unstable_by(|a, b| a.total_cmp(b));
            let q_fn = |q: f64| -> f64 {
                if diffs.len() == 1 { return diffs[0]; }
                let p = q * ((diffs.len() - 1) as f64);
                let (lo, hi) = (p.floor() as usize, p.ceil() as usize);
                diffs[lo] * (1.0 - (p - lo as f64)) + diffs[hi] * (p - lo as f64)
            };
            dst[3] = q_fn(alpha); dst[4] = q_fn(1.0 - alpha);
        }
    };
    if parallel && n_outer > 1 { out.par_chunks_mut(9).enumerate().for_each(run); }
    else { out.chunks_mut(9).enumerate().for_each(run); }
    out
}

pub fn dtw_batch<T: SampleFloat>(obs: &[T], mod_arr: &[T], n_outer: usize, n_obs: usize, n_mod: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer];
    let run = |(row, res): (usize, &mut f64)| {
        let ov: Vec<f64> = obs[row * n_obs..(row + 1) * n_obs].iter().map(|x| x.to_f64()).filter(|x| !x.is_nan()).collect();
        let mv: Vec<f64> = mod_arr[row * n_mod..(row + 1) * n_mod].iter().map(|x| x.to_f64()).filter(|x| !x.is_nan()).collect();
        if ov.is_empty() || mv.is_empty() { return; }
        let (mut prev, mut curr) = (vec![f64::INFINITY; mv.len() + 1], vec![f64::INFINITY; mv.len() + 1]);
        prev[0] = 0.0;
        for &oi in &ov {
            curr[0] = f64::INFINITY;
            for j in 1..=mv.len() { curr[j] = (oi - mv[j - 1]).abs() + prev[j].min(curr[j - 1]).min(prev[j - 1]); }
            std::mem::swap(&mut prev, &mut curr);
        }
        *res = prev[mv.len()];
    };
    if parallel && n_outer > 1 { out.par_iter_mut().enumerate().for_each(run); }
    else { out.iter_mut().enumerate().for_each(run); }
    out
}

pub fn haversine_batch<T: SampleFloat>(lat1: &[T], lon1: &[T], lat2: &[T], lon2: &[T], radius: f64) -> Vec<f64> {
    (0..lat1.len()).map(|i| {
        let (p1, l1, p2, l2) = (lat1[i].to_f64().to_radians(), lon1[i].to_f64().to_radians(), lat2[i].to_f64().to_radians(), lon2[i].to_f64().to_radians());
        let a = (0.5 * (p2 - p1)).sin().powi(2) + p1.cos() * p2.cos() * (0.5 * (l2 - l1)).sin().powi(2);
        2.0 * radius * a.clamp(0.0, 1.0).sqrt().asin()
    }).collect()
}

pub fn bearing_deg_batch<T: SampleFloat>(lat1: &[T], lon1: &[T], lat2: &[T], lon2: &[T]) -> Vec<f64> {
    (0..lat1.len()).map(|i| {
        let (p1, l1, p2, l2) = (lat1[i].to_f64().to_radians(), lon1[i].to_f64().to_radians(), lat2[i].to_f64().to_radians(), lon2[i].to_f64().to_radians());
        let dl = l2 - l1;
        let deg = (dl.sin() * p2.cos()).atan2(p1.cos() * p2.sin() - p1.sin() * p2.cos() * dl.cos()).to_degrees();
        (deg + 360.0).rem_euclid(360.0)
    }).collect()
}

pub fn convolve1d_nan_batch<T: SampleFloat>(data: &[T], kernel: &[f64], n_outer: usize, n_len: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer * n_len];
    if kernel.is_empty() || n_len == 0 { return out; }
    let origin = (kernel.len() / 2) as isize;
    let run = |(row, dst): (usize, &mut [f64])| {
        let src = &data[row * n_len..(row + 1) * n_len];
        for i in 0..n_len {
            let (mut acc, mut ok) = (0.0, true);
            for (ki, &kw) in kernel.iter().enumerate() {
                let si = (i as isize) + (origin - (ki as isize));
                if si < 0 || si >= (n_len as isize) { ok = false; break; }
                let v = src[si as usize].to_f64();
                if v.is_nan() { ok = false; break; }
                acc += v * kw;
            }
            if ok { dst[i] = acc; }
        }
    };
    if parallel && n_outer > 1 { out.par_chunks_mut(n_len).enumerate().for_each(run); }
    else { out.chunks_mut(n_len).enumerate().for_each(run); }
    out
}

pub fn detrend_linear_batch<T: SampleFloat>(data: &[T], n_outer: usize, n_len: usize, parallel: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_outer * n_len];
    if n_len == 0 { return out; }
    let nf = n_len as f64;
    let xm = 0.5 * (nf - 1.0);
    let sxx = nf * (nf * nf - 1.0) / 12.0;
    let run = |(row, dst): (usize, &mut [f64])| {
        let src = &data[row * n_len..(row + 1) * n_len];
        let (mut sy, mut sxy) = (0.0, 0.0);
        for (i, &val) in src.iter().enumerate() {
            let y = val.to_f64();
            if y.is_nan() { dst.fill(f64::NAN); return; }
            sy += y; sxy += ((i as f64) - xm) * y;
        }
        let (ym, slp) = (sy / nf, if sxx > 0.0 { sxy / sxx } else { 0.0 });
        for (i, &val) in src.iter().enumerate() {
            dst[i] = val.to_f64() - (ym + slp * ((i as f64) - xm));
        }
    };
    if parallel && n_outer > 1 { out.par_chunks_mut(n_len).enumerate().for_each(run); }
    else { out.chunks_mut(n_len).enumerate().for_each(run); }
    out
}
