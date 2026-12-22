use crate::SampleFloat;
use bitflags::bitflags;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PlanFlags: u32 {
        const BASE         = 1 << 0; // 18 slots: coverage + weighted & unweighted Pébay + weighted |m-o|
        const EXTREMA      = 1 << 1; // 8 slots: min_o, max_o, min_m, max_m, argmax_o_val/idx, argmax_m_val/idx
        const REL_RATIO    = 1 << 2; // 11 slots: MNB, MNE, MAPE, RMSPE, MAPE_mod, FB, FE, sMAPE
        const GEOMETRIC    = 1 << 3; // MG and VG
        const VOL_TOL      = 1 << 4; // 5 slots: VETS min(o,m), u_abs_err, w_fac2, u_fac2, u_pc
        const CIRCULAR     = 1 << 5; // 6 slots: WDMB, WDME, WDRMSE + unpaired radian sums for WDAC
        const THRESHOLDS   = 1 << 6; // 3 * T open thresholds (>= t) via O(log T) suffix buckets
        const RANGE_THRESH = 1 << 7; // 3 * T range thresholds (lo <= x < hi)
        const LOG_ERROR    = 1 << 8;
        const RMSLE        = 1 << 9;
        const NSELOG       = 1 << 10;
        const BIAS_RATIOS  = 1 << 11; // MNB and MNE only
        const ERROR_SUM    = 1 << 12; // Standalone MB
        const SQUARED_SUM  = 1 << 13; // Standalone RMSE
        const ABSOLUTE_SUM = 1 << 14; // Standalone MAE
        const COUNTS_ONLY  = 1 << 15; // Standalone contingency table
        const STANDALONE_ERROR = Self::ERROR_SUM.bits() | Self::SQUARED_SUM.bits() | Self::ABSOLUTE_SUM.bits();
        const LOG          = Self::GEOMETRIC.bits() | Self::LOG_ERROR.bits()
                           | Self::RMSLE.bits() | Self::NSELOG.bits();
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Pass2Flags: u32 {
        const IOA_SQ   = 1 << 0; // IOA, IOA_m, IOA_prime
        const IOA_ABS  = 1 << 1; // d1
        const OBS_ABS  = 1 << 2; // E1, E1_prime, mNSE
        const RNSE     = 1 << 3; // rNSE (2 slots: num, den)
        const CIRC_IOA = 1 << 4; // WDIOA, WDIOA_m (2 slots: num, den)
        const WDAC_SIN = 1 << 5; // WDAC (3 slots: ab, a2, b2)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub flags: PlanFlags,
    pub ext_off: usize,
    pub rel_off: usize,
    pub log_off: usize,
    pub vol_off: usize,
    pub circ_off: usize,
    pub thr_off: usize,
    pub n_thresholds: usize,
    pub total_slots: usize,
}

impl Layout {
    pub const BASE_LEN: usize = 18;
    pub const EXT_LEN: usize = 8;
    pub const REL_LEN: usize = 11;
    pub const LOG_LEN: usize = 10;
    pub const VOL_LEN: usize = 5;
    pub const CIRC_LEN: usize = 6;

    pub fn new(flags: PlanFlags, n_thresholds: usize) -> Self {
        let flags = flags | PlanFlags::BASE;
        let mut cur = if flags.intersects(PlanFlags::STANDALONE_ERROR) { 2 } else { Self::BASE_LEN };
        let mut alloc = |cond: bool, n: usize| {
            let s = cur;
            if cond {
                cur += n;
            }
            s
        };
        let ext_off = alloc(flags.contains(PlanFlags::EXTREMA), Self::EXT_LEN);
        let rel_off = alloc(flags.intersects(PlanFlags::REL_RATIO | PlanFlags::BIAS_RATIOS), Self::REL_LEN);
        let log_off = alloc(flags.intersects(PlanFlags::LOG), Self::LOG_LEN);
        let vol_off = alloc(flags.contains(PlanFlags::VOL_TOL), Self::VOL_LEN);
        let circ_off = alloc(flags.contains(PlanFlags::CIRCULAR), Self::CIRC_LEN);
        let has_thr = flags.intersects(PlanFlags::THRESHOLDS | PlanFlags::RANGE_THRESH) && n_thresholds > 0;
        let thr_off = alloc(has_thr, 3 * n_thresholds);
        Self {
            flags,
            ext_off,
            rel_off,
            log_off,
            vol_off,
            circ_off,
            thr_off,
            n_thresholds: if has_thr { n_thresholds } else { 0 },
            total_slots: cur,
        }
    }

    #[inline]
    pub fn init_slice(&self, s: &mut [f64]) {
        s.fill(0.0);
        if self.flags.contains(PlanFlags::EXTREMA) {
            let e = self.ext_off;
            s[e] = f64::INFINITY;
            s[e + 1] = f64::NEG_INFINITY;
            s[e + 2] = f64::INFINITY;
            s[e + 3] = f64::NEG_INFINITY;
            s[e + 4] = f64::NEG_INFINITY;
            s[e + 5] = -1.0;
            s[e + 6] = f64::NEG_INFINITY;
            s[e + 7] = -1.0;
        }
    }

    pub fn init_buffer(&self, buf: &mut [f64]) {
        if self.flags.contains(PlanFlags::EXTREMA) {
            for chunk in buf.chunks_exact_mut(self.total_slots) {
                self.init_slice(chunk);
            }
        } else {
            buf.fill(0.0);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Pass2Layout {
    pub flags: Pass2Flags,
    pub ioa_sq_off: usize,
    pub ioa_abs_off: usize,
    pub obs_abs_off: usize,
    pub rnse_off: usize,
    pub circ_ioa_off: usize,
    pub wdac_off: usize,
    pub total_slots: usize,
}

impl Pass2Layout {
    pub fn new(flags: Pass2Flags) -> Self {
        let mut cur = 0;
        let mut alloc = |f: Pass2Flags, n: usize| {
            let s = cur;
            if flags.contains(f) {
                cur += n;
            }
            s
        };
        Self {
            flags,
            ioa_sq_off: alloc(Pass2Flags::IOA_SQ, 1),
            ioa_abs_off: alloc(Pass2Flags::IOA_ABS, 1),
            obs_abs_off: alloc(Pass2Flags::OBS_ABS, 1),
            rnse_off: alloc(Pass2Flags::RNSE, 2),
            circ_ioa_off: alloc(Pass2Flags::CIRC_IOA, 2),
            wdac_off: alloc(Pass2Flags::WDAC_SIN, 3),
            total_slots: cur,
        }
    }
}

#[inline(always)]
pub(crate) fn wrap_deg_180(diff: f64) -> f64 {
    (diff + 180.0).rem_euclid(360.0) - 180.0
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn pebay_step(
    w_acc: &mut f64,
    mo: &mut f64,
    mm: &mut f64,
    m2o: &mut f64,
    m2m: &mut f64,
    cov: &mut f64,
    o: f64,
    m: f64,
    w: f64,
) {
    let w_new = *w_acc + w;
    *w_acc = w_new;
    let r = w / w_new;
    let do_pre = o - *mo;
    let dm_pre = m - *mm;
    *mo += do_pre * r;
    *mm += dm_pre * r;
    *m2o += w * do_pre * (o - *mo);
    *m2m += w * dm_pre * (m - *mm);
    *cov += w * dm_pre * (o - *mo);
}

#[inline(always)]
pub fn pebay_merge_block(dst: &mut [f64], src: &[f64], w_idx: usize, mo_idx: usize) {
    let wb = src[w_idx];
    if wb <= 0.0 {
        return;
    }
    let wa = dst[w_idx];
    if wa <= 0.0 {
        dst[w_idx] = wb;
        dst[mo_idx..mo_idx + 5].copy_from_slice(&src[mo_idx..mo_idx + 5]);
        return;
    }
    let wab = wa + wb;
    let do_val = src[mo_idx] - dst[mo_idx];
    let dm_val = src[mo_idx + 1] - dst[mo_idx + 1];
    let scale = (wa * wb) / wab;
    dst[w_idx] = wab;
    dst[mo_idx] += do_val * (wb / wab);
    dst[mo_idx + 1] += dm_val * (wb / wab);
    dst[mo_idx + 2] += src[mo_idx + 2] + do_val * do_val * scale;
    dst[mo_idx + 3] += src[mo_idx + 3] + dm_val * dm_val * scale;
    dst[mo_idx + 4] += src[mo_idx + 4] + do_val * dm_val * scale;
}

#[inline(always)]
pub(crate) fn update_usable_sample(
    s: &mut [f64],
    layout: &Layout,
    o: f64,
    m: f64,
    w: f64,
    has_weights: bool,
    pc_tol: f64,
) {
    let diff = m - o;
    let adiff = diff.abs();

    let (mut wa, mut wmo, mut wmm, mut wm2o, mut wm2m, mut wcov) =
        (s[6], s[7], s[8], s[9], s[10], s[11]);
    pebay_step(&mut wa, &mut wmo, &mut wmm, &mut wm2o, &mut wm2m, &mut wcov, o, m, w);
    s[6] = wa; s[7] = wmo; s[8] = wmm; s[9] = wm2o; s[10] = wm2m; s[11] = wcov;
    s[12] += w * adiff;

    if has_weights {
        let (mut ua, mut umo, mut umm, mut um2o, mut um2m, mut ucov) =
            (s[5], s[13], s[14], s[15], s[16], s[17]);
        pebay_step(&mut ua, &mut umo, &mut umm, &mut um2o, &mut um2m, &mut ucov, o, m, 1.0);
        s[5] = ua; s[13] = umo; s[14] = umm; s[15] = um2o; s[16] = um2m; s[17] = ucov;
    }

    if layout.flags.contains(PlanFlags::EXTREMA) {
        let e = layout.ext_off;
        s[e] = s[e].min(o);
        s[e + 1] = s[e + 1].max(o);
        s[e + 2] = s[e + 2].min(m);
        s[e + 3] = s[e + 3].max(m);
    }
    let full_rel = layout.flags.contains(PlanFlags::REL_RATIO);
    if full_rel || layout.flags.contains(PlanFlags::BIAS_RATIOS) {
        let rl = layout.rel_off;
        // Xarray skips NaN ratios (0/0) but keeps signed infinities.
        if o != 0.0 || diff != 0.0 {
            let rel = diff / o;
            s[rl] += 1.0;
            s[rl + 1] += rel;
            s[rl + 2] += adiff / o;
            if full_rel {
                s[rl + 3] += adiff / o.abs();
                s[rl + 4] += rel * rel;
            }
        }
        if full_rel {
            s[rl + 5] += adiff / o.abs().max(1e-8);
            let sum = m + o;
            if sum != 0.0 || diff != 0.0 {
                s[rl + 6] += 1.0;
                s[rl + 7] += diff / sum;
                s[rl + 8] += adiff / sum;
            }
            let abs_om = m.abs() + o.abs();
            if abs_om > 0.0 {
                s[rl + 9] += 1.0;
                s[rl + 10] += adiff / abs_om;
            }
        }
    }
    let lg = layout.log_off;
    const EPSILON: f64 = 1e-10;
    if layout.flags.contains(PlanFlags::GEOMETRIC) {
        let lr = (if m <= 0.0 { EPSILON } else { m }).ln() - (if o <= 0.0 { EPSILON } else { o }).ln();
        s[lg] += w;
        s[lg + 1] += w * lr;
        s[lg + 2] += w * lr * lr;
    }
    if layout.flags.contains(PlanFlags::LOG_ERROR) {
        let la = (m.abs() + EPSILON).ln() - (o.abs() + EPSILON).ln();
        s[lg + 3] += la * la;
    }
    if layout.flags.contains(PlanFlags::RMSLE) {
        let l1p = (m.max(0.0) + EPSILON).ln_1p() - (o.max(0.0) + EPSILON).ln_1p();
        s[lg + 4] += l1p * l1p;
    }
    if layout.flags.contains(PlanFlags::NSELOG) && o + 1e-6 > 0.0 && m + 1e-6 > 0.0 {
        let (lo, lm) = ((o + 1e-6).ln(), (m + 1e-6).ln());
        let wn = s[lg + 5] + w;
        s[lg + 5] = wn;
        let r = w / wn;
        let dp = lo - s[lg + 6];
        s[lg + 6] += dp * r;
        s[lg + 7] += (lm - s[lg + 7]) * r;
        s[lg + 8] += w * dp * (lo - s[lg + 6]);
        s[lg + 9] += w * (lm - lo).powi(2);
    }
    if layout.flags.contains(PlanFlags::VOL_TOL) {
        let vl = layout.vol_off;
        s[vl] += w * o.min(m);
        s[vl + 1] += adiff;
        if o != 0.0 && (0.5..=2.0).contains(&(m / o)) {
            s[vl + 2] += w;
            s[vl + 3] += 1.0;
        }
        if adiff <= pc_tol * o.abs() {
            s[vl + 4] += 1.0;
        }
    }
    if layout.flags.contains(PlanFlags::CIRCULAR) {
        let c = layout.circ_off;
        let cb = wrap_deg_180(diff);
        s[c] += 1.0;
        s[c + 1] += cb;
        s[c + 2] += cb.abs();
        s[c + 3] += cb * cb;
    }
}

pub fn merge_state_slice(dst: &mut [f64], src: &[f64], layout: &Layout) {
    if layout.flags.intersects(PlanFlags::STANDALONE_ERROR) {
        dst[0] += src[0];
        dst[1] += src[1];
        return;
    }
    for k in 0..5 {
        dst[k] += src[k];
    }
    pebay_merge_block(dst, src, 6, 7);
    dst[12] += src[12];
    pebay_merge_block(dst, src, 5, 13);

    if layout.flags.contains(PlanFlags::EXTREMA) {
        let e = layout.ext_off;
        dst[e] = dst[e].min(src[e]);
        dst[e + 1] = dst[e + 1].max(src[e + 1]);
        dst[e + 2] = dst[e + 2].min(src[e + 2]);
        dst[e + 3] = dst[e + 3].max(src[e + 3]);
        if src[e + 5] >= 0.0
            && (dst[e + 5] < 0.0
                || src[e + 4] > dst[e + 4]
                || (src[e + 4] == dst[e + 4] && src[e + 5] < dst[e + 5]))
        {
            dst[e + 4] = src[e + 4];
            dst[e + 5] = src[e + 5];
        }
        if src[e + 7] >= 0.0
            && (dst[e + 7] < 0.0
                || src[e + 6] > dst[e + 6]
                || (src[e + 6] == dst[e + 6] && src[e + 7] < dst[e + 7]))
        {
            dst[e + 6] = src[e + 6];
            dst[e + 7] = src[e + 7];
        }
    }
    if layout.flags.intersects(PlanFlags::REL_RATIO | PlanFlags::BIAS_RATIOS) {
        for i in 0..Layout::REL_LEN {
            dst[layout.rel_off + i] += src[layout.rel_off + i];
        }
    }
    if layout.flags.intersects(PlanFlags::LOG) {
        let lg = layout.log_off;
        for i in 0..5 {
            dst[lg + i] += src[lg + i];
        }
        let wb = src[lg + 5];
        if wb > 0.0 {
            let wa = dst[lg + 5];
            if wa <= 0.0 {
                dst[lg + 5..lg + 10].copy_from_slice(&src[lg + 5..lg + 10]);
            } else {
                let wab = wa + wb;
                let d_o = src[lg + 6] - dst[lg + 6];
                dst[lg + 5] = wab;
                dst[lg + 6] += d_o * (wb / wab);
                dst[lg + 7] += (src[lg + 7] - dst[lg + 7]) * (wb / wab);
                dst[lg + 8] += src[lg + 8] + d_o * d_o * ((wa * wb) / wab);
                dst[lg + 9] += src[lg + 9];
            }
        }
    }
    if layout.flags.contains(PlanFlags::VOL_TOL) {
        for i in 0..Layout::VOL_LEN {
            dst[layout.vol_off + i] += src[layout.vol_off + i];
        }
    }
    if layout.flags.contains(PlanFlags::CIRCULAR) {
        for i in 0..Layout::CIRC_LEN {
            dst[layout.circ_off + i] += src[layout.circ_off + i];
        }
    }
    if layout.n_thresholds > 0 {
        for i in 0..(3 * layout.n_thresholds) {
            dst[layout.thr_off + i] += src[layout.thr_off + i];
        }
    }
}

/// Unified Pass-1 accumulator supporting ungrouped (`group_ids = &[0]`, `n_groups = 1`)
/// and multi-key grouped (`group_ids` in `0..n_groups`, `< 0` skipped) + `u64` region bitmasks.
#[allow(clippy::too_many_arguments)]
fn accumulate_error_rows<T: SampleFloat, const POWER: u8>(
    obs: &[T],
    model: &[T],
    weights: &[T],
    has_weights: bool,
    n_outer: usize,
    n_core: usize,
    parallel: bool,
) -> Result<Vec<f64>, &'static str> {
    let invalid_weight = AtomicBool::new(false);
    let full_weights = weights.len() == obs.len();
    let mut out = vec![0.0; 2 * n_outer];
    let calculate = |(row, state): (usize, &mut [f64])| {
        let range = row * n_core..(row + 1) * n_core;
        let pairs = obs[range.clone()].iter().zip(&model[range.clone()]);
        let mut sum = 0.0;
        let mut total = 0.0;
        if has_weights {
            let row_weights = if full_weights { &weights[range] } else { weights };
            for ((&o, &m), &w) in pairs.zip(row_weights) {
                let (o, m, w) = (o.to_f64(), m.to_f64(), w.to_f64());
                if w < 0.0 || w.is_infinite() {
                    invalid_weight.store(true, Ordering::Relaxed);
                    return;
                }
                if w > 0.0 && o.is_finite() && m.is_finite() {
                    let error = m - o;
                    sum += w * match POWER { 1 => error.abs(), 2 => error * error, _ => error };
                    total += w;
                }
            }
        } else {
            for (&o, &m) in pairs {
                let (o, m) = (o.to_f64(), m.to_f64());
                if o.is_finite() && m.is_finite() {
                    let error = m - o;
                    sum += match POWER { 1 => error.abs(), 2 => error * error, _ => error };
                    total += 1.0;
                }
            }
        }
        state.copy_from_slice(&[sum, total]);
    };
    if parallel && n_outer > 1 {
        out.par_chunks_mut(2).enumerate().for_each(calculate);
    } else {
        out.chunks_mut(2).enumerate().for_each(calculate);
    }
    if invalid_weight.load(Ordering::Relaxed) {
        return Err("Weights must be finite and nonnegative where present.");
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_grouped_batch<T: SampleFloat>(
    obs: &[T],
    mod_arr: &[T],
    weights: &[T],
    has_weights: bool,
    group_ids: &[i32],
    region_bits: &[u64],
    thresholds: &[f64],
    maxvals: &[f64],
    minval: Option<f64>,
    maxval: Option<f64>,
    pc_tol: f64,
    idx_offset: usize,
    weight_contingency: bool,
    n_outer: usize,
    n_core: usize,
    n_groups: usize,
    n_regions: usize,
    layout: Layout,
    parallel: bool,
) -> Result<Vec<f64>, &'static str> {
    if layout.flags.intersects(PlanFlags::STANDALONE_ERROR) {
        if n_groups != 1 || n_regions != 1 || group_ids != [0] || region_bits != [1]
            || minval.is_some() || maxval.is_some() || layout.total_slots != 2
        {
            return Err("Invalid inputs for a standalone error reduction.");
        }
        return if layout.flags.contains(PlanFlags::SQUARED_SUM) {
            accumulate_error_rows::<T, 2>(obs, mod_arr, weights, has_weights, n_outer, n_core, parallel)
        } else if layout.flags.contains(PlanFlags::ABSOLUTE_SUM) {
            accumulate_error_rows::<T, 1>(obs, mod_arr, weights, has_weights, n_outer, n_core, parallel)
        } else {
            accumulate_error_rows::<T, 0>(obs, mod_arr, weights, has_weights, n_outer, n_core, parallel)
        };
    }
    let bad_weight = AtomicBool::new(false);
    let n_buckets = n_groups * n_regions;
    let row_stride = n_buckets * layout.total_slots;
    let mut out = vec![0.0_f64; n_outer * row_stride];
    layout.init_buffer(&mut out);
    if n_buckets == 0 {
        return Ok(out);
    }

    let w_is_2d = has_weights && weights.len() == n_outer * n_core && n_outer > 1;
    let g_is_2d = group_ids.len() == n_outer * n_core && n_outer > 1;
    let r_is_2d = region_bits.len() == n_outer * n_core && n_outer > 1;
    let (uniform_g, uniform_r) = (group_ids.len() == 1, region_bits.len() == 1);
    let n_th = layout.n_thresholds;
    let counts_only = layout.flags.contains(PlanFlags::COUNTS_ONLY);
    let (do_ext, do_circ) = (
        layout.flags.contains(PlanFlags::EXTREMA),
        layout.flags.contains(PlanFlags::CIRCULAR),
    );
    let do_open_thr = layout.flags.contains(PlanFlags::THRESHOLDS) && n_th > 0 && maxvals.is_empty();
    let single_threshold = (do_open_thr && n_th == 1).then(|| thresholds[0]);
    let use_suffix = do_open_thr && n_th > 1;
    let do_range_thr = layout.flags.contains(PlanFlags::RANGE_THRESH) && n_th > 0 && maxvals.len() == n_th;

    let process_row = |(row_idx, row_out): (usize, &mut [f64])| {
        let base = row_idx * n_core;
        let (o_row, m_row) = (&obs[base..base + n_core], &mod_arr[base..base + n_core]);
        let w_row = if !has_weights { &[][..] } else if w_is_2d { &weights[base..base + n_core] } else { weights };
        let g_row = if g_is_2d { &group_ids[base..base + n_core] } else { group_ids };
        let stride_th = n_th + 1;
        let mut suf_h = if use_suffix { vec![0.0_f64; n_buckets * stride_th] } else { Vec::new() };
        let mut suf_o = if use_suffix { vec![0.0_f64; n_buckets * stride_th] } else { Vec::new() };
        let mut suf_m = if use_suffix { vec![0.0_f64; n_buckets * stride_th] } else { Vec::new() };

        let r_row = if r_is_2d { &region_bits[base..base + n_core] } else { region_bits };
        for i in 0..n_core {
            let gid = if uniform_g { g_row[0] } else { g_row[i] };
            if gid < 0 || (gid as usize) >= n_groups {
                continue;
            }
            let mut bits = if uniform_r { r_row[0] } else { r_row[i] };
            if bits == 0 {
                continue;
            }
            let w_raw = if has_weights {
                let wv = w_row[i].to_f64();
                if wv < 0.0 || wv.is_infinite() {
                    bad_weight.store(true, Ordering::Relaxed);
                    return;
                }
                if wv.is_nan() { 0.0 } else { wv }
            } else {
                1.0
            };

            let (o, m, g_idx) = (o_row[i].to_f64(), m_row[i].to_f64(), (idx_offset + i) as f64);
            let mut obs_ok = o.is_finite();
            if obs_ok {
                if let Some(mn) = minval { obs_ok &= o >= mn; }
                if let Some(mx) = maxval { obs_ok &= o <= mx; }
            }
            let mod_ok = m.is_finite();
            if !obs_ok && !mod_ok {
                continue;
            }
            let paired = obs_ok && mod_ok;
            let usable = paired && (!has_weights || w_raw > 0.0);

            let (ko, km, kh) = if usable && use_suffix {
                let ko = thresholds.partition_point(|&t| t <= o);
                let km = thresholds.partition_point(|&t| t <= m);
                (ko, km, ko.min(km))
            } else {
                (0, 0, 0)
            };

            while bits != 0 {
                let r = bits.trailing_zeros() as usize;
                if r < n_regions {
                    let bkt = (gid as usize) * n_regions + r;
                    let s = &mut row_out[bkt * layout.total_slots..(bkt + 1) * layout.total_slots];
                    if obs_ok {
                        s[0] += 1.0;
                        if do_circ {
                            s[layout.circ_off + 4] += o.to_radians();
                        }
                        if do_ext && (s[layout.ext_off + 5] < 0.0 || o > s[layout.ext_off + 4]) {
                            s[layout.ext_off + 4] = o;
                            s[layout.ext_off + 5] = g_idx;
                        }
                    }
                    if mod_ok {
                        s[1] += 1.0;
                        s[2] += m;
                        if do_circ {
                            s[layout.circ_off + 5] += m.to_radians();
                        }
                        if do_ext && (s[layout.ext_off + 7] < 0.0 || m > s[layout.ext_off + 6]) {
                            s[layout.ext_off + 6] = m;
                            s[layout.ext_off + 7] = g_idx;
                        }
                    }
                    if paired {
                        s[3] += 1.0;
                        s[4] += if has_weights { w_raw } else { 1.0 };
                    }
                    if usable {
                        let w = if has_weights { w_raw } else { 1.0 };
                        if counts_only {
                            s[5] += 1.0;
                        } else {
                            update_usable_sample(s, &layout, o, m, w, has_weights, pc_tol);
                        }
                        let cw = if weight_contingency { w } else { 1.0 };
                        if let Some(threshold) = single_threshold {
                            let oe = o >= threshold;
                            let me = m >= threshold;
                            let off = layout.thr_off;
                            if oe && me { s[off] += cw; }
                            if oe { s[off + 1] += cw; }
                            if me { s[off + 2] += cw; }
                        } else if use_suffix {
                            let b = bkt * stride_th;
                            suf_o[b + ko] += cw;
                            suf_m[b + km] += cw;
                            suf_h[b + kh] += cw;
                        } else if do_range_thr {
                            for t in 0..n_th {
                                let (oe, me) = (
                                    o >= thresholds[t] && o < maxvals[t],
                                    m >= thresholds[t] && m < maxvals[t],
                                );
                                let off = layout.thr_off + 3 * t;
                                if oe && me { s[off] += cw; }
                                if oe { s[off + 1] += cw; }
                                if me { s[off + 2] += cw; }
                            }
                        }
                    }
                }
                bits &= bits - 1;
            }
        }
        if !has_weights && !counts_only {
            for s in row_out.chunks_exact_mut(layout.total_slots) {
                s[5] = s[6];
                s.copy_within(7..12, 13);
            }
        }
        if use_suffix {
            for bkt in 0..n_buckets {
                let s = &mut row_out[bkt * layout.total_slots..(bkt + 1) * layout.total_slots];
                let b = bkt * stride_th;
                let (mut ah, mut ao, mut am) = (suf_h[b + n_th], suf_o[b + n_th], suf_m[b + n_th]);
                for t in (0..n_th).rev() {
                    let off = layout.thr_off + 3 * t;
                    s[off] += ah;
                    s[off + 1] += ao;
                    s[off + 2] += am;
                    ah += suf_h[b + t];
                    ao += suf_o[b + t];
                    am += suf_m[b + t];
                }
            }
        }
    };

    if parallel && n_outer > 1 {
        out.par_chunks_mut(row_stride).enumerate().for_each(process_row);
    } else {
        out.chunks_mut(row_stride).enumerate().for_each(process_row);
    }
    if bad_weight.load(Ordering::Relaxed) {
        return Err("Weights must be finite and nonnegative where present.");
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_grouped_pass2<T: SampleFloat>(
    obs: &[T],
    mod_arr: &[T],
    weights: &[T],
    has_weights: bool,
    weight_ioa: bool,
    group_ids: &[i32],
    region_bits: &[u64],
    means: &[f64],
    minval: Option<f64>,
    maxval: Option<f64>,
    n_outer: usize,
    n_core: usize,
    n_groups: usize,
    n_regions: usize,
    p2_layout: Pass2Layout,
    parallel: bool,
) -> Vec<f64> {
    let n_buckets = n_groups * n_regions;
    if p2_layout.total_slots == 0 || n_buckets == 0 {
        return Vec::new();
    }
    let row_stride = n_buckets * p2_layout.total_slots;
    let mut out = vec![0.0_f64; n_outer * row_stride];
    let w_is_2d = has_weights && weights.len() == n_outer * n_core && n_outer > 1;
    let g_is_2d = group_ids.len() == n_outer * n_core && n_outer > 1;
    let r_is_2d = region_bits.len() == n_outer * n_core && n_outer > 1;
    let (uniform_g, uniform_r) = (group_ids.len() == 1, region_bits.len() == 1);

    let process_row = |(row_idx, row_out): (usize, &mut [f64])| {
        let base = row_idx * n_core;
        let (o_row, m_row) = (&obs[base..base + n_core], &mod_arr[base..base + n_core]);
        let w_row = if !has_weights { &[][..] } else if w_is_2d { &weights[base..base + n_core] } else { weights };
        let g_row = if g_is_2d { &group_ids[base..base + n_core] } else { group_ids };

        let r_row = if r_is_2d { &region_bits[base..base + n_core] } else { region_bits };
        for i in 0..n_core {
            let gid = if uniform_g { g_row[0] } else { g_row[i] };
            if gid < 0 || (gid as usize) >= n_groups {
                continue;
            }
            let mut bits = if uniform_r { r_row[0] } else { r_row[i] };
            if bits == 0 {
                continue;
            }
            let (o, m) = (o_row[i].to_f64(), m_row[i].to_f64());
            let mut obs_ok = o.is_finite();
            if obs_ok {
                if let Some(mn) = minval { obs_ok &= o >= mn; }
                if let Some(mx) = maxval { obs_ok &= o <= mx; }
            }
            let mod_ok = m.is_finite();
            if !obs_ok && !mod_ok {
                continue;
            }
            let w_val = if has_weights {
                let wv = w_row[i].to_f64();
                if wv.is_finite() && wv > 0.0 { wv } else { 0.0 }
            } else {
                1.0
            };
            let usable = obs_ok && mod_ok && (!has_weights || w_val > 0.0);

            while bits != 0 {
                let r = bits.trailing_zeros() as usize;
                if r < n_regions {
                    let bkt = (gid as usize) * n_regions + r;
                    let s = &mut row_out[bkt * p2_layout.total_slots..(bkt + 1) * p2_layout.total_slots];
                    let m_off = (row_idx * n_buckets + bkt) * 4;
                    let (mo_u, mo_w, mo_rad, mm_rad) = (means[m_off], means[m_off + 1], means[m_off + 2], means[m_off + 3]);

                    if p2_layout.flags.contains(Pass2Flags::WDAC_SIN) {
                        let wd = p2_layout.wdac_off;
                        let so = if obs_ok && mo_rad.is_finite() { (o.to_radians() - mo_rad).sin() } else { 0.0 };
                        let sm = if mod_ok && mm_rad.is_finite() { (m.to_radians() - mm_rad).sin() } else { 0.0 };
                        s[wd] += so * sm;
                        s[wd + 1] += so * so;
                        s[wd + 2] += sm * sm;
                    }
                    if usable {
                        let (mo_eff, w_eff) = if weight_ioa { (mo_w, w_val) } else { (mo_u, 1.0) };
                        if mo_eff.is_finite() {
                            let d_sum = (m - mo_eff).abs() + (o - mo_eff).abs();
                            if p2_layout.flags.contains(Pass2Flags::IOA_SQ) {
                                s[p2_layout.ioa_sq_off] += w_eff * d_sum * d_sum;
                            }
                            if p2_layout.flags.contains(Pass2Flags::IOA_ABS) {
                                s[p2_layout.ioa_abs_off] += w_eff * d_sum;
                            }
                            if p2_layout.flags.contains(Pass2Flags::OBS_ABS) {
                                s[p2_layout.obs_abs_off] += w_val * (o - mo_w).abs();
                            }
                            if p2_layout.flags.contains(Pass2Flags::RNSE) && mo_w.is_finite() {
                                let o_safe = if o.abs() < 1e-8 { if o < 0.0 { -1e-8 } else { 1e-8 } } else { o };
                                s[p2_layout.rnse_off] += w_val * ((o - m) / o_safe).powi(2);
                                s[p2_layout.rnse_off + 1] += w_val * ((o - mo_w) / o_safe).powi(2);
                            }
                            if p2_layout.flags.contains(Pass2Flags::CIRC_IOA) && mo_u.is_finite() {
                                s[p2_layout.circ_ioa_off] += wrap_deg_180(o - m).abs();
                                s[p2_layout.circ_ioa_off + 1] += wrap_deg_180(m - mo_u).abs() + wrap_deg_180(o - mo_u).abs();
                            }
                        }
                    }
                }
                bits &= bits - 1;
            }
        }
    };

    if parallel && n_outer > 1 {
        out.par_chunks_mut(row_stride).enumerate().for_each(process_row);
    } else {
        out.chunks_mut(row_stride).enumerate().for_each(process_row);
    }
    out
}
