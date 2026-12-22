pub mod kernels;
pub mod slots;

pub use slots::{
    accumulate_grouped_batch, accumulate_grouped_pass2, merge_state_slice, Layout, Pass2Flags,
    Pass2Layout, PlanFlags,
};

pub trait SampleFloat: Copy + Send + Sync {
    fn to_f64(self) -> f64;
}

impl SampleFloat for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl SampleFloat for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

pub fn num_rayon_threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::*;

    #[test]
    fn test_associative_merge_pebay_and_thresholds() {
        let obs = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, f32::NAN, 8.0, 10.0];
        let mod_a = vec![1.2_f32, 1.8, 3.5, 3.9, 5.5, 99.0, 7.5, 11.0];
        let weights = vec![1.0_f32, 2.0, 1.5, 0.5, 2.0, 1.0, 1.0, 3.0];
        let gids = vec![0_i32];
        let rbits = vec![0b11_u64; 8];
        let thr = vec![2.5_f64, 6.0_f64];
        let flags = PlanFlags::BASE
            | PlanFlags::EXTREMA
            | PlanFlags::REL_RATIO
            | PlanFlags::LOG
            | PlanFlags::VOL_TOL
            | PlanFlags::THRESHOLDS;
        let layout = Layout::new(flags, thr.len());

        let full = accumulate_grouped_batch(
            &obs, &mod_a, &weights, true, &gids, &rbits, &thr, &[], None, None,
            0.1, 0, false, 1, 8, 1, 2, layout, false,
        ).unwrap();

        let p1 = accumulate_grouped_batch(
            &obs[..4], &mod_a[..4], &weights[..4], true, &gids, &rbits[..4], &thr, &[], None, None,
            0.1, 0, false, 1, 4, 1, 2, layout, false,
        ).unwrap();
        let p2 = accumulate_grouped_batch(
            &obs[4..], &mod_a[4..], &weights[4..], true, &gids, &rbits[4..], &thr, &[], None, None,
            0.1, 4, false, 1, 4, 1, 2, layout, false,
        ).unwrap();

        let mut merged = vec![0.0_f64; 2 * layout.total_slots];
        layout.init_buffer(&mut merged);
        for r in 0..2 {
            let sl = r * layout.total_slots..(r + 1) * layout.total_slots;
            merge_state_slice(&mut merged[sl.clone()], &p1[sl.clone()], &layout);
            merge_state_slice(&mut merged[sl.clone()], &p2[sl], &layout);
        }
        for i in 0..full.len() {
            assert!((full[i] - merged[i]).abs() < 1e-11, "slot {} mismatch", i);
        }
    }

    #[test]
    fn test_spatial_distributions_ensemble_bootstrap() {
        let obs = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0];
        let mod_a = vec![1.5_f64, 2.5, 3.5, 4.5, 5.5];
        assert!((kendall_tau_batch(&obs, &mod_a, 1, 5, false)[0] - 1.0).abs() < 1e-12);
        assert!((spearman_batch(&obs, &mod_a, 1, 5, false)[0] - 1.0).abs() < 1e-12);
        assert!((cdf_distance_1d_batch(&obs, &mod_a, false, 1, 5, false)[0] - 0.5).abs() < 1e-12);

        let ens = vec![1.0_f64, 2.0, 3.0, 2.0, 3.0, 4.0];
        let crps = crps_batch(&ens, &[2.0, 3.0], false, 2, 3, false);
        assert!((crps[0] - 2.0 / 9.0).abs() < 1e-12);

        let fss = fss_multiscale_2d(&[1.0_f32; 25], &[1.0_f32; 25], &[true; 5], &[true; 5], &[3], &[0.5], 1.0, true, 1, 5, 5, 0, 0, false);
        assert_eq!(fss[0], 9.0);
        assert_eq!(fss[1], 0.0);
    }
}
