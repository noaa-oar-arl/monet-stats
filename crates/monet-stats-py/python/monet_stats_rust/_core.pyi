from typing import Optional

import numpy as np
from numpy.typing import NDArray

def rayon_threads() -> int: ...
def ddsketch_num_slots() -> int: ...
def get_bootstrap_metric_code(name: str) -> Optional[int]: ...
def accumulate_grouped_f32(
    obs: NDArray[np.float32],
    mod_arr: NDArray[np.float32],
    weights: NDArray[np.float32],
    has_weights: bool,
    group_ids: NDArray[np.int32],
    region_bits: NDArray[np.uint64],
    thresholds: NDArray[np.float64],
    maxvals: NDArray[np.float64],
    flags_bits: int,
    n_groups: int,
    n_regions: int,
    parallel: bool,
    minval: Optional[float] = None,
    maxval: Optional[float] = None,
    pc_tol: float = 0.1,
    idx_offset: int = 0,
    weight_contingency: bool = False,
) -> NDArray[np.float64]: ...
def accumulate_grouped_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    weights: NDArray[np.float64],
    has_weights: bool,
    group_ids: NDArray[np.int32],
    region_bits: NDArray[np.uint64],
    thresholds: NDArray[np.float64],
    maxvals: NDArray[np.float64],
    flags_bits: int,
    n_groups: int,
    n_regions: int,
    parallel: bool,
    minval: Optional[float] = None,
    maxval: Optional[float] = None,
    pc_tol: float = 0.1,
    idx_offset: int = 0,
    weight_contingency: bool = False,
) -> NDArray[np.float64]: ...
def accumulate_pass2_f32(
    obs: NDArray[np.float32],
    mod_arr: NDArray[np.float32],
    weights: NDArray[np.float32],
    has_weights: bool,
    weight_ioa: bool,
    group_ids: NDArray[np.int32],
    region_bits: NDArray[np.uint64],
    means: NDArray[np.float64],
    p2_flags_bits: int,
    n_groups: int,
    n_regions: int,
    parallel: bool,
    minval: Optional[float] = None,
    maxval: Optional[float] = None,
) -> NDArray[np.float64]: ...
def accumulate_pass2_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    weights: NDArray[np.float64],
    has_weights: bool,
    weight_ioa: bool,
    group_ids: NDArray[np.int32],
    region_bits: NDArray[np.uint64],
    means: NDArray[np.float64],
    p2_flags_bits: int,
    n_groups: int,
    n_regions: int,
    parallel: bool,
    minval: Optional[float] = None,
    maxval: Optional[float] = None,
) -> NDArray[np.float64]: ...
def merge_states(
    states: NDArray[np.float64],
    flags_bits: int,
    n_thresholds: int,
) -> NDArray[np.float64]: ...
def fss_multiscale_f32(
    obs: NDArray[np.float32],
    mod_arr: NDArray[np.float32],
    y_in_domain: NDArray[np.bool_],
    x_in_domain: NDArray[np.bool_],
    windows: NDArray[np.uintp],
    thresholds: NDArray[np.float64],
    min_coverage: float,
    require_full_window: bool,
    pad_y: int,
    pad_x: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def fss_multiscale_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    y_in_domain: NDArray[np.bool_],
    x_in_domain: NDArray[np.bool_],
    windows: NDArray[np.uintp],
    thresholds: NDArray[np.float64],
    min_coverage: float,
    require_full_window: bool,
    pad_y: int,
    pad_x: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def storm_centers_f64(
    data: NDArray[np.float64],
    window_size: int,
    is_min: bool,
    pad_y: int,
    pad_x: int,
    parallel: bool,
    threshold: Optional[float] = None,
) -> NDArray[np.bool_]: ...
def sal_2d_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    parallel: bool,
    threshold: Optional[float] = None,
) -> NDArray[np.float64]: ...
def range_partials_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    paired_range: bool,
) -> NDArray[np.float64]: ...
def hist1d_f64(
    data: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    bins: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def hist2d_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    lo_o: NDArray[np.float64],
    hi_o: NDArray[np.float64],
    lo_m: NDArray[np.float64],
    hi_m: NDArray[np.float64],
    bins: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def reliability_bins_f64(
    obs: NDArray[np.float64],
    prob: NDArray[np.float64],
    thr: float,
    n_bins: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def cdf_distance_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    energy: bool,
    parallel: bool,
) -> NDArray[np.float64]: ...
def sinkhorn_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    epsilon: float,
    max_iter: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def ddsketch_map_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    mode: int,
    parallel: bool,
) -> NDArray[np.float64]: ...
def ddsketch_quantiles(
    sketches: NDArray[np.float64],
    qs: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def spearman_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    parallel: bool,
) -> NDArray[np.float64]: ...
def kendall_tau_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    parallel: bool,
) -> NDArray[np.float64]: ...
def crps_f64(
    ens: NDArray[np.float64],
    obs: NDArray[np.float64],
    fair: bool,
    parallel: bool,
) -> NDArray[np.float64]: ...
def ensemble_moments_f64(
    ens: NDArray[np.float64],
    require_all_finite: bool,
    parallel: bool,
) -> NDArray[np.float64]: ...
def rank_histogram_f64(
    ens: NDArray[np.float64],
    obs: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def paired_block_bootstrap_f64(
    obs: NDArray[np.float64],
    fcst: NDArray[np.float64],
    ctrl: NDArray[np.float64],
    metric_code: int,
    n_boot: int,
    block_size: int,
    confidence_level: float,
    starts: NDArray[np.int64],
    min_pairs: int,
    parallel: bool,
    target: Optional[float] = None,
) -> NDArray[np.float64]: ...
def dtw_f64(
    obs: NDArray[np.float64],
    mod_arr: NDArray[np.float64],
    parallel: bool,
) -> NDArray[np.float64]: ...
def haversine_f64(
    lat1: NDArray[np.float64],
    lon1: NDArray[np.float64],
    lat2: NDArray[np.float64],
    lon2: NDArray[np.float64],
    radius: float,
) -> NDArray[np.float64]: ...
def bearing_f64(
    lat1: NDArray[np.float64],
    lon1: NDArray[np.float64],
    lat2: NDArray[np.float64],
    lon2: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def convolve1d_nan_f64(
    data: NDArray[np.float64],
    kernel: NDArray[np.float64],
    parallel: bool,
) -> NDArray[np.float64]: ...
def detrend_linear_f64(
    data: NDArray[np.float64],
    parallel: bool,
) -> NDArray[np.float64]: ...
def binding_version() -> int: ...
