"""Tests for error metrics."""

import numpy as np
import pytest
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st

from monet_stats.error_metrics import (
    COE,
    CORR_INDEX,
    CRMSE,
    LOG_ERROR,
    MAE,
    MAPE,
    MASE,
    MB,
    MNB,
    MNE,
    MO,
    MP,
    NMSE,
    NO,
    NOP,
    NP,
    NRMSE,
    NSC,
    RM,
    RMSE,
    RMSPE,
    STDO,
    STDP,
    VOLUMETRIC_ERROR,
    WDMB,
    IOA_m,
    MAE_m,
    MAE_norm,
    MAPE_mod,
    MAPEm,
    MASE_mod,
    MASEm,
    MdnB,
    MdnNB,
    MdnNE,
    MdnO,
    MdnP,
    MedAE,
    MedAE_m,
    NMdnGE,
    NSE_alpha,
    NSE_beta,
    RMdn,
    RMSE_m,
    RMSE_norm,
    WDMB_m,
    WDMdnB,
    bias_fraction,
    sMAPE,
    sMAPEm,
)

from .test_utils import TestDataGenerator


class TestErrorMetrics:
    """Test suite for error metrics."""

    def setup_method(self):
        """Set up test fixtures."""
        self.data_gen = TestDataGenerator()

        # Perfect agreement case
        self.obs_perfect = np.array([1, 2, 3, 4, 5])
        self.mod_perfect = np.array([1, 2, 3, 4, 5])

        # Small systematic bias
        self.obs_biased = np.array([1, 2, 3, 4, 5])
        self.mod_biased = np.array([1.1, 2.1, 3.1, 4.1, 5.1])  # 0.1 bias

        # Random errors
        np.random.seed(42)
        self.obs_random = np.random.normal(0, 1, 50)
        self.mod_random = self.obs_random + np.random.normal(0, 0.2, 50)  # Small noise

    def test_mae_perfect_agreement(self):
        """Test Mean Absolute Error with perfect agreement."""
        result = MAE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MAE=0.0, got {result}"

    def test_mae_positive_values(self):
        """Test that MAE is always positive."""
        result = MAE(self.obs_random, self.mod_random)
        assert result >= 0, f"MAE should be non-negative, got {result}"

    def test_mb_perfect_agreement(self):
        """Test Mean Bias with perfect agreement."""
        result = MB(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MB=0.0, got {result}"

    def test_mb_systematic_bias(self):
        """Test Mean Bias with systematic bias."""
        result = MB(self.obs_biased, self.mod_biased)
        expected = 0.1  # Mean bias should be 0.1 (mod - obs = 0.1 for each element)
        assert abs(result - expected) < 1e-10, f"Expected MB={expected}, got {result}"

    def test_rm_perfect_agreement(self):
        """Test RM (Root Mean) with perfect agreement."""
        result = RM(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give RM=0.0, got {result}"

    def test_rmdn_perfect_agreement(self):
        """Test Root Median with perfect agreement."""
        result = RMdn(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give RMdn=0.0, got {result}"

    def test_stdo_perfect_agreement(self):
        """Test STDO with perfect agreement."""
        result = STDO(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give STDO=0.0, got {result}"

    def test_stdp_perfect_agreement(self):
        """Test STDP with perfect agreement."""
        result = STDP(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give STDP=0.0, got {result}"

    def test_nrmse_perfect_agreement(self):
        """Test Normalized RMSE with perfect agreement."""
        result = NRMSE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give NRMSE=0.0, got {result}"

    def test_wdmb_perfect_agreement(self):
        """Test Wind Direction Mean Bias with perfect agreement."""
        result = WDMB(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give WDMB=0.0, got {result}"

    def test_wdmb_m_perfect_agreement(self):
        """Test Wind Direction Mean Bias modified with perfect agreement."""
        result = WDMB_m(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give WDMB_m=0.0, got {result}"

    def test_mdnb_perfect_agreement(self):
        """Test Median Bias with perfect agreement."""
        result = MdnB(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MdnB=0.0, got {result}"

    def test_medae_perfect_agreement(self):
        """Test Median Absolute Error with perfect agreement."""
        result = MedAE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MedAE=0.0, got {result}"

    def test_rmse_m_perfect_agreement(self):
        """Test RMSE modified with perfect agreement."""
        result = RMSE_m(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give RMSE_m=0.0, got {result}"

    def test_ioa_m_perfect_agreement(self):
        """Test IOA modified with perfect agreement."""
        result = IOA_m(self.obs_perfect, self.mod_perfect)
        assert abs(result - 1.0) < 1e-10, f"Perfect agreement should give IOA_m=1.0, got {result}"

    def test_mne_perfect_agreement(self):
        """Test Mean Normalized Error with perfect agreement."""
        result = MNE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MNE=0.0, got {result}"

    def test_mnb_perfect_agreement(self):
        """Test Mean Normalized Bias with perfect agreement."""
        result = MNB(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MNB=0.0, got {result}"

    def test_mo_perfect_agreement(self):
        """Test Mean Observed with perfect agreement."""
        result = MO(self.obs_perfect, self.mod_perfect)
        expected = np.mean(np.abs(self.obs_perfect - self.mod_perfect))
        assert abs(result - expected) < 1e-10, f"MO should match expected value, got {result}"

    def test_nop_perfect_agreement(self):
        """Test Number of Pairs with perfect agreement."""
        result = NOP(self.obs_perfect, self.mod_perfect)
        expected = len(self.obs_perfect)  # Should return length of arrays
        assert result == expected, f"NOP should return array length, got {result}"

    def test_np_perfect_agreement(self):
        """Test Number of Pairs (alternative) with perfect agreement."""
        result = NP(self.obs_perfect, self.mod_perfect)
        expected = len(self.obs_perfect)  # Should return length of arrays
        assert result == expected, f"NP should return array length, got {result}"

    def test_mdnne_perfect_agreement(self):
        """Test Median Normalized Error with perfect agreement."""
        result = MdnNE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MdnNE=0.0, got {result}"

    def test_mdno_perfect_agreement(self):
        """Test Median Observed with perfect agreement."""
        result = MdnO(self.obs_perfect, self.mod_perfect)
        expected = np.median(np.abs(self.obs_perfect - self.mod_perfect))
        assert abs(result - expected) < 1e-10, f"MdnO should match expected value, got {result}"

    def test_mdnp_perfect_agreement(self):
        """Test Median Predicted with perfect agreement."""
        result = MdnP(self.obs_perfect, self.mod_perfect)
        expected = np.median(np.abs(self.obs_perfect - self.mod_perfect))
        assert abs(result - expected) < 1e-10, f"MdnP should match expected value, got {result}"

    def test_mdnnb_perfect_agreement(self):
        """Test Median Normalized Bias with perfect agreement."""
        result = MdnNB(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MdnNB=0.0, got {result}"

    def test_nmdnge_perfect_agreement(self):
        """Test Normalized Median GE with perfect agreement."""
        result = NMdnGE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give NMdnGE=0.0, got {result}"

    @pytest.mark.parametrize(
        "metric_func",
        [MAE, MB, MedAE, MNE, MNB, MdnB, MdnNE, MdnO, MdnP, MdnNB, NMdnGE],
    )
    def test_error_metrics_output_type(self, metric_func):
        """Test that error metrics return appropriate values."""
        result = metric_func(self.obs_random, self.mod_random)
        assert isinstance(result, (float, np.floating, int, np.integer)), (
            f"{metric_func.__name__} should return a numeric value, got {type(result)}"
        )

    def test_edge_case_single_element(self):
        """Test behavior with single element arrays."""
        result = MAE(np.array([1.0]), np.array([1.0]))

        assert result == 0.0, "Single perfect match should give MAE=0.0"

        result = MB(np.array([1.0]), np.array([2.0]))
        assert result == 1.0, "Single element difference should give MB=1.0"

    def test_edge_case_all_zeros(self):
        """Test behavior with all zero arrays."""
        obs_zeros = np.zeros(10)
        mod_zeros = np.zeros(10)

        result = MAE(obs_zeros, mod_zeros)
        assert abs(result - 0.0) < 1e-10, f"Identical zeros should give MAE=0.0, got {result}"

        result = MB(obs_zeros, mod_zeros)
        assert abs(result - 0.0) < 1e-10, f"Identical zeros should give MB=0.0, got {result}"

    def test_edge_case_all_ones(self):
        """Test behavior with all one arrays."""
        obs_ones = np.ones(10)
        mod_ones = np.ones(10)

        result = MAE(obs_ones, mod_ones)
        assert abs(result - 0.0) < 1e-10, f"Identical arrays should give MAE=0.0, got {result}"

    @pytest.mark.unit
    def test_error_metrics_mathematical_correctness(self):
        """Test mathematical correctness of error metrics."""
        # Create data with known properties
        obs = np.array([1, 2, 3, 4, 5])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])  # 0.1 bias

        # MAE should be 0.1 for this data (absolute error of 0.1 for each element)
        mae_result = MAE(obs, mod)
        assert abs(mae_result - 0.1) < 1e-10, f"Expected MAE=0.1, got {mae_result}"

        # MB should be 0.1 for this data (mod - obs = 0.1 for each element)
        mb_result = MB(obs, mod)
        assert abs(mb_result - 0.1) < 1e-10, f"Expected MB=0.1, got {mb_result}"

    @pytest.mark.slow
    def test_error_metrics_performance(self):
        """Test performance with large datasets."""
        # Generate large test dataset
        large_obs = np.random.normal(0, 1, 10000)
        large_mod = large_obs + np.random.normal(0, 0.1, 10000)  # Small noise

        import time

        start_time = time.time()
        result = MAE(large_obs, large_mod)
        end_time = time.time()

        # Should complete quickly (adjust threshold as needed)
        assert end_time - start_time < 1.0, "MAE should complete in under 1 second"
        assert isinstance(result, (float, np.floating)), "Should return a float"

    def test_nse_alpha_beta(self):
        """Test NSE alpha and beta metrics."""
        result_alpha = NSE_alpha(self.obs_perfect, self.mod_perfect)
        result_beta = NSE_beta(self.obs_perfect, self.mod_perfect)

        # With perfect agreement, both should be close to 1
        assert abs(result_alpha - 1.0) < 1e-10, f"Perfect agreement should give NSE_alpha=1.0, got {result_alpha}"
        assert abs(result_beta - 1.0) < 1e-10, f"Perfect agreement should give NSE_beta=1.0, got {result_beta}"

    def test_mae_m_modified(self):
        """Test MAE modified metric."""
        result = MAE_m(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MAE_m=0.0, got {result}"

    def test_wdmdnb_perfect_agreement(self):
        """Test Wind Direction Median Bias with perfect agreement."""
        result = WDMdnB(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give WDMdnB=0.0, got {result}"

    # Tests for missing error metric functions
    def test_mape_mod_perfect_agreement(self):
        """Test Modified MAPE with perfect agreement."""
        result = MAPE_mod(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MAPE_mod=0.0, got {result}"

    def test_mase_mod_perfect_agreement(self):
        """Test Modified MASE with perfect agreement."""
        result = MASE_mod(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MASE_mod=0.0, got {result}"

    def test_rmse_norm_perfect_agreement(self):
        """Test Normalized RMSE with perfect agreement."""
        result = RMSE_norm(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give RMSE_norm=0.0, got {result}"

    def test_mae_norm_perfect_agreement(self):
        """Test Normalized MAE with perfect agreement."""
        result = MAE_norm(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give MAE_norm=0.0, got {result}"

    def test_bias_fraction_perfect_agreement(self):
        """Test Bias Fraction with perfect agreement."""
        result = bias_fraction(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give bias_fraction=0.0, got {result}"

    def test_nmse_perfect_agreement(self):
        """Test Normalized MSE with perfect agreement."""
        result = NMSE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give NMSE=0.0, got {result}"

    def test_log_error_perfect_agreement(self):
        """Test Log Error with perfect agreement."""
        # Use positive values to avoid log of zero/negative
        obs_pos = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod_pos = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = LOG_ERROR(obs_pos, mod_pos)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give LOG_ERROR=0.0, got {result}"

    def test_coe_perfect_agreement(self):
        """Test Center of Mass Error with perfect agreement."""
        result = COE(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give COE=0.0, got {result}"

    def test_volumetric_error_perfect_agreement(self):
        """Test Volumetric Error with perfect agreement."""
        result = VOLUMETRIC_ERROR(self.obs_perfect, self.mod_perfect)
        assert abs(result - 0.0) < 1e-10, f"Perfect agreement should give VOLUMETRIC_ERROR=0.0, got {result}"

    def test_corr_index_perfect_agreement(self):
        """Test Correlation Index with perfect agreement."""
        result = CORR_INDEX(self.obs_perfect, self.mod_perfect)
        # Convert to float for comparison
        result_float = np.asarray(result).item() if hasattr(result, "item") else float(result)
        assert abs(result_float - 1.0) < 1e-10, f"Perfect agreement should give CORR_INDEX=1.0, got {result_float}"

    @pytest.mark.parametrize(
        "metric_func,expected_value",
        [
            (MAPE_mod, 0.0),
            (MASE_mod, 0.0),
            (RMSE_norm, 0.0),
            (MAE_norm, 0.0),
            (bias_fraction, 0.0),
            (NMSE, 0.0),
            (VOLUMETRIC_ERROR, 0.0),
        ],
    )
    def test_missing_error_functions_perfect_agreement(self, metric_func, expected_value):
        """Test perfect agreement for all missing error metric functions."""
        result = metric_func(self.obs_perfect, self.mod_perfect)
        assert abs(result - expected_value) < 1e-10, (
            f"{metric_func.__name__} should give {expected_value} for perfect agreement, got {result}"
        )

    def test_mathematical_correctness_mape_mod(self):
        """Test mathematical correctness of MAPE_mod."""
        obs = np.array([1, 2, 3])
        mod = np.array([2, 2, 4])
        result = MAPE_mod(obs, mod)
        # Manual calculation with epsilon handling
        # Should be close to regular MAPE for non-zero values
        expected = np.mean(np.abs((mod - obs) / obs)) * 100
        assert abs(result - expected) < 1e-10, f"MAPE_mod should match expected calculation, got {result}"

    def test_mathematical_correctness_nmse(self):
        """Test mathematical correctness of NMSE."""
        obs = np.array([1, 2, 3, 4])
        mod = np.array([2, 2, 2, 2])
        result = NMSE(obs, mod)
        # Manual calculation: mse = ((1-2)^2 + (2-2)^2 + (3-2)^2 + (4-2)^2)/4 = (1+0+1+4)/4 = 1.5
        # obs_var = var([1,2,3,4]) = 1.25
        # NMSE = 1.5 / 1.25 = 1.2
        mse = np.mean((mod - obs) ** 2)
        obs_var = np.var(obs)
        expected = mse / obs_var
        assert abs(result - expected) < 1e-10, f"NMSE should be {expected}, got {result}"

    def test_edge_cases_error_metrics(self):
        """Test edge cases for error metrics."""
        # Test with zeros for MAPE_mod (should handle division by zero)
        zeros = np.zeros(5)
        result_mape = MAPE_mod(zeros, zeros)
        assert np.isfinite(result_mape), "MAPE_mod should handle zeros"

        # Test with constants for NMSE
        constants = np.ones(5) * 3
        result_nmse = NMSE(constants, constants)
        assert abs(result_nmse - 0.0) < 1e-10, "NMSE should handle constants"

        # Test with single element
        single_obs = np.array([5.0])
        single_mod = np.array([5.0])
        result_volumetric = VOLUMETRIC_ERROR(single_obs, single_mod)
        assert abs(result_volumetric - 0.0) < 1e-10, "VOLUMETRIC_ERROR should handle single elements"

    def test_error_handling_error_metrics(self):
        """Test error handling for error metrics."""
        # Test with mismatched dimensions
        obs_short = np.array([1, 2])
        mod_long = np.array([1, 2, 3, 4])

        with pytest.raises((ValueError, IndexError)):
            MAPE_mod(obs_short, mod_long)

        # Test with negative values for LOG_ERROR
        obs_neg = np.array([-1, -2, -3])
        mod_neg = np.array([-1, -2, -3])

        # LOG_ERROR should handle negative values with epsilon
        result = LOG_ERROR(obs_neg, mod_neg)
        assert np.isfinite(result), "LOG_ERROR should handle negative values"

    @pytest.mark.unit
    def test_error_metrics_mathematical_properties(self):
        """Test mathematical properties of error metrics."""
        # Test that normalized metrics are scale-independent
        obs1 = np.array([1, 2, 3])
        mod1 = np.array([2, 3, 4])
        obs2 = np.array([10, 20, 30])  # Scaled by 10
        mod2 = np.array([20, 30, 40])  # Scaled by 10

        norm1 = RMSE_norm(obs1, mod1)
        norm2 = RMSE_norm(obs2, mod2)
        assert abs(norm1 - norm2) < 1e-10, "RMSE_norm should be scale-independent"

        # Test that bias_fraction is between 0 and 1
        obs = np.array([1, 2, 3, 4])
        mod = np.array([1.5, 2.5, 3.5, 4.5])
        bf = bias_fraction(obs, mod)
        assert 0.0 <= bf <= 1.0, f"Bias fraction should be in [0,1], got {bf}"

    @given(
        st.lists(
            st.floats(min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=50,
        ),
        st.lists(
            st.floats(min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=50,
        ),
    )
    def test_property_based_mape_mod(self, obs_list, mod_list):
        """Property-based test for MAPE_mod function."""
        obs = np.array(obs_list)
        mod = np.array(mod_list)

        # Skip if arrays have different lengths
        if len(obs) != len(mod):
            return

        result = MAPE_mod(obs, mod)

        # MAPE should be >= 0
        assert result >= 0.0, f"MAPE_mod should be >= 0.0, got {result}"

        # MAPE should be finite
        assert np.isfinite(result), f"MAPE_mod should be finite, got {result}"

    @given(
        st.lists(
            st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=50,
        ),
        st.lists(
            st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=50,
        ),
    )
    def test_property_based_nmse(self, obs_list, mod_list):
        """Property-based test for NMSE function."""
        obs = np.array(obs_list)
        mod = np.array(mod_list)

        # Skip if arrays have different lengths
        if len(obs) != len(mod):
            return

        result = NMSE(obs, mod)
        if np.isnan(result):
            return

        # NMSE should be >= 0
        assert result >= 0.0, f"NMSE should be >= 0.0, got {result}"

        # NMSE should be finite
        assert np.isfinite(result), f"NMSE should be finite, got {result}"

    @given(
        st.lists(
            st.floats(min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=50,
        ),
        st.lists(
            st.floats(min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=50,
        ),
    )
    def test_property_based_volumetric_error(self, obs_list, mod_list):
        """Property-based test for VOLUMETRIC_ERROR function."""
        obs = np.array(obs_list)
        mod = np.array(mod_list)

        # Skip if arrays have different lengths
        if len(obs) != len(mod):
            return

        result = VOLUMETRIC_ERROR(obs, mod)

        # Volumetric error should be >= 0
        assert result >= 0.0, f"VOLUMETRIC_ERROR should be >= 0.0, got {result}"

        # Volumetric error should be finite
        assert np.isfinite(result), f"VOLUMETRIC_ERROR should be finite, got {result}"

    def test_xarray_compatibility_error_metrics(self):
        """Test xarray compatibility for missing error metric functions."""
        obs_xr = xr.DataArray([1, 2, 3, 4, 5], dims=["time"])
        mod_xr = xr.DataArray([1.1, 2.1, 3.1, 4.1, 5.1], dims=["time"])

        # Test MAPE_mod with xarray
        result_mape = MAPE_mod(obs_xr, mod_xr)
        assert isinstance(result_mape, xr.DataArray), "MAPE_mod should return xarray.DataArray"
        assert np.isfinite(result_mape), "MAPE_mod should return finite value"

        # Test NMSE with xarray
        result_nmse = NMSE(obs_xr, mod_xr)
        assert isinstance(result_nmse, xr.DataArray), "NMSE should return xarray.DataArray"
        assert np.isfinite(result_nmse), "NMSE should return finite value"

        # Test VOLUMETRIC_ERROR with xarray
        result_vol = VOLUMETRIC_ERROR(obs_xr, mod_xr)
        assert isinstance(result_vol, xr.DataArray), "VOLUMETRIC_ERROR should return xarray.DataArray"
        assert np.isfinite(result_vol), "VOLUMETRIC_ERROR should return finite value"


class TestErrorMetricsXarray:
    """Test suite for error metrics with xarray inputs."""

    def setup_method(self):
        """Set up test fixtures."""
        self.obs_xr = xr.DataArray([1, 2, 3, 4, 5], dims=["time"])
        self.mod_xr = xr.DataArray([1.1, 2.1, 3.1, 4.1, 5.1], dims=["time"])

    def test_MAE_xarray(self):
        """Test MAE with xarray inputs."""
        result = MAE(self.obs_xr, self.mod_xr)
        assert isinstance(result, xr.DataArray)
        assert np.isclose(result, 0.1)

    def test_RMSE_xarray(self):
        """Test RMSE with xarray inputs."""
        result = RMSE(self.obs_xr, self.mod_xr)
        assert isinstance(result, xr.DataArray)
        assert np.isclose(result, 0.1)

    def test_MB_xarray(self):
        """Test MB with xarray inputs."""
        result = MB(self.obs_xr, self.mod_xr)
        assert isinstance(result, xr.DataArray)
        assert np.isclose(result, 0.1)

    def test_MNB_xarray(self):
        """Test MNB with xarray inputs."""
        result = MNB(self.obs_xr, self.mod_xr)
        assert isinstance(result, xr.DataArray)
        assert np.isclose(result, 4.56666667)

    def test_MNE_xarray(self):
        """Test MNE with xarray inputs."""
        result = MNE(self.obs_xr, self.mod_xr)
        assert isinstance(result, xr.DataArray)
        assert np.isclose(result, 4.56666667)


def test_vector_rmse_is_rotation_invariant():
    from monet_stats import vector_rmse

    observed = xr.DataArray([[0.0, 0.0], [1.0, 1.0]], dims=("case", "component"))
    errors = xr.DataArray([[3.0, 4.0], [0.0, 0.0]], dims=observed.dims)
    predicted = observed + errors
    rotated = xr.concat([-errors.isel(component=1), errors.isel(component=0)], dim="component")
    assert vector_rmse(observed, predicted, dim="case").item() == pytest.approx(5 / np.sqrt(2))
    assert vector_rmse(xr.zeros_like(rotated), rotated, dim="case").item() == pytest.approx(5 / np.sqrt(2))


# Error metrics additional

#!/usr/bin/env python3


class TestBasicErrorMetrics:
    """Test basic error metrics functions."""

    def test_stdo_basic(self):
        """Test STDO with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = STDO(obs, mod)
        expected = np.std(obs - mod)
        assert np.isclose(result, expected)

    def test_stdp_basic(self):
        """Test STDP with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = STDP(obs, mod)
        expected = np.std(mod - obs)
        assert np.isclose(result, expected)

    def test_mnb_basic(self):
        """Test MNB with basic numpy arrays."""
        obs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        mod = np.array([11.0, 22.0, 28.0, 43.0, 55.0])
        result = MNB(obs, mod)
        expected = np.ma.masked_invalid((mod - obs) / obs).mean() * 100.0
        assert np.isclose(result, expected)

    def test_mne_basic(self):
        """Test MNE with basic numpy arrays."""
        obs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        mod = np.array([11.0, 22.0, 28.0, 43.0, 55.0])
        result = MNE(obs, mod)
        expected = np.ma.masked_invalid(np.ma.abs(mod - obs) / obs).mean() * 100.0
        assert np.isclose(result, expected)


class TestMedianErrorMetrics:
    """Test median-based error metrics functions."""

    def test_mdnb_basic(self):
        """Test MdnNB with basic numpy arrays."""
        obs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        mod = np.array([11.0, 22.0, 28.0, 43.0, 55.0])
        result = MdnNB(obs, mod)
        expected = np.ma.median(np.ma.masked_invalid((mod - obs) / obs), axis=None) * 100.0

        assert np.isclose(result, expected)

    def test_mdne_basic(self):
        """Test MdnNE with basic numpy arrays."""
        obs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        mod = np.array([11.0, 22.0, 28.0, 43.0, 55.0])
        result = MdnNE(obs, mod)
        expected = np.ma.median(np.ma.masked_invalid(np.ma.abs(mod - obs) / obs), axis=None) * 100.0
        assert np.isclose(result, expected)

    def test_nmdnge_basic(self):
        """Test NMdnGE with basic numpy arrays."""
        obs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        mod = np.array([11.0, 22.0, 28.0, 43.0, 55.0])
        result = NMdnGE(obs, mod)
        expected = (
            np.ma.masked_invalid(np.ma.median(np.ma.abs(mod - obs), axis=None) / np.ma.mean(obs, axis=None)) * 100.0
        )
        assert np.isclose(result, expected)


class TestCountMetrics:
    """Test observation/prediction count metrics."""

    def test_no_basic(self):
        """Test NO with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = NO(obs, mod)
        assert result == 5

    def test_nop_basic(self):
        """Test NOP with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = NOP(obs, mod)
        assert result == 5

    def test_np_basic(self):
        """Test NP with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = NP(obs, mod)
        assert result == 5


class TestMeanMedianErrorMetrics:
    """Test mean and median error metrics."""

    def test_mo_basic(self):
        """Test MO with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = MO(obs, mod)
        expected = np.mean(mod - obs)  # MO computes mod - obs
        assert np.isclose(result, expected)

    def test_mp_basic(self):
        """Test MP with basic numpy arrays."""
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = MP(obs, mod)
        expected = np.mean(mod)
        assert np.isclose(result, expected)

    def test_mdno_basic(self):
        """Test MdnO with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = MdnO(obs, mod)
        expected = np.median(mod - obs)  # MdnO computes mod - obs
        assert np.isclose(result, expected)

    def test_mdnp_basic(self):
        """Test MdnP with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = MdnP(obs, mod)
        expected = np.median(mod - obs)
        assert np.isclose(result, expected)


class TestRootErrorMetrics:
    """Test root error metrics."""

    def test_rm_basic(self):
        """Test RM with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = RM(obs, mod)
        expected = np.sqrt(np.mean((obs - mod) ** 2))
        assert np.isclose(result, expected)

    def test_rmdn_basic(self):
        """Test RMdn with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = RMdn(obs, mod)
        expected = np.sqrt(np.median((obs - mod) ** 2))
        assert np.isclose(result, expected)


class TestBiasMetrics:
    """Test bias metrics."""

    def test_mb_basic(self):
        """Test MB with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = MB(obs, mod)
        expected = np.ma.mean(mod - obs)  # MB computes mod - obs
        assert np.isclose(result, expected)

    def test_mdnb_basic(self):
        """Test MdnB with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result = MdnB(obs, mod)
        expected = np.ma.median(mod - obs)  # MdnB computes mod - obs
        assert np.isclose(result, expected)


class TestWindDirectionMetrics:
    """Test wind direction metrics."""

    def test_wdmb_m_basic(self):
        """Test WDMB_m with basic numpy arrays."""
        obs = np.array([0.0, 90.0, 180.0, 270.0, 360.0])
        mod = np.array([10.0, 100.0, 190.0, 280.0, 370.0])
        result = WDMB_m(obs, mod)
        assert isinstance(result, (float, np.floating))
        assert not np.isnan(result)

    def test_wdmb_basic(self):
        """Test WDMB with basic numpy arrays."""
        obs = np.array([0.0, 90.0, 180.0, 270.0, 360.0])
        mod = np.array([10.0, 100.0, 190.0, 280.0, 370.0])
        result = WDMB(obs, mod)
        assert isinstance(result, (float, np.floating))
        assert not np.isnan(result)

    def test_wdmnnb_basic(self):
        """Test WDMdnB with basic numpy arrays."""
        obs = np.array([0.0, 90.0, 180.0, 270.0, 360.0])
        mod = np.array([10.0, 100.0, 190.0, 280.0, 370.0])
        result = WDMdnB(obs, mod)
        assert isinstance(result, (float, np.floating))
        assert not np.isnan(result)


class TestAbsoluteErrorMetrics:
    """Test absolute error metrics."""

    def test_mae_basic(self):
        """Test MAE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = MAE(obs, mod)
        expected = 0.6666666666666666
        assert np.isclose(result, expected)

    def test_medae_basic(self):
        """Test MedAE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = MedAE(obs, mod)
        expected = 1.0
        assert np.isclose(result, expected)


class TestPercentageErrorMetrics:
    """Test percentage-based error metrics."""

    def test_crmse_basic(self):
        """Test CRMSE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = CRMSE(obs, mod)
        expected = 0.4714045207910317
        assert np.isclose(result, expected, rtol=1e-9)

    def test_mape_basic(self):
        """Test MAPE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = MAPE(obs, mod)
        # Calculate expected value: 100 * |mod-obs| / |obs| then mean
        expected = (100 * np.ma.abs(mod - obs) / np.ma.abs(obs)).mean()
        assert np.isclose(result, expected)

    def test_smape_basic(self):
        """Test sMAPE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = sMAPE(obs, mod)
        # Calculate expected value: 200 * |mod-obs| / (|mod| + |obs|) then mean
        expected = (200 * np.ma.abs(mod - obs) / (np.ma.abs(mod) + np.ma.abs(obs))).mean()
        assert np.isclose(result, expected, rtol=1e-9)


class TestNormalizedErrorMetrics:
    """Test normalized error metrics."""

    def test_nrmse_basic(self):
        """Test NRMSE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        mod = np.array([2.0, 2.0, 2.0, 2.0])
        result = NRMSE(obs, mod)
        # Calculate expected value: RMSE / (max(obs) - min(obs))
        rmse = np.ma.sqrt(np.ma.mean((mod - obs) ** 2))
        obs_range = np.ma.max(obs) - np.ma.min(obs)
        expected = rmse / obs_range
        assert np.isclose(result, expected, rtol=1e-9)

    def test_mase_basic(self):
        """Test MASE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1])
        result = MASE(obs, mod)
        expected = 0.1
        assert np.isclose(result, expected)

    def test_masem_basic(self):
        """Test MASEm with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        mod = np.array([1.1, 2.1, 3.1, 4.1])
        result = MASEm(obs, mod)
        expected = 0.1
        assert np.isclose(result, expected)

    def test_rmspe_basic(self):
        """Test RMSPE with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = RMSPE(obs, mod)
        # Calculate expected value: 100 * sqrt(mean((mod-obs)/obs)^2)
        expected = 100 * np.ma.sqrt(np.ma.mean(((mod - obs) / obs) ** 2))
        assert np.isclose(result, expected)


class TestRobustErrorMetrics:
    """Test robust error metrics."""

    def test_mape_m_basic(self):
        """Test MAPEm with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = MAPEm(obs, mod)
        # Calculate expected value: 100 * mean(|mod-obs| / |obs|)

        expected = 100 * np.ma.mean(np.ma.abs((mod - obs) / obs))
        assert np.isclose(result, expected)

    def test_smape_m_basic(self):
        """Test sMAPEm with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = sMAPEm(obs, mod)
        # Calculate expected value: 200 * mean(|mod-obs| / (|mod| + |obs|))
        expected = 200 * np.ma.mean(np.ma.abs(mod - obs) / (np.ma.abs(mod) + np.ma.abs(obs)))
        assert np.isclose(result, expected, rtol=1e-9)

    def test_nsc_basic(self):
        """Test NSC with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        mod = np.array([2.0, 2.0, 2.0, 2.0])
        result = NSC(obs, mod)
        # Calculate expected value: 1 - sum((obs-mod)^2) / sum((obs-mean(obs))^2)
        obs_mean = np.mean(obs)
        numerator = np.sum((obs - mod) ** 2)
        denominator = np.sum((obs - obs_mean) ** 2)
        expected = 1.0 - (numerator / denominator)
        assert np.isclose(result, expected, rtol=1e-4)


class TestNSEComponents:
    """Test NSE decomposition components."""

    def test_nse_alpha_basic(self):
        """Test NSE_alpha with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        mod = np.array([2.0, 2.0, 2.0, 2.0])
        result = NSE_alpha(obs, mod)
        expected = 0.0
        assert np.isclose(result, expected)

    def test_nse_beta_basic(self):
        """Test NSE_beta with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        mod = np.array([2.0, 2.0, 2.0, 2.0])
        result = NSE_beta(obs, mod)
        # Calculate expected value: mean(mod) / mean(obs)
        expected = np.mean(mod) / np.mean(obs)
        assert np.isclose(result, expected)


class TestRobustAbsoluteErrorMetrics:
    """Test robust absolute error metrics."""

    def test_mae_m_basic(self):
        """Test MAE_m with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = MAE_m(obs, mod)
        expected = 0.66666666
        assert np.isclose(result, expected, rtol=1e-6)

    def test_medae_m_basic(self):
        """Test MedAE_m with basic numpy arrays."""
        obs = np.array([1.0, 2.0, 3.0])
        mod = np.array([2.0, 2.0, 4.0])
        result = MedAE_m(obs, mod)
        expected = 1.0
        assert np.isclose(result, expected)


# Coe metric


def test_coe_numpy_basic():
    """Test COE with simple numpy arrays."""
    obs = np.zeros((5, 5))
    obs[2, 2] = 1.0  # Centroid at (2, 2)
    mod = np.zeros((5, 5))
    mod[3, 3] = 1.0  # Centroid at (3, 3)

    # Distance between (2, 2) and (3, 3) is sqrt(1^2 + 1^2) = sqrt(2)
    res = COE(obs, mod)
    assert np.isclose(res, np.sqrt(2))


def test_coe_numpy_multi_peak():
    """Test COE with multiple peaks in numpy arrays."""
    obs = np.zeros((5, 5))
    obs[0, 0] = 1.0
    obs[4, 4] = 1.0  # Centroid at (2, 2)

    mod = np.zeros((5, 5))
    mod[1, 1] = 1.0
    mod[3, 3] = 1.0  # Centroid at (2, 2)

    res = COE(obs, mod)
    assert np.isclose(res, 0.0)


def test_coe_xarray_basic():
    """Test COE with xarray DataArrays using dimension indices."""
    obs = xr.DataArray(np.zeros((5, 5)), dims=("y", "x"))
    obs.values[2, 2] = 1.0
    mod = xr.DataArray(np.zeros((5, 5)), dims=("y", "x"))
    mod.values[3, 3] = 1.0

    res = COE(obs, mod)
    assert np.isclose(res, np.sqrt(2))
    assert "history" in res.attrs


def test_coe_xarray_coords():
    """Test COE with xarray DataArrays using explicit coordinates."""
    lats = np.array([10, 20, 30, 40, 50])
    lons = np.array([100, 110, 120, 130, 140])

    obs = xr.DataArray(np.zeros((5, 5)), coords={"lat": lats, "lon": lons}, dims=("lat", "lon"))
    obs.loc[30, 120] = 1.0  # Centroid at (30, 120)

    mod = xr.DataArray(np.zeros((5, 5)), coords={"lat": lats, "lon": lons}, dims=("lat", "lon"))
    mod.loc[40, 130] = 1.0  # Centroid at (40, 130)

    # Distance between (30, 120) and (40, 130) is sqrt(10^2 + 10^2) = sqrt(200) approx 14.14
    res = COE(obs, mod)
    assert np.isclose(res, np.sqrt(200))


def test_coe_lazy_dask():
    """Test COE with Dask-backed xarray arrays to ensure laziness."""
    pytest.importorskip("dask")
    import dask.array as da

    obs_data = da.zeros((10, 10), chunks=(5, 5))
    obs_data[2, 2] = 1.0
    obs = xr.DataArray(obs_data, dims=("y", "x"))

    mod_data = da.zeros((10, 10), chunks=(5, 5))
    mod_data[4, 4] = 1.0
    mod = xr.DataArray(mod_data, dims=("y", "x"))

    res = COE(obs, mod)

    # Check if result is still lazy (has dask graph)
    assert hasattr(res.data, "dask")

    # Compute and verify
    computed_res = res.compute()
    assert np.isclose(computed_res, np.sqrt(8))


def test_coe_zero_sum():
    """Test COE with zero-sum fields."""
    obs = np.zeros((5, 5))
    mod = np.zeros((5, 5))

    # Should not crash and return 0
    res = COE(obs, mod)
    assert np.isclose(res, 0.0)


# Median metrics aero

try:
    import dask  # noqa: F401

    HAS_DASK = True
except ImportError:
    HAS_DASK = False


@pytest.mark.parametrize(
    "metric_func, name",
    [
        (MdnNB, "MdnNB"),
        (MdnNE, "MdnNE"),
        (NMdnGE, "NMdnGE"),
        (MdnO, "MdnO"),
        (MdnP, "MdnP"),
        (RMdn, "RMdn"),
        (MdnB, "MdnB"),
        (WDMdnB, "WDMdnB"),
        (MedAE, "MedAE"),
    ],
)
def test_median_metrics_aero_protocol(metric_func, name):
    """
    Verify median-based metrics follow Aero Protocol:
    1. Backend agnostic (NumPy/Dask).
    2. Lazy preservation for Dask.
    3. Correctness (Eager vs Lazy identity).
    4. Provenance tracking.
    """
    # Setup data
    # Use values that avoid edges for wind direction and zero for denominators
    obs_data = np.random.uniform(10, 50, (10, 10))
    mod_data = obs_data + np.random.normal(0, 1, (10, 10))

    obs = xr.DataArray(obs_data, dims=["x", "y"], name="obs", attrs={"units": "ug/m3"})
    mod = xr.DataArray(mod_data, dims=["x", "y"], name="mod", attrs={"units": "ug/m3"})

    # 1. Eager Execution (NumPy)
    res_eager = metric_func(obs, mod)
    assert isinstance(res_eager, (xr.DataArray, np.number, float))

    # 2. Lazy Execution (Dask)
    if HAS_DASK:
        # Intentionally chunk along the potential reduction dimensions to force rechunking
        obs_lazy = obs.chunk({"x": 5, "y": 5})
        mod_lazy = mod.chunk({"x": 5, "y": 5})

        res_lazy = metric_func(obs_lazy, mod_lazy)

        # Verify Laziness: Result should still be Dask-backed if reduction didn't consume all dims
        # Or even if it did, Xarray's quantile returns a DataArray with dask backend if input was dask
        assert hasattr(res_lazy.data, "chunks"), f"{name} lost laziness"

        # 3. Correctness: Eager and Lazy results must be identical
        np.testing.assert_allclose(res_eager, res_lazy.compute(), err_msg=f"{name} mismatch between Eager and Lazy")

        # 4. Provenance: History attribute should be updated
        assert "history" in res_lazy.attrs
        assert name in res_lazy.attrs["history"]
        # Verify it doesn't drop other attributes
        assert res_lazy.attrs.get("units") == "ug/m3"
    else:
        # Just verify history and attributes for eager if dask is missing
        assert "history" in res_eager.attrs
        assert name in res_eager.attrs["history"]
        assert res_eager.attrs.get("units") == "ug/m3"


def test_median_metrics_partial_reduction():
    """Verify metrics work with partial dimension reduction and maintain laziness."""
    obs_data = np.random.rand(10, 10, 10) + 1.0
    mod_data = obs_data + 0.1
    obs = xr.DataArray(obs_data, dims=["time", "x", "y"], name="obs")
    mod = xr.DataArray(mod_data, dims=["time", "x", "y"], name="mod")

    if HAS_DASK:
        # Chunk time and x/y
        obs_lazy = obs.chunk({"time": 5, "x": 5, "y": 5})
        mod_lazy = mod.chunk({"time": 5, "x": 5, "y": 5})

        # Reduce over x and y, leaving time
        res = MdnO(obs_lazy, mod_lazy, axis=["x", "y"])

        assert res.dims == ("time",)
        assert res.shape == (10,)
        assert hasattr(res.data, "chunks")
        # Reduction dimensions (x, y) should now be single-chunked in the graph
        # but the result dimension (time) should still be chunked
        assert res.data.chunks[0] == (5, 5)

        # Verify values
        res_eager = MdnO(obs, mod, axis=["x", "y"])
        np.testing.assert_allclose(res_eager, res.compute())
    else:
        res_eager = MdnO(obs, mod, axis=["x", "y"])
        assert res_eager.dims == ("time",)


def test_median_metrics_numpy_fallback():
    """Verify fallback to NumPy works correctly for non-Xarray inputs."""
    obs = np.array([1.0, 2.0, 3.0])
    mod = np.array([1.1, 1.9, 3.2])

    res = MdnO(obs, mod)
    assert isinstance(res, (float, np.number))
    np.testing.assert_allclose(res, np.median(mod - obs))


# No np nop
