"""Tests for HuangExtended (legacy 14-feature) extractor."""

import numpy as np
import pytest

from simulator.core.features import HuangExtendedExtractor


class TestHuangExtendedExtractor:
    def setup_method(self):
        self.extractor = HuangExtendedExtractor()

    def test_output_shape(self):
        """14 features per channel x 4 channels = 56."""
        window = np.random.randn(4, 256).astype(np.float64)
        features = self.extractor.extract(window)
        assert features.shape == (56,)

    def test_single_channel_shape(self):
        x = np.random.randn(256)
        features = self.extractor._extract_channel(x)
        assert features.shape == (14,)

    def test_mav_known(self):
        x = np.array([1.0, -1.0, 1.0, -1.0])
        features = self.extractor._extract_channel(x)
        assert abs(features[0] - 1.0) < 1e-10

    def test_rms_known(self):
        x = np.full(100, 3.0)
        features = self.extractor._extract_channel(x)
        assert abs(features[4] - 3.0) < 1e-10

    def test_wl_known(self):
        x = np.array([0.0, 1.0, 0.0, 1.0])
        features = self.extractor._extract_channel(x)
        assert abs(features[1] - 3.0) < 1e-10

    def test_zero_input(self):
        x = np.zeros(256)
        features = self.extractor._extract_channel(x)
        assert features[0] == 0.0  # MAV
        assert features[1] == 0.0  # WL
        assert features[4] == 0.0  # RMS

    def test_ar_coefficients_count(self):
        x = np.random.randn(256)
        features = self.extractor._extract_channel(x)
        ar_coeffs = features[5:11]
        assert len(ar_coeffs) == 6

    def test_different_gestures_different_features(self):
        from simulator.data.emg_profiles import ACTIVATION_PROFILES
        rng = np.random.default_rng(42)

        def gen(activation):
            window = np.zeros((4, 256))
            for ch in range(4):
                window[ch] = rng.normal(0, activation[ch] * 0.5, 256)
            return self.extractor.extract(window)

        assert not np.allclose(gen(ACTIVATION_PROFILES[0]), gen(ACTIVATION_PROFILES[1]), atol=0.01)

    def test_feature_names(self):
        names = self.extractor.feature_names
        assert len(names) == 14
        assert names[0] == "MAV"
        assert names[-1] == "WAMP"
