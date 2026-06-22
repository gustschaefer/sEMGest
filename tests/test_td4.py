"""Tests for all feature extractors: TD4, TD9, HuangExtended, and factory."""

import numpy as np
import pytest

from simulator.core.features import (
    TD4Extractor, TD9Extractor, HuangExtendedExtractor,
    create_extractor, _iav, _dasdv, _var, _l_scale,
)


class TestTD4Extractor:
    def setup_method(self):
        self.extractor = TD4Extractor()

    def test_output_shape_4ch(self):
        features = self.extractor.extract(np.random.randn(4, 256))
        assert features.shape == (16,)

    def test_output_shape_8ch(self):
        features = self.extractor.extract(np.random.randn(8, 256))
        assert features.shape == (32,)

    def test_n_features_per_channel(self):
        assert self.extractor.n_features_per_channel == 4

    def test_feature_names(self):
        assert self.extractor.feature_names == ["MFL", "MSR", "WAMP", "LS"]

    def test_l_scale_known_values(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ls = _l_scale(x)
        assert abs(ls - 1.0) < 1e-10

    def test_l_scale_constant_signal(self):
        assert abs(_l_scale(np.ones(100) * 5.0)) < 1e-10

    def test_zero_input(self):
        features = self.extractor.extract(np.zeros((4, 256)))
        assert features.shape == (16,)
        assert features[0] == 0.0  # MFL of zero signal


class TestTD9Extractor:
    def setup_method(self):
        self.extractor = TD9Extractor()

    def test_output_shape_4ch(self):
        features = self.extractor.extract(np.random.randn(4, 256))
        assert features.shape == (36,)  # 9 features * 4 channels

    def test_output_shape_8ch(self):
        features = self.extractor.extract(np.random.randn(8, 256))
        assert features.shape == (72,)  # 9 features * 8 channels

    def test_n_features_per_channel(self):
        assert self.extractor.n_features_per_channel == 9

    def test_feature_names(self):
        assert self.extractor.feature_names == [
            "LS", "MFL", "MSR", "WAMP", "ZC", "RMS", "IAV", "DASDV", "VAR"
        ]

    def test_td9_superset_of_td4(self):
        """TD9 should contain all TD4 features."""
        td4_names = set(TD4Extractor().feature_names)
        td9_names = set(self.extractor.feature_names)
        assert td4_names.issubset(td9_names)

    def test_iav_known(self):
        x = np.array([1.0, -2.0, 3.0, -4.0])
        assert abs(_iav(x) - 10.0) < 1e-10

    def test_dasdv_known(self):
        x = np.array([1.0, 3.0, 5.0])  # diffs = [2, 2], sum_sq = 8, N-1 = 2
        expected = np.sqrt(8.0 / 2)
        assert abs(_dasdv(x) - expected) < 1e-10

    def test_var_known(self):
        x = np.array([2.0, 4.0])  # sum(x^2) = 4+16 = 20, N-1 = 1
        assert abs(_var(x) - 20.0) < 1e-10


class TestHuangExtended:
    def test_output_shape(self):
        ext = HuangExtendedExtractor()
        features = ext.extract(np.random.randn(4, 256))
        assert features.shape == (56,)  # 14 * 4

    def test_n_features(self):
        assert HuangExtendedExtractor().n_features_per_channel == 14


class TestFactory:
    def test_create_td4(self):
        assert isinstance(create_extractor("td4"), TD4Extractor)

    def test_create_td9(self):
        assert isinstance(create_extractor("td9"), TD9Extractor)

    def test_create_huang(self):
        assert isinstance(create_extractor("huang"), HuangExtendedExtractor)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            create_extractor("td99")

    def test_td4_td9_different_sizes(self):
        window = np.random.randn(4, 256)
        f4 = create_extractor("td4").extract(window)
        f9 = create_extractor("td9").extract(window)
        assert f4.shape[0] == 16   # 4 * 4
        assert f9.shape[0] == 36   # 9 * 4
