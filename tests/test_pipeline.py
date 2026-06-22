"""End-to-end pipeline tests: synthetic EMG → classify."""

import numpy as np
import pytest

from simulator.config import SimConfig
from simulator.core.pipeline import GesturePipeline
from simulator.data.emg_profiles import ACTIVATION_PROFILES
from simulator.data.gestures import Gesture


class TestPipeline:
    def setup_method(self):
        self.config = SimConfig()
        self.pipeline = GesturePipeline(self.config)

    def test_classify_returns_none_without_enough_data(self):
        """Pipeline should return None if buffer doesn't have a full window."""
        result = self.pipeline.classify()
        assert result is None

    def test_classify_after_full_window(self):
        """After pushing a full window of data, classify should return a result."""
        rng = np.random.default_rng(42)
        # Push enough data for one window (256 samples at 1kHz)
        n_samples = self.config.window_size + self.config.step_size
        data = rng.normal(0, 0.1, (4, n_samples)).astype(np.float32)
        self.pipeline.push_samples(data)
        result = self.pipeline.classify()
        assert result is not None
        assert 0 <= result.gesture_id <= 5
        assert 0 <= result.confidence <= 1
        assert result.latency_ms >= 0

    def test_dummy_classifier_rest(self):
        """Low-amplitude signal should classify as REST."""
        rng = np.random.default_rng(42)
        activation = ACTIVATION_PROFILES[Gesture.REST]
        samples = self._generate_samples(activation, rng, n=500)
        self.pipeline.push_samples(samples)
        result = self.pipeline.classify(force=True)
        assert result is not None
        assert result.gesture_id == Gesture.REST

    def test_dummy_classifier_fist(self):
        """High flexor activation should classify as FIST."""
        rng = np.random.default_rng(42)
        activation = ACTIVATION_PROFILES[Gesture.FIST]
        samples = self._generate_samples(activation, rng, n=500)
        self.pipeline.push_samples(samples)
        result = self.pipeline.classify(force=True)
        assert result is not None
        assert result.gesture_id == Gesture.FIST

    def test_dummy_classifier_open(self):
        """High extensor activation should classify as OPEN."""
        rng = np.random.default_rng(42)
        activation = ACTIVATION_PROFILES[Gesture.OPEN_HAND]
        samples = self._generate_samples(activation, rng, n=500)
        self.pipeline.push_samples(samples)
        result = self.pipeline.classify(force=True)
        assert result is not None
        assert result.gesture_id == Gesture.OPEN_HAND

    def test_waveform_data(self):
        """get_waveform_data should return buffered data."""
        data = np.ones((4, 100), dtype=np.float32)
        self.pipeline.push_samples(data)
        waveform = self.pipeline.get_waveform_data(50)
        assert waveform.shape == (4, 50)

    def test_reset(self):
        """Reset should clear buffer and result."""
        data = np.ones((4, 500), dtype=np.float32)
        self.pipeline.push_samples(data)
        self.pipeline.reset()
        assert self.pipeline.buffer.available == 0
        assert self.pipeline.last_result.gesture_id == 0

    def test_rms_per_channel(self):
        """RMS should be populated in the result."""
        rng = np.random.default_rng(42)
        activation = ACTIVATION_PROFILES[Gesture.FIST]
        samples = self._generate_samples(activation, rng, n=500)
        self.pipeline.push_samples(samples)
        result = self.pipeline.classify(force=True)
        assert result is not None
        assert len(result.rms_per_channel) == 4
        # Flexor channels should have higher RMS than extensor for fist
        assert result.rms_per_channel[0] > result.rms_per_channel[2]

    def _generate_samples(self, activation, rng, n=500):
        """Generate synthetic EMG samples for given activation profile."""
        signals = np.zeros((4, n), dtype=np.float32)
        for ch in range(4):
            amp = activation[ch]
            signals[ch] = rng.normal(0, amp * 0.5, n).astype(np.float32)
            t = np.arange(n) / 1000.0
            for _ in range(int(amp * 10)):
                freq = rng.uniform(20, 200)
                signals[ch] += (rng.uniform(0.1, 0.3) * amp *
                                np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi)))
        return signals
