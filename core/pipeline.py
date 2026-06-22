"""Gesture classification pipeline: buffer → filter → window → features → classify."""

import time
import numpy as np

from simulator.config import SimConfig
from simulator.core.buffer import RingBuffer
from simulator.core.processor import SignalProcessor
from simulator.core.classifier import SklearnClassifier, DummyClassifier
from simulator.core.types import GestureResult
from simulator.data.gestures import GESTURE_NAMES, Gesture


class GesturePipeline:
    """Orchestrates the full EMG → gesture classification pipeline."""

    def __init__(self, config: SimConfig):
        self.config = config
        self.buffer = RingBuffer(config.n_channels, config.buffer_size)
        self.processor = SignalProcessor(config)

        # Try to load sklearn model, fall back to dummy
        if config.model_path:
            self.classifier = SklearnClassifier(config.model_path)
            if not self.classifier.is_loaded:
                print(f"Warning: model not found at {config.model_path}, using DummyClassifier")
                self.classifier = DummyClassifier(n_channels=config.n_channels)
        else:
            self.classifier = DummyClassifier(n_channels=config.n_channels)

        self._samples_since_classify = 0
        self._last_result = GestureResult()

    def push_samples(self, raw_samples: np.ndarray):
        """Push raw EMG samples. Shape: (n_channels,) or (n_channels, n_samples).

        Filters and adds to buffer. Triggers classification when enough new samples.
        """
        if raw_samples.ndim == 1:
            raw_samples = raw_samples.reshape(self.config.n_channels, 1)

        filtered = self.processor.filter(raw_samples)
        self.buffer.push(filtered)
        self._samples_since_classify += raw_samples.shape[1]

    def classify(self, force: bool = False) -> GestureResult | None:
        """Run classification if a full step of new data is available.

        Returns GestureResult or None if not enough new data.
        """
        step = self.config.step_size
        if not force and self._samples_since_classify < step:
            return None

        window = self.processor.extract_window(self.buffer)
        if window is None:
            return None

        t0 = time.perf_counter()

        features = self.processor.compute_features(window)
        rms = self.processor.compute_rms(window)
        gesture_id, confidence = self.classifier.predict(features, rms_per_channel=rms)

        t_done = time.perf_counter()
        latency_ms = (t_done - t0) * 1000

        self._last_result = GestureResult(
            gesture_id=gesture_id,
            gesture_name=GESTURE_NAMES.get(Gesture(gesture_id), "?"),
            confidence=confidence,
            latency_ms=latency_ms,
            features=features,
            rms_per_channel=rms,
            timestamp=time.time(),
            predict_done_perf=t_done,
        )

        self._samples_since_classify = 0
        return self._last_result

    @property
    def last_result(self) -> GestureResult:
        return self._last_result

    def get_waveform_data(self, n_samples: int = 1000) -> np.ndarray:
        """Get recent filtered EMG data for waveform display."""
        return self.buffer.get_latest(min(n_samples, self.buffer.available))

    def reset(self):
        self.buffer.clear()
        self.processor.reset_filter()
        self._samples_since_classify = 0
        self._last_result = GestureResult()
