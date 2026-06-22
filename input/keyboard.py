"""Keyboard input source: press 0-6 to select gesture directly."""

import time
import numpy as np

from simulator.input.base import InputSource
from simulator.data.emg_profiles import ACTIVATION_PROFILES, NUM_CHANNELS
from simulator.data.gestures import NUM_GESTURES


class KeyboardSource(InputSource):
    """Keyboard-driven input. Keys 0-5 set the active gesture.

    In generate_emg mode, produces synthetic EMG for the selected gesture.
    Otherwise, returns minimal signal (pipeline bypassed, gesture set directly).
    """

    def __init__(self, sample_rate: int = 1000, generate_emg: bool = False):
        self.sample_rate = sample_rate
        self.generate_emg = generate_emg
        self._active = False
        self._current_gesture = 0
        self._last_read_time = 0.0
        self._rng = np.random.default_rng(123)

    def start(self):
        self._active = True
        self._last_read_time = time.perf_counter()

    def set_gesture(self, gesture_id: int):
        """Called by the visualization layer when a key 0-5 is pressed."""
        if 0 <= gesture_id < NUM_GESTURES:
            self._current_gesture = gesture_id

    def read(self) -> np.ndarray | None:
        if not self._active:
            return None

        now = time.perf_counter()
        elapsed = now - self._last_read_time
        self._last_read_time = now

        n_samples = max(1, int(elapsed * self.sample_rate))
        n_samples = min(n_samples, self.sample_rate)

        if self.generate_emg:
            return self._generate_emg(self._current_gesture, n_samples)
        else:
            # Minimal noise — gesture is set directly, not via classification
            return self._rng.normal(0, 0.01, (NUM_CHANNELS, n_samples)).astype(np.float32)

    def _generate_emg(self, gesture_id: int, n_samples: int) -> np.ndarray:
        activation = ACTIVATION_PROFILES[gesture_id]
        signals = np.zeros((NUM_CHANNELS, n_samples), dtype=np.float32)
        for ch in range(NUM_CHANNELS):
            amp = activation[ch]
            noise = self._rng.normal(0, amp * 0.3, n_samples)
            t = np.arange(n_samples) / self.sample_rate
            for _ in range(int(amp * 15)):
                phase = self._rng.uniform(0, 2 * np.pi)
                freq = self._rng.uniform(20, 200)
                burst_amp = self._rng.uniform(0.1, 0.5) * amp
                noise += burst_amp * np.sin(2 * np.pi * freq * t + phase)
            signals[ch] = noise
        return signals

    def stop(self):
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def current_gesture(self) -> int:
        return self._current_gesture
