"""Synthetic EMG generator: cycles through gestures, producing 4ch EMG from activation profiles."""

import time
import numpy as np

from simulator.input.base import InputSource
from simulator.data.emg_profiles import ACTIVATION_PROFILES, NUM_CHANNELS
from simulator.data.gestures import NUM_GESTURES


class SyntheticSource(InputSource):
    """Generates synthetic 4-channel EMG signals based on activation profiles.

    Auto-cycles gestures every 3-5 seconds. EMG is modeled as:
        signal = activation * (gaussian_noise + motor_unit_bursts)
    """

    def __init__(self, sample_rate: int = 1000, hold_range: tuple = (3.0, 5.0)):
        self.sample_rate = sample_rate
        self.hold_range = hold_range
        self._active = False
        self._current_gesture = 0
        self._last_switch_time = 0.0
        self._next_hold = 0.0
        self._last_read_time = 0.0
        self._rng = np.random.default_rng(42)

    def start(self):
        self._active = True
        self._last_read_time = time.perf_counter()
        self._last_switch_time = self._last_read_time
        self._next_hold = self._rng.uniform(*self.hold_range)
        self._current_gesture = 0

    def read(self) -> np.ndarray | None:
        if not self._active:
            return None

        now = time.perf_counter()
        elapsed = now - self._last_read_time
        self._last_read_time = now

        # Check if it's time to switch gesture
        if now - self._last_switch_time >= self._next_hold:
            self._current_gesture = (self._current_gesture + 1) % NUM_GESTURES
            self._last_switch_time = now
            self._next_hold = self._rng.uniform(*self.hold_range)

        # Generate samples for the elapsed time
        n_samples = max(1, int(elapsed * self.sample_rate))
        n_samples = min(n_samples, self.sample_rate)  # cap at 1 second

        return self._generate(self._current_gesture, n_samples)

    def _generate(self, gesture_id: int, n_samples: int) -> np.ndarray:
        """Generate synthetic EMG for a gesture."""
        activation = ACTIVATION_PROFILES[gesture_id]
        signals = np.zeros((NUM_CHANNELS, n_samples), dtype=np.float32)

        for ch in range(NUM_CHANNELS):
            amp = activation[ch]
            # Base: band-limited noise scaled by activation
            noise = self._rng.normal(0, amp * 0.3, n_samples)
            # Motor unit action potentials: random bursts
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
