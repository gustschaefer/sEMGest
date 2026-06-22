"""Signal processor: bandpass filter + windowing + feature extraction."""

import numpy as np
from scipy.signal import butter, sosfilt

from simulator.config import SimConfig
from simulator.core.buffer import RingBuffer
from simulator.core.features import create_extractor
from simulator.core.types import EMGWindow


class SignalProcessor:
    """Applies bandpass filter to raw EMG and extracts feature windows."""

    def __init__(self, config: SimConfig):
        self.config = config
        self.extractor = create_extractor(config.feature_set)

        # Design bandpass filter (clamp high to Nyquist)
        nyq = config.sample_rate / 2.0
        bp_high = min(config.bandpass_high, nyq - 1.0)
        low = config.bandpass_low / nyq
        high = bp_high / nyq
        self.sos = butter(config.filter_order, [low, high], btype='band', output='sos')

        # Per-channel filter state for streaming
        from scipy.signal import sosfilt_zi
        zi_single = sosfilt_zi(self.sos)  # shape: (n_sections, 2)
        self._zi = np.stack([zi_single * 0 for _ in range(config.n_channels)])

        # Streaming DC offset tracker (exponential moving average).
        # Mirrors the per-file `remove_dc_offset` applied during training: with
        # filter_enabled=False (TCC hardware path) it removes the ADC's ~1.5 V
        # mid-rail; with filter_enabled=True the bandpass already kills DC and
        # this stays close to zero — safe in both cases.  Time constant ≈ 200 ms
        # at 1 kHz, fast enough to settle in < 1 s, slow enough not to attenuate
        # the EMG band (20–500 Hz).
        self._dc_means = np.zeros(config.n_channels, dtype=np.float32)
        self._dc_initialized = False
        self._dc_alpha = 0.005

    def filter(self, raw: np.ndarray) -> np.ndarray:
        """DC removal + optional bandpass. Shape: (n_channels, n_samples).

        The bandpass is skipped when ``filter_enabled=False`` (TCC hardware path,
        where the Sallen-Key analog stage already filters 20–500 Hz); the DC
        removal always runs because the ADC's centred mid-rail offset needs to
        be subtracted before feature extraction either way.
        """
        if raw.size == 0:
            return raw

        chunk_mean = raw.mean(axis=1).astype(np.float32)
        if self._dc_initialized:
            self._dc_means = (
                (1.0 - self._dc_alpha) * self._dc_means
                + self._dc_alpha * chunk_mean
            )
        else:
            self._dc_means = chunk_mean
            self._dc_initialized = True
        centered = raw - self._dc_means[:, None]

        if not self.config.filter_enabled:
            return centered.astype(np.float32, copy=False)

        filtered = np.zeros_like(centered)
        for ch in range(centered.shape[0]):
            filtered[ch], self._zi[ch] = sosfilt(self.sos, centered[ch], zi=self._zi[ch])
        return filtered

    def extract_window(self, buffer: RingBuffer) -> EMGWindow | None:
        """Extract the latest window from the buffer if enough data is available."""
        ws = self.config.window_size
        if not buffer.is_ready(ws):
            return None
        data = buffer.get_latest(ws)
        return EMGWindow(data=data, sample_rate=self.config.sample_rate)

    def compute_features(self, window: EMGWindow) -> np.ndarray:
        """Extract features from a window. Shape depends on feature set and channels."""
        return self.extractor.extract(window.data)

    def compute_rms(self, window: EMGWindow) -> np.ndarray:
        """Compute RMS per channel. Returns (n_channels,) array."""
        return np.sqrt(np.mean(window.data ** 2, axis=1))

    def reset_filter(self):
        """Reset filter state (e.g., on mode change)."""
        for ch in range(self.config.n_channels):
            self._zi[ch] *= 0
        self._dc_means *= 0
        self._dc_initialized = False
