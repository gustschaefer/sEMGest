"""Ring buffer for multichannel EMG data."""

import numpy as np


class RingBuffer:
    """Fixed-size circular buffer for n_channels × buffer_size samples."""

    def __init__(self, n_channels: int = 4, buffer_size: int = 2000):
        self.n_channels = n_channels
        self.buffer_size = buffer_size
        self.data = np.zeros((n_channels, buffer_size), dtype=np.float32)
        self.write_pos = 0
        self.count = 0  # total samples written (may exceed buffer_size)

    def push(self, samples: np.ndarray):
        """Push samples into buffer. samples shape: (n_channels,) or (n_channels, n_samples)."""
        if samples.ndim == 1:
            samples = samples.reshape(self.n_channels, 1)

        n_samples = samples.shape[1]

        if n_samples >= self.buffer_size:
            # More samples than buffer — keep only the last buffer_size
            self.data[:] = samples[:, -self.buffer_size:]
            self.write_pos = 0
            self.count += n_samples
            return

        end_pos = self.write_pos + n_samples
        if end_pos <= self.buffer_size:
            self.data[:, self.write_pos:end_pos] = samples
        else:
            # Wrap around
            first = self.buffer_size - self.write_pos
            self.data[:, self.write_pos:] = samples[:, :first]
            self.data[:, :n_samples - first] = samples[:, first:]

        self.write_pos = end_pos % self.buffer_size
        self.count += n_samples

    def get_latest(self, n_samples: int) -> np.ndarray:
        """Return the most recent n_samples as (n_channels, n_samples) in chronological order."""
        available = min(self.count, self.buffer_size)
        n = min(n_samples, available)
        if n == 0:
            return np.zeros((self.n_channels, 0), dtype=np.float32)

        end = self.write_pos
        start = end - n
        if start >= 0:
            return self.data[:, start:end].copy()
        else:
            # Wrap: take from end of buffer + beginning
            return np.concatenate([
                self.data[:, start % self.buffer_size:],
                self.data[:, :end]
            ], axis=1)

    @property
    def available(self) -> int:
        return min(self.count, self.buffer_size)

    def is_ready(self, n_samples: int) -> bool:
        return self.available >= n_samples

    def clear(self):
        self.data.fill(0)
        self.write_pos = 0
        self.count = 0
