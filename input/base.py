"""Abstract base class for EMG input sources."""

from abc import ABC, abstractmethod
import numpy as np


class InputSource(ABC):
    """Base class for all input sources. All sources produce 4-channel samples at 1kHz."""

    @abstractmethod
    def start(self):
        """Initialize the input source."""
        ...

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Read available samples.

        Returns (n_channels, n_samples) or None if no data available.
        """
        ...

    @abstractmethod
    def stop(self):
        """Clean up resources."""
        ...

    @property
    @abstractmethod
    def is_active(self) -> bool:
        ...
