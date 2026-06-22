"""Core data types used throughout the simulator."""

from dataclasses import dataclass, field
import numpy as np
import time


@dataclass
class EMGWindow:
    """A window of EMG data ready for feature extraction."""
    data: np.ndarray          # shape: (n_channels, window_size)
    timestamp: float = 0.0    # time of window end
    sample_rate: int = 1000


@dataclass
class GestureResult:
    """Classification result from the pipeline.

    ``latency_ms`` covers only the internal compute path (window extraction +
    feature extraction + classifier predict).  ``latency_e2e_ms`` covers the
    full path from the ADC sampling instant (ESP32 ``timestamp_us`` of the
    most recent sample in the window) to the moment the prediction was ready
    on the host; it is set externally by :class:`SimulatorApp` once the input
    source provides a clock mapping (only ``HardwareSource`` does today).
    """
    gesture_id: int = 0
    gesture_name: str = "Repouso"
    confidence: float = 0.0
    latency_ms: float = 0.0          # internal predict time
    latency_e2e_ms: float = 0.0      # capture (ADC) → prediction ready
    features: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rms_per_channel: np.ndarray = field(default_factory=lambda: np.zeros(0))
    timestamp: float = field(default_factory=time.time)
    predict_done_perf: float = 0.0   # perf_counter() right after predict() returned
