"""Simulator configuration."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SimConfig:
    # Signal parameters
    sample_rate: int = 1000          # Hz
    n_channels: int = 4
    buffer_seconds: float = 2.0      # 2000 samples at 1kHz
    window_ms: int = 256             # 256ms window
    overlap_pct: float = 0.75        # 75% overlap (phi_o=0.25 per Mendes Jr. 2023)

    # Filter
    bandpass_low: float = 20.0       # Hz
    bandpass_high: float = 540.0     # Hz — matches hardware analog filter (Sallen-Key LP)
    filter_order: int = 4
    filter_enabled: bool = True      # False when hardware already filters (ESP32)

    # Classifier
    svm_c: float = 25.0
    svm_gamma: float = 0.5
    model_path: str = ""
    classifier_type: str = "svm"       # svm, lda, rf
    feature_set: str = "td4"           # td4 or td9

    # Gesture-switching policy (asymmetric: easier to fall back to REST than to
    # commit to an active gesture).  A non-REST prediction is shown only when
    # its confidence ≥ ``gesture_confidence_threshold``; a REST prediction is
    # shown when its confidence ≥ ``rest_confidence_threshold``.  If neither
    # class clears its threshold for ``rest_fallback_ms`` milliseconds, the
    # hand drifts back to REST regardless — preventing the simulator from
    # getting stuck in an active gesture during user relaxation.
    gesture_confidence_threshold: float = 0.85
    rest_confidence_threshold: float = 0.40
    rest_fallback_ms: float = 800.0

    # Visualization
    window_width: int = 1280
    window_height: int = 720
    target_fps: int = 60
    hand_viewport_pct: float = 0.65  # top 65% for 3D
    transition_ms: float = 200.0     # pose interpolation time
    # Fixed amplitude scale for the EMG waveform panel: signal mapped to
    # ±``emg_plot_y_range`` units in each channel band.  Holding this fixed
    # across frames keeps rest visibly small and contraction visibly large,
    # instead of auto-scaling to fill the band on every redraw.
    # Default sized for the ESP32 hardware after DC removal (~±1000 typical);
    # for NinaPro (int8 ±128) a much smaller value is set automatically by
    # ``main.py`` when ``--dataset ninapro`` is selected.
    emg_plot_y_range: float = 800.0

    # Synthetic input
    gesture_hold_sec: tuple = (3.0, 5.0)  # min, max hold time

    # NinaPro
    ninapro_channels: tuple = (0, 1, 2, 3)  # which 4 of 8 channels
    ninapro_sample_rate: int = 200   # DB5 native rate

    # Paths
    project_root: str = field(default_factory=lambda: str(Path(__file__).parent))

    @property
    def buffer_size(self) -> int:
        return int(self.buffer_seconds * self.sample_rate)

    @property
    def window_size(self) -> int:
        return int(self.window_ms * self.sample_rate / 1000)

    @property
    def step_size(self) -> int:
        return int(self.window_size * (1 - self.overlap_pct))
