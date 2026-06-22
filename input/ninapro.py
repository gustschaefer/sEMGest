"""NinaPro DB5 input source: loads .mat files with gesture mapping, upsamples, replays."""

import time
import numpy as np
from pathlib import Path

from simulator.input.base import InputSource
from simulator.data.gestures import Gesture, NINAPRO_DB5_MAPPING, GESTURE_NAMES


class NinaProSource(InputSource):
    """Replays NinaPro DB5 EMG data at real-time rate.

    Loads exercises E2 and E3, maps stimuli to the simulator's Gesture enum,
    supports 4 or 8 channels, and uses restimulus for cleaner labels.
    """

    def __init__(self, data_path: str, target_rate: int = 1000,
                 source_rate: int = 200,
                 channels: tuple | None = None,
                 n_channels: int = 8):
        self.data_path = Path(data_path)
        self.target_rate = target_rate
        self.source_rate = source_rate
        self.n_channels = n_channels
        # If explicit channel indices given, use them; otherwise first n_channels
        self.channel_indices = channels
        self._active = False
        self._data: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._pos = 0
        self._last_read_time = 0.0

    def start(self):
        self._load_data()
        self._active = True
        self._pos = 0
        self._last_read_time = time.perf_counter()

    def _load_data(self):
        """Load NinaPro DB5 E2+E3, map stimuli to Gesture enum, upsample."""
        from scipy.io import loadmat
        from scipy.signal import resample

        # Build reverse map: (exercise, stimulus) -> Gesture
        reverse_map = {}
        for gesture, (ex, stim) in NINAPRO_DB5_MAPPING.items():
            if ex is not None:
                reverse_map[(ex, stim)] = gesture

        # Find which exercises we need
        needed_exercises = {ex for ex, _ in NINAPRO_DB5_MAPPING.values() if ex is not None}

        all_emg = []
        all_labels = []

        for exercise_num in sorted(needed_exercises):
            mat_file = self._find_mat_file(exercise_num)
            if mat_file is None:
                print(f"Warning: exercise {exercise_num} .mat file not found in {self.data_path}")
                continue

            mat = loadmat(str(mat_file))
            emg = mat['emg']  # (N, 16)

            # Prefer restimulus for cleaner labels
            if 'restimulus' in mat:
                raw_labels = mat['restimulus'].flatten()
            elif 'stimulus' in mat:
                raw_labels = mat['stimulus'].flatten()
            else:
                print(f"Warning: no label key in {mat_file.name}")
                continue

            # Select channels
            if self.channel_indices is not None:
                emg_selected = emg[:, list(self.channel_indices)]
            else:
                emg_selected = emg[:, :self.n_channels]

            # Map NinaPro stimuli to our Gesture enum
            mapped = np.full(len(raw_labels), int(Gesture.REST), dtype=np.int32)
            for i, stim in enumerate(raw_labels):
                stim_int = int(stim)
                if stim_int == 0:
                    mapped[i] = int(Gesture.REST)
                elif (exercise_num, stim_int) in reverse_map:
                    mapped[i] = int(reverse_map[(exercise_num, stim_int)])
                else:
                    mapped[i] = int(Gesture.REST)  # unmapped gestures treated as rest

            all_emg.append(emg_selected)
            all_labels.append(mapped)

        if not all_emg:
            raise FileNotFoundError(f"No valid NinaPro data in {self.data_path}")

        emg_concat = np.vstack(all_emg).T.astype(np.float32)  # (n_ch, N)
        labels_concat = np.concatenate(all_labels)

        if self.target_rate != self.source_rate:
            # Upsample EMG with scipy resample
            ratio = self.target_rate / self.source_rate
            n_target = int(emg_concat.shape[1] * ratio)
            resampled_emg = np.zeros((emg_concat.shape[0], n_target), dtype=np.float32)
            for ch in range(emg_concat.shape[0]):
                resampled_emg[ch] = resample(emg_concat[ch], n_target).astype(np.float32)
            # Labels: nearest-neighbor
            resampled_labels = np.repeat(labels_concat, int(ratio))
            if len(resampled_labels) > n_target:
                resampled_labels = resampled_labels[:n_target]
            elif len(resampled_labels) < n_target:
                pad = np.full(n_target - len(resampled_labels), int(Gesture.REST), dtype=np.int32)
                resampled_labels = np.concatenate([resampled_labels, pad])
            self._data = resampled_emg
            self._labels = resampled_labels
        else:
            # No resampling needed — use native rate
            self._data = emg_concat
            self._labels = labels_concat

    def _find_mat_file(self, exercise_num: int) -> Path | None:
        """Find .mat file for a specific exercise in the data directory."""
        for pattern in [f"*_E{exercise_num}_*.mat", f"*_e{exercise_num}_*.mat"]:
            matches = list(self.data_path.glob(pattern))
            if matches:
                return matches[0]
        return None

    def read(self) -> np.ndarray | None:
        if not self._active or self._data is None:
            return None

        now = time.perf_counter()
        elapsed = now - self._last_read_time
        self._last_read_time = now

        n_samples = max(1, int(elapsed * self.target_rate))
        n_samples = min(n_samples, self.target_rate)

        end = self._pos + n_samples
        total = self._data.shape[1]

        if end <= total:
            chunk = self._data[:, self._pos:end]
            self._pos = end
        else:
            remaining = end - total
            chunk = np.concatenate([
                self._data[:, self._pos:],
                self._data[:, :remaining],
            ], axis=1)
            self._pos = remaining

        return chunk

    @property
    def current_label(self) -> int:
        """Ground-truth gesture ID at current playback position."""
        if self._labels is None or len(self._labels) == 0:
            return int(Gesture.REST)
        idx = min(self._pos, len(self._labels) - 1)
        return int(self._labels[idx])

    @property
    def current_label_name(self) -> str:
        try:
            return GESTURE_NAMES.get(Gesture(self.current_label), "?")
        except ValueError:
            return "?"

    def stop(self):
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def total_duration_sec(self) -> float:
        if self._data is None:
            return 0.0
        return self._data.shape[1] / self.target_rate
