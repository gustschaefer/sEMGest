"""Shared utilities for EMG classifier evaluation notebooks.

Provides data loading, feature extraction, class balancing, visualization,
and model I/O for NinaPro DB5 offline analysis with the TCC thesis simulator.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.io import loadmat

# Ensure simulator package is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from simulator.core.features import create_extractor, FeatureExtractor
from simulator.data.gestures import (
    Gesture, GESTURE_NAMES, NINAPRO_DB5_MAPPING, NUM_GESTURES,
)

# ---------------------------------------------------------------------------
# Portuguese gesture names for thesis figures
# ---------------------------------------------------------------------------
GESTURE_NAMES_PT = {
    0: "Repouso",
    1: "Punho Fechado",
    2: "Mão Aberta",
    3: "Pinça",
    4: "Apontar",
    5: "Polegar p/ Cima",
    6: "Abdução dos Dedos",
}

# Short labels for axes/legends (avoid line-break issues)
GESTURE_LABELS_SHORT = {
    0: "REP",
    1: "PUN",
    2: "MAB",
    3: "PIN",
    4: "APO",
    5: "POL",
    6: "ABD",
}


# ---------------------------------------------------------------------------
# Bandpass filter
# ---------------------------------------------------------------------------

def bandpass_filter(
    data: np.ndarray,
    low: float = 20.0,
    high: float = 540.0,
    fs: int = 200,
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter to EMG data.

    Parameters
    ----------
    data : ndarray of shape (n_samples, n_channels)
        Raw EMG data.
    low, high : float
        Cutoff frequencies in Hz.
    fs : int
        Sampling rate in Hz.
    order : int
        Filter order.

    Returns
    -------
    ndarray of same shape as *data*, filtered.
    """
    nyq = fs / 2.0
    # Clamp high cutoff to just below Nyquist
    if high >= nyq:
        high = nyq - 1.0
    if low >= high:
        raise ValueError(
            f"Invalid bandpass range: low={low} Hz >= high={high} Hz "
            f"(Nyquist={nyq} Hz)"
        )
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, data, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# DC offset removal
# ---------------------------------------------------------------------------

def remove_dc_offset(emg: np.ndarray) -> np.ndarray:
    """Remove DC offset per channel (subtract mean).

    Essential for ESP32 data where ADC is centered at ~1.5V (value ~2048).
    NinaPro data is already centered near zero.

    Parameters
    ----------
    emg : ndarray of shape (n_samples, n_channels)
        Raw EMG data.

    Returns
    -------
    ndarray of same shape, zero-centered per channel.
    """
    return (emg - emg.mean(axis=0)).astype(np.float64)


# ---------------------------------------------------------------------------
# Custom dataset loader (ESP32 CSV files)
# ---------------------------------------------------------------------------

# Gesture name → ID mapping for CSV file names
_GESTURE_FILENAME_MAP = {
    "repouso": 0,
    "punho_fechado": 1,
    "mao_aberta": 2,
    "pinca": 3,
    "apontar": 4,
    "polegar_cima": 5,
    "abducao_dedos": 6,
}


# TCC protocol constants (cap-metodologia.tex §Protocolo de Coleta).
TCC_GESTURE_SECONDS = 5
TCC_REST_SECONDS = 3
TCC_REPS_PER_GESTURE = 10  # legacy default; real-collection protocol now uses 15
TCC_SAMPLE_RATE_HZ = 1000


def _select_channel_columns(df, n_channels: int) -> list[str]:
    """Pick EMG channel column names from a DataFrame.

    Accepts both the ESP32 / TCC format (``CH1, CH2, ...``, 1-indexed uppercase)
    and the legacy format (``ch0, ch1, ...``, 0-indexed lowercase).
    """
    columns = list(df.columns)
    upper = [c for c in columns if c.upper().startswith("CH") and c.upper()[2:].isdigit()]
    if upper:
        # Sort by numeric suffix so CH10 doesn't come before CH2.
        upper.sort(key=lambda c: int(c.upper()[2:]))
        return upper[:n_channels]
    lower = [c for c in columns if c.startswith("ch") and c[2:].isdigit()]
    lower.sort(key=lambda c: int(c[2:]))
    return lower[:n_channels]


def _labels_from_protocol(
    n_samples: int,
    gesture_id: int,
    fs: int,
    *,
    n_reps: int = TCC_REPS_PER_GESTURE,
    gesture_seconds: float = TCC_GESTURE_SECONDS,
    rest_seconds: float = TCC_REST_SECONDS,
    transition_buffer_ms: float = 0.0,
) -> np.ndarray:
    """Derive per-sample labels from the TCC collection protocol.

    Each file holds ``(gesture_seconds + rest_seconds) × n_reps`` seconds.  The
    first block of every cycle is the gesture, the second is REST.

    If the real signal is slightly longer or shorter than the nominal protocol
    (small participant timing variations of seconds), the cycle length is
    scaled proportionally to fit the actual signal duration — preserving the
    gesture/rest *ratio* but absorbing absolute drift.  Scaling is clamped to
    [0.7, 1.4] to refuse implausible files.  ``transition_buffer_ms`` extends
    the REST label that many milliseconds into the gesture/rest boundaries,
    discarding samples close to transitions; downstream ``window_data`` already
    drops mixed-label windows (majority < 80 %), so this buffer is a safety
    margin for sub-second wobble within a repetition.
    """
    expected_total = n_reps * (gesture_seconds + rest_seconds) * fs
    if expected_total <= 0:
        return np.full(n_samples, int(Gesture.REST), dtype=np.int32)
    scale = float(np.clip(n_samples / expected_total, 0.7, 1.4))

    cycle_samples = (gesture_seconds + rest_seconds) * fs * scale
    gesture_samples = gesture_seconds * fs * scale
    buf = int(transition_buffer_ms * fs / 1000)

    labels = np.full(n_samples, int(Gesture.REST), dtype=np.int32)
    for rep in range(n_reps):
        g_start = int(rep * cycle_samples) + buf
        g_end = int(rep * cycle_samples + gesture_samples) - buf
        g_end = min(g_end, n_samples)
        if g_start < g_end:
            labels[g_start:g_end] = gesture_id
    return labels


def _labels_from_activity(
    emg: np.ndarray,
    gesture_id: int,
    fs: int,
    *,
    smoothing_ms: float = 300.0,
    rest_percentile: float = 25.0,
    active_percentile: float = 65.0,
    min_block_ms: float = 1500.0,
    transition_buffer_ms: float = 0.0,
) -> tuple[np.ndarray | None, dict]:
    """Detect gesture/rest from a smoothed mean-absolute-value envelope.

    Robust to small per-repetition timing variations because labels follow the
    *actual* signal energy rather than a rigid timeline.  Hysteresis (Schmitt
    trigger) prevents bouncing near the threshold.

    Returns ``(labels, info)``.  ``labels`` is None when the envelope does not
    show enough contrast between rest and gesture levels (e.g., for a placeholder
    file with similar variance throughout) — the caller can then fall back to
    the protocol-based labeling.  ``info`` carries diagnostics: detected number
    of gesture blocks, thresholds, contrast ratio.

    Parameters
    ----------
    emg : ndarray (n_samples, n_channels)
        Signal after DC removal.  Channel-mean of absolute value is used.
    smoothing_ms : float
        Length of the moving-average kernel applied to the rectified signal.
    rest_percentile, active_percentile : float
        Used to estimate the rest baseline and the active level.  62.5 % of the
        recording is expected to be gesture (5 s gesture / 8 s cycle), so the
        defaults (25 / 65) sit safely inside each population.
    min_block_ms : float
        Active blocks shorter than this are removed (treated as transient
        noise rather than a real gesture).
    transition_buffer_ms : float
        Samples within this distance from a detected transition are forced to
        REST to widen the safety margin.
    """
    if emg.size == 0:
        return None, {"reason": "empty_signal"}

    win = max(int(smoothing_ms * fs / 1000), 1)
    mav = np.mean(np.abs(emg), axis=1)
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.convolve(mav, kernel, mode="same")

    rest_level = float(np.percentile(env, rest_percentile))
    active_level = float(np.percentile(env, active_percentile))
    contrast = active_level / max(rest_level, 1e-9)
    if contrast < 1.5 or active_level - rest_level < 5.0:
        return None, {
            "reason": "insufficient_contrast",
            "rest_level": rest_level,
            "active_level": active_level,
            "contrast": contrast,
        }

    # Hysteresis thresholds: low (release) at 35 %, high (engage) at 65 %.
    h_high = rest_level + 0.65 * (active_level - rest_level)
    h_low = rest_level + 0.35 * (active_level - rest_level)

    labels = np.full(len(env), int(Gesture.REST), dtype=np.int32)
    active = False
    for i, v in enumerate(env):
        if active and v < h_low:
            active = False
        elif not active and v > h_high:
            active = True
        if active:
            labels[i] = gesture_id

    # Discard active blocks shorter than min_block_ms (likely noise transients).
    min_block = max(int(min_block_ms * fs / 1000), 1)
    is_active = labels == gesture_id
    if is_active.any():
        diff = np.diff(is_active.astype(np.int8))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1
        if is_active[0]:
            starts = np.insert(starts, 0, 0)
        if is_active[-1]:
            ends = np.append(ends, len(labels))
        for s, e in zip(starts, ends):
            if e - s < min_block:
                labels[s:e] = int(Gesture.REST)

    # Recount blocks after cleanup for diagnostics.
    is_active = labels == gesture_id
    diff = np.diff(is_active.astype(np.int8))
    n_blocks = int((diff == 1).sum() + (1 if is_active.size and is_active[0] else 0))

    if transition_buffer_ms > 0:
        buf = int(transition_buffer_ms * fs / 1000)
        # Erode active regions by `buf` on each side: walk through the label
        # array setting buffer samples around every transition to REST.
        transitions = np.where(np.diff(is_active.astype(np.int8)) != 0)[0] + 1
        for t in transitions:
            labels[max(0, t - buf): min(len(labels), t + buf)] = int(Gesture.REST)

    return labels, {
        "rest_level": rest_level,
        "active_level": active_level,
        "contrast": contrast,
        "n_blocks_detected": n_blocks,
        "envelope": env,
    }


def _build_labels(
    emg: np.ndarray,
    gesture_id: int,
    fs: int,
    *,
    label_strategy: str,
    n_reps: int,
    gesture_seconds: float,
    rest_seconds: float,
    transition_buffer_ms: float,
    activity_min_block_ms: float,
) -> tuple[np.ndarray, dict]:
    """Dispatch label generation according to ``label_strategy``.

    ``"protocol"`` — rigid timeline with proportional scaling.
    ``"activity"`` — RMS-envelope hysteresis.
    ``"auto"`` — activity first, fallback to protocol if the envelope has
    insufficient contrast or the detected number of blocks is implausible.
    """
    info: dict = {"strategy": label_strategy}
    if label_strategy in ("activity", "auto"):
        labels_act, act_info = _labels_from_activity(
            emg, gesture_id, fs,
            min_block_ms=activity_min_block_ms,
            transition_buffer_ms=transition_buffer_ms,
        )
        info.update(act_info)
        if labels_act is not None:
            n_detected = act_info.get("n_blocks_detected", 0)
            # Accept activity-based labels when block count is in a sensible
            # neighborhood of the expected count.  The tolerance is generous
            # because activity blocks may be merged or split by edge noise.
            if label_strategy == "activity" or (
                0.5 * n_reps <= n_detected <= 2.0 * n_reps
            ):
                info["used"] = "activity"
                return labels_act, info

    labels_proto = _labels_from_protocol(
        len(emg), gesture_id, fs,
        n_reps=n_reps, gesture_seconds=gesture_seconds,
        rest_seconds=rest_seconds,
        transition_buffer_ms=transition_buffer_ms,
    )
    info["used"] = "protocol"
    return labels_proto, info


def load_custom_subject(
    subject_dir,
    n_channels: int = 4,
    filter_emg: bool = False,
    window_ms: int = 256,
    overlap_pct: float = 0.75,
    sample_rate: int = TCC_SAMPLE_RATE_HZ,
    n_reps: int = TCC_REPS_PER_GESTURE,
    label_strategy: str = "auto",
    gesture_seconds: float = TCC_GESTURE_SECONDS,
    rest_seconds: float = TCC_REST_SECONDS,
    transition_buffer_ms: float = 250.0,
    activity_min_block_ms: float = 1500.0,
    return_label_info: bool = False,
) -> tuple[list[np.ndarray], np.ndarray] | tuple[list[np.ndarray], np.ndarray, dict]:
    """Load one TCC participant from ESP32 CSV files.

    One CSV per gesture, filename = gesture name (``punho_fechado.csv`` etc.).

    Parameters
    ----------
    subject_dir : str or Path
        Directory containing CSV files for one participant.
    n_channels : int
        Number of EMG channels (default 4 for ESP32).
    filter_emg : bool
        Whether to apply a digital bandpass filter.  Set to False for ESP32
        data, since the Sallen-Key analog stage already filters 20–500 Hz
        (`cap-metodologia.tex §Filtragem Passa-Banda`, Table 4.6).
    window_ms : int
        Window length in ms.
    overlap_pct : float
        Overlap fraction.
    sample_rate : int
        Sampling rate in Hz.  Overridden if ``info.json`` is present.
    n_reps : int
        Number of repetitions per gesture in the protocol.  Default 10 (legacy);
        real collections now use 15.
    label_strategy : str
        ``"auto"`` (default) — activity-first with protocol fallback;
        ``"protocol"`` — rigid timeline only (with proportional scaling);
        ``"activity"`` — RMS-envelope hysteresis only.
    gesture_seconds, rest_seconds : float
        Nominal protocol durations.  Used by the protocol strategy and as a
        prior to compute the expected total.
    transition_buffer_ms : float
        Samples within this distance of a label transition are forced to REST
        to absorb per-repetition wobble.  Set to 0 to disable.
    activity_min_block_ms : float
        Minimum duration of an active block in the activity strategy; shorter
        blocks are discarded as noise.
    return_label_info : bool
        If True, also return a dict mapping ``gesture_name -> diagnostics``
        (strategy used, envelope levels, detected block counts).

    Returns
    -------
    (X_windows, y_labels) or (X_windows, y_labels, info_dict)
    """
    import pandas as pd
    subject_dir = Path(subject_dir)
    info_path = subject_dir / "info.json"

    fs = sample_rate
    if info_path.exists():
        import json
        with open(info_path) as f:
            info = json.load(f)
        fs = info.get("taxa_amostragem_hz", fs)

    all_windows = []
    all_labels = []
    per_file_info: dict[str, dict] = {}

    csv_files = sorted(subject_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {subject_dir}")

    for csv_path in csv_files:
        stem = csv_path.stem.lower()
        gesture_id = None
        for name, gid in _GESTURE_FILENAME_MAP.items():
            if stem.startswith(name):
                gesture_id = gid
                break
        if gesture_id is None:
            continue  # skip unrecognized files

        df = pd.read_csv(csv_path)

        ch_cols = _select_channel_columns(df, n_channels)
        if not ch_cols:
            continue
        emg = df[ch_cols].values.astype(np.float64)  # (n_samples, n_channels)

        emg = remove_dc_offset(emg)

        if filter_emg:
            emg = bandpass_filter(emg, low=20, high=400, fs=fs)

        if "repeticao" in df.columns:
            rep = df["repeticao"].values
            labels = np.where(rep > 0, gesture_id, 0).astype(np.int32)
            per_file_info[stem] = {"strategy": label_strategy, "used": "repeticao_column"}
        else:
            labels, lbl_info = _build_labels(
                emg, gesture_id, fs,
                label_strategy=label_strategy, n_reps=n_reps,
                gesture_seconds=gesture_seconds, rest_seconds=rest_seconds,
                transition_buffer_ms=transition_buffer_ms,
                activity_min_block_ms=activity_min_block_ms,
            )
            per_file_info[stem] = lbl_info

        windows, win_labels = window_data(
            emg, labels, window_ms=window_ms, overlap_pct=overlap_pct, fs=fs,
        )
        all_windows.extend(windows)
        all_labels.extend(win_labels)

    if not all_windows:
        raise ValueError(f"No valid EMG data found in {subject_dir}")

    y_arr = np.array(all_labels, dtype=np.int32)
    if return_label_info:
        return all_windows, y_arr, per_file_info
    return all_windows, y_arr


def load_tcc_dataset(
    root_dir,
    participants: list[str] | None = None,
    n_channels: int = 4,
    filter_emg: bool = False,
    window_ms: int = 256,
    overlap_pct: float = 0.75,
    sample_rate: int = TCC_SAMPLE_RATE_HZ,
    n_reps: int = TCC_REPS_PER_GESTURE,
    label_strategy: str = "auto",
    transition_buffer_ms: float = 250.0,
    activity_min_block_ms: float = 1500.0,
) -> dict[str, tuple[list[np.ndarray], np.ndarray]]:
    """Load every participant under ``root_dir/<participant>/*.csv``.

    Returns a dict keyed by participant ID (``"P1"``, ``"P2"``, ...) with
    ``(X_windows, y_labels)`` tuples — same shape as the per-subject dict used
    by the NinaPro training notebook.  See :func:`load_custom_subject` for
    parameter semantics.
    """
    root_dir = Path(root_dir)
    if participants is None:
        participants = sorted(
            p.name for p in root_dir.iterdir()
            if p.is_dir() and p.name.upper().startswith("P") and p.name[1:].isdigit()
        )
    if not participants:
        raise FileNotFoundError(f"No participant directories in {root_dir}")

    data: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    for p in participants:
        subject_dir = root_dir / p
        if not subject_dir.exists():
            raise FileNotFoundError(f"Participant directory not found: {subject_dir}")
        X_win, y_lab = load_custom_subject(
            subject_dir,
            n_channels=n_channels, filter_emg=filter_emg,
            window_ms=window_ms, overlap_pct=overlap_pct,
            sample_rate=sample_rate, n_reps=n_reps,
            label_strategy=label_strategy,
            transition_buffer_ms=transition_buffer_ms,
            activity_min_block_ms=activity_min_block_ms,
        )
        data[p] = (X_win, y_lab)
    return data


# ---------------------------------------------------------------------------
# Class balancing
# ---------------------------------------------------------------------------

def balance_classes(
    X: np.ndarray,
    y: np.ndarray,
    method: str = "undersample",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Undersample majority classes to match median count of minority classes.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : ndarray of shape (n_samples,)
        Class labels.
    method : str
        Balancing method. Currently only ``"undersample"`` is supported.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_balanced, y_balanced : ndarrays with balanced class distribution.
    """
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)

    # Use median of non-REST classes as target count
    non_rest_counts = counts[classes != 0]
    if len(non_rest_counts) > 0:
        target_count = int(np.median(non_rest_counts))
    else:
        target_count = int(np.min(counts))

    balanced_idx = []
    for c in classes:
        idx = np.where(y == c)[0]
        if len(idx) > target_count:
            idx = rng.choice(idx, target_count, replace=False)
        balanced_idx.append(idx)

    all_idx = np.concatenate(balanced_idx)
    rng.shuffle(all_idx)
    return X[all_idx], y[all_idx]


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------

def window_data(
    emg: np.ndarray,
    labels: np.ndarray,
    window_ms: int = 256,
    overlap_pct: float = 0.75,
    fs: int = 200,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Segment continuous EMG into overlapping windows.

    Parameters
    ----------
    emg : ndarray (n_samples, n_channels)
    labels : ndarray (n_samples,)
        Per-sample gesture labels.
    window_ms : int
        Window duration in milliseconds.
    overlap_pct : float
        Fraction of overlap between consecutive windows.
    fs : int
        Sampling rate in Hz.

    Returns
    -------
    X_windows : list of ndarray, each (n_channels, window_size)
    y_labels : ndarray of ints, majority-vote label per window.
    """
    win_size = int(window_ms * fs / 1000)
    step = int(win_size * (1 - overlap_pct))
    if step < 1:
        step = 1

    n_samples = emg.shape[0]
    X_windows: list[np.ndarray] = []
    y_list: list[int] = []

    for start in range(0, n_samples - win_size + 1, step):
        end = start + win_size
        segment = emg[start:end]                # (win_size, n_ch)
        seg_labels = labels[start:end]

        # Majority-vote label
        counts = np.bincount(seg_labels.astype(int), minlength=NUM_GESTURES)
        label = int(np.argmax(counts))

        # Skip windows that span a gesture transition (majority < 80%)
        if counts[label] < 0.8 * win_size:
            continue

        X_windows.append(segment.T)             # -> (n_ch, win_size)
        y_list.append(label)

    return X_windows, np.array(y_list, dtype=int)


# ---------------------------------------------------------------------------
# NinaPro DB5 loader
# ---------------------------------------------------------------------------

def _load_mat_file(mat_path: Path, n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Load a single NinaPro .mat file and return (emg, restimulus)."""
    mat = loadmat(str(mat_path))
    emg = np.asarray(mat["emg"], dtype=np.float64)[:, :n_channels]
    restimulus = np.asarray(mat["restimulus"], dtype=np.float64).ravel()
    return emg, restimulus


def _map_stimuli_to_gestures(
    restimulus: np.ndarray,
    exercise: int,
    gesture_mapping: dict,
) -> np.ndarray:
    """Map NinaPro stimulus IDs to our Gesture enum values.

    Returns an array of the same length as *restimulus* with mapped IDs.
    Samples whose stimulus does not correspond to any target gesture are
    set to -1 and should be discarded later.
    """
    # Build reverse map: (exercise, stimulus) -> gesture_id
    reverse: dict[tuple[int, int], int] = {}
    for gesture, (ex, stim) in gesture_mapping.items():
        if ex is None:
            # REST: stimulus 0 appears in every exercise
            continue
        g_id = int(gesture)
        reverse[(ex, stim)] = g_id

    mapped = np.full_like(restimulus, -1, dtype=int)
    # REST: stimulus == 0 regardless of exercise
    mapped[restimulus == 0] = int(Gesture.REST)

    for (ex, stim), g_id in reverse.items():
        if ex == exercise:
            mapped[restimulus == stim] = g_id

    return mapped


def load_ninapro_subject(
    subject_dir: str | Path,
    n_channels: int = 8,
    gesture_mapping: Optional[dict] = None,
    filter_emg: bool = True,
    window_ms: int = 256,
    overlap_pct: float = 0.75,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Load one NinaPro DB5 subject, filter, window, and return features-ready data.

    Parameters
    ----------
    subject_dir : path
        Directory containing S{n}_E{2,3}_A1.mat files.
    n_channels : int
        Number of EMG channels to use (first *n_channels* columns).
    gesture_mapping : dict, optional
        Gesture -> (exercise, stimulus) mapping.  Defaults to
        ``NINAPRO_DB5_MAPPING``.
    filter_emg : bool
        Whether to apply a 20-400 Hz bandpass filter.
    window_ms : int
        Window length in ms.
    overlap_pct : float
        Overlap fraction.

    Returns
    -------
    X_windows : list of ndarray (n_channels, win_size)
    y_labels : ndarray of ints
    """
    subject_dir = Path(subject_dir)
    if not subject_dir.exists():
        raise FileNotFoundError(
            f"NinaPro subject directory not found: {subject_dir}\n"
            "Download NinaPro DB5 and place .mat files under "
            "simulator/data/ninapro/1000116/s<N>/"
        )

    if gesture_mapping is None:
        gesture_mapping = NINAPRO_DB5_MAPPING

    fs = 200  # DB5 native rate

    all_windows: list[np.ndarray] = []
    all_labels: list[int] = []

    # We need exercises 2 and 3 (E1 has basic finger movements not in our set)
    for exercise in (2, 3):
        # Find matching .mat file (case-insensitive glob)
        pattern = f"*_E{exercise}_A1.mat"
        matches = sorted(subject_dir.glob(pattern))
        if not matches:
            # Try uppercase S
            pattern_upper = f"S*_E{exercise}_A1.mat"
            matches = sorted(subject_dir.glob(pattern_upper))
        if not matches:
            continue

        mat_path = matches[0]
        emg, restimulus = _load_mat_file(mat_path, n_channels)

        # Map NinaPro stimuli to our gesture IDs
        mapped = _map_stimuli_to_gestures(restimulus, exercise, gesture_mapping)

        # Keep only samples that map to a known gesture
        valid = mapped >= 0
        emg = emg[valid]
        mapped = mapped[valid]

        if len(emg) == 0:
            continue

        # Bandpass filter (20-400 Hz, clamped to Nyquist)
        if filter_emg:
            emg = bandpass_filter(emg, low=20, high=400, fs=fs)

        # Window
        windows, labels = window_data(
            emg, mapped, window_ms=window_ms, overlap_pct=overlap_pct, fs=fs,
        )
        all_windows.extend(windows)
        all_labels.extend(labels.tolist())

    if not all_windows:
        raise RuntimeError(
            f"No valid windows extracted from {subject_dir}. "
            "Check that E2/E3 .mat files exist and contain the expected stimuli."
        )

    return all_windows, np.array(all_labels, dtype=int)


# ---------------------------------------------------------------------------
# Feature extraction wrapper
# ---------------------------------------------------------------------------

def extract_features(
    X_windows: list[np.ndarray],
    feature_set: str = "td9",
    **extractor_kwargs,
) -> np.ndarray:
    """Extract features from a list of EMG windows.

    Parameters
    ----------
    X_windows : list of ndarray (n_channels, window_size)
    feature_set : str
        ``"td4"``, ``"td9"``, or ``"huang"``.

    Returns
    -------
    ndarray of shape (N, n_channels * n_features_per_channel)
    """
    extractor = create_extractor(feature_set, **extractor_kwargs)
    features = [extractor.extract(w) for w in X_windows]
    return np.array(features, dtype=np.float64)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _apply_thesis_style():
    """Set matplotlib rcParams for thesis-quality figures."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    })


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str = "",
    save_path: Optional[str | Path] = None,
    ax=None,
    normalize: bool = True,
    cmap: str = "Blues",
):
    """Plot a confusion matrix as a seaborn heatmap.

    Parameters
    ----------
    y_true, y_pred : array-like
    class_names : list of str
        Labels for each class (in order of class indices).
    title : str
        Plot title.
    save_path : path, optional
        If given, save figure to this path.
    ax : matplotlib Axes, optional
        If given, draw on this axes.
    normalize : bool
        If True, normalize rows to show percentages.
    cmap : str
        Colormap name.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    _apply_thesis_style()

    if normalize:
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        fmt = ".1%"
    else:
        cm = confusion_matrix(y_true, y_pred)
        fmt = "d"

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 10},
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Verdadeiro")
    if title:
        ax.set_title(title)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return ax


def plot_metrics_comparison(
    results_dict: dict,
    save_path: Optional[str | Path] = None,
):
    """Grouped bar chart comparing accuracy, balanced accuracy, and macro-F1.

    Parameters
    ----------
    results_dict : dict
        ``{classifier_name: {"accuracy": float, "balanced_accuracy": float, "f1_macro": float, ...}}``
    save_path : path, optional
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style()

    classifiers = list(results_dict.keys())
    accuracy = [results_dict[c]["accuracy"] for c in classifiers]
    bal_acc = [results_dict[c].get("balanced_accuracy", 0) for c in classifiers]
    f1 = [results_dict[c]["f1_macro"] for c in classifiers]

    x = np.arange(len(classifiers))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width, accuracy, width, label="Acuracia", color="#4C72B0")
    bars2 = ax.bar(x, bal_acc, width, label="Acuracia Balanceada", color="#55A868")
    bars3 = ax.bar(x + width, f1, width, label="F1 Macro", color="#DD8452")

    ax.set_ylabel("Valor")
    ax.set_title("Comparacao de Classificadores")
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers)
    ax.set_ylim(0, 1.05)
    ax.legend()

    # Value labels on bars
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig, ax


def plot_per_class_f1(
    results_dict: dict,
    class_names: list[str],
    save_path: Optional[str | Path] = None,
):
    """Grouped bar chart of per-class F1 scores across classifiers.

    Parameters
    ----------
    results_dict : dict
        ``{classifier_name: {"f1_per_class": array-like of floats}}``
    class_names : list of str
    save_path : path, optional
    """
    import matplotlib.pyplot as plt

    _apply_thesis_style()

    classifiers = list(results_dict.keys())
    n_classes = len(class_names)
    n_clf = len(classifiers)

    x = np.arange(n_classes)
    width = 0.8 / n_clf
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, clf_name in enumerate(classifiers):
        f1_vals = results_dict[clf_name]["f1_per_class"]
        offset = (i - n_clf / 2 + 0.5) * width
        bars = ax.bar(x + offset, f1_vals, width, label=clf_name,
                       color=colors[i % len(colors)])
        # Add value labels on bars
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    ax.set_ylabel("F1-Score")
    ax.set_title("F1 por Classe e Classificador")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    # Legend below the axes (avoid overlapping the value labels on top of bars)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
              ncol=len(classifiers), frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig, ax


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------

def save_model_bundle(
    model,
    scaler,
    feature_set: str,
    n_channels: int,
    gesture_map: dict,
    path: str | Path,
    sample_rate: int | None = None,
    filter_enabled: bool | None = None,
    dataset_name: str = "",
):
    """Save a trained model with metadata as a single joblib bundle.

    The bundle is a dict with keys:
        model, scaler, feature_set, n_channels, gesture_map,
        n_gestures, gesture_names, sample_rate, filter_enabled, dataset_name.

    The last three fields let the simulator validate that a bundle is being
    used with a matching pipeline configuration (e.g., an 8ch/200 Hz NinaPro
    model is not accidentally loaded for 4ch/1 kHz hardware input).
    """
    import joblib

    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_set": feature_set,
        "n_channels": n_channels,
        "gesture_map": {int(k): v for k, v in gesture_map.items()},
        "n_gestures": NUM_GESTURES,
        "gesture_names": {int(k): v for k, v in GESTURE_NAMES.items()},
        "sample_rate": sample_rate,
        "filter_enabled": filter_enabled,
        "dataset_name": dataset_name,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: str | Path) -> dict:
    """Load a bundled model dict saved by ``save_model_bundle``.

    Returns the dict with keys: model, scaler, feature_set, n_channels, etc.
    """
    import joblib

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(
            f"File at {path} is not a valid model bundle. "
            "Expected a dict with at least a 'model' key."
        )
    return bundle
