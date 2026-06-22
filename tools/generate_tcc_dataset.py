"""Generate placeholder TCC dataset that mirrors the real collection protocol.

Protocol (per the thesis methodology, `cap-metodologia.tex §Protocolo de Coleta`):
- 4 channels @ 1 kHz (ESP32 hardware, post analog filtering)
- 10 repetitions per gesture, each rep = 5 s active + 3 s rest = 8 s
- Total file duration: 80 s = 80 000 samples
- One CSV per (participant, gesture) with columns:
    timestamp_us, CH1, CH2, CH3, CH4

Channel mapping (matches the protocol diagram):
    CH1 → Flexor superficial dos dedos
    CH2 → Flexor radial do carpo
    CH3 → Extensor comum dos dedos
    CH4 → Extensor ulnar do carpo

Usage:
    python3 simulator/tools/generate_tcc_dataset.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "simulator" / "data" / "tcc_dataset"

SAMPLE_RATE_HZ = 1000
GESTURE_SECONDS = 5
REST_SECONDS = 3
REPS_PER_GESTURE = 10
TOTAL_SECONDS = REPS_PER_GESTURE * (GESTURE_SECONDS + REST_SECONDS)  # 80 s
TOTAL_SAMPLES = TOTAL_SECONDS * SAMPLE_RATE_HZ                       # 80 000
TIMESTAMP_START_US = 3625  # matches `exemplo_coleta_aleatoria.csv`
TIMESTAMP_STEP_US = 1000

PARTICIPANTS = ["P1", "P2"]

# Maps filename stem → 4-channel mean activation level [0, 1].
# REST is not a separate file (it appears in the 3 s gaps of every gesture file).
ACTIVATION_PER_GESTURE: dict[str, np.ndarray] = {
    "punho_fechado":  np.array([0.90, 0.85, 0.10, 0.15], dtype=np.float32),
    "mao_aberta":     np.array([0.10, 0.10, 0.90, 0.80], dtype=np.float32),
    "pinca":          np.array([0.70, 0.60, 0.30, 0.20], dtype=np.float32),
    "apontar":        np.array([0.40, 0.30, 0.60, 0.25], dtype=np.float32),
    "polegar_cima":   np.array([0.65, 0.45, 0.15, 0.15], dtype=np.float32),
    "abducao_dedos":  np.array([0.15, 0.10, 0.70, 0.60], dtype=np.float32),
}

REST_ACTIVATION = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)

# Per-participant amplitude scale: simulates inter-subject variability
# (skin impedance, electrode placement, subcutaneous tissue thickness).
PARTICIPANT_GAIN = {"P1": 1.0, "P2": 0.85}


def _generate_segment(
    activation: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    base_amp: float = 250.0,
) -> np.ndarray:
    """Synthesize one segment of EMG-like signal (one state: gesture or rest).

    Returns array of shape (n_samples, 4) with int16 ADC-like values.
    The signal is a sum of band-limited Gaussian noise and motor-unit-like
    sinusoidal bursts whose amplitude scales with `activation` per channel.
    """
    t = np.arange(n_samples) / SAMPLE_RATE_HZ
    out = np.zeros((n_samples, 4), dtype=np.float32)

    for ch in range(4):
        amp = float(activation[ch]) * base_amp

        # Background Gaussian noise
        signal = rng.normal(0.0, amp * 0.3, size=n_samples)

        # Motor-unit-like bursts (number scales with activation)
        n_bursts = max(1, int(activation[ch] * 15))
        for _ in range(n_bursts):
            freq = rng.uniform(20.0, 200.0)
            phase = rng.uniform(0.0, 2 * np.pi)
            burst_amp = rng.uniform(0.1, 0.5) * amp
            signal += burst_amp * np.sin(2 * np.pi * freq * t + phase)

        out[:, ch] = signal

    return np.round(out).astype(np.int32)


def _generate_gesture_file(
    gesture_name: str,
    participant: str,
    seed: int,
) -> pd.DataFrame:
    """Generate one full CSV (80 s = 80 000 samples) for one (participant, gesture)."""
    rng = np.random.default_rng(seed)
    gain = PARTICIPANT_GAIN[participant]

    gesture_activation = ACTIVATION_PER_GESTURE[gesture_name] * gain
    rest_activation = REST_ACTIVATION * gain

    n_gesture = GESTURE_SECONDS * SAMPLE_RATE_HZ  # 5000
    n_rest = REST_SECONDS * SAMPLE_RATE_HZ        # 3000

    channels = np.empty((TOTAL_SAMPLES, 4), dtype=np.int32)
    cursor = 0
    for _ in range(REPS_PER_GESTURE):
        channels[cursor:cursor + n_gesture] = _generate_segment(
            gesture_activation, n_gesture, rng,
        )
        cursor += n_gesture
        channels[cursor:cursor + n_rest] = _generate_segment(
            rest_activation, n_rest, rng,
        )
        cursor += n_rest

    assert cursor == TOTAL_SAMPLES

    timestamps = TIMESTAMP_START_US + TIMESTAMP_STEP_US * np.arange(TOTAL_SAMPLES, dtype=np.int64)
    return pd.DataFrame({
        "timestamp_us": timestamps,
        "CH1": channels[:, 0],
        "CH2": channels[:, 1],
        "CH3": channels[:, 2],
        "CH4": channels[:, 3],
    })


def main() -> None:
    base_seed = 42
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for p_idx, participant in enumerate(PARTICIPANTS):
        p_dir = OUTPUT_DIR / participant
        p_dir.mkdir(exist_ok=True)

        for g_idx, gesture in enumerate(ACTIVATION_PER_GESTURE):
            seed = base_seed + 100 * p_idx + g_idx
            df = _generate_gesture_file(gesture, participant, seed)
            out_path = p_dir / f"{gesture}.csv"
            df.to_csv(out_path, index=False)
            print(f"  {out_path.relative_to(PROJECT_ROOT)}: {len(df):,} samples")

    print(
        f"\nGenerated {len(PARTICIPANTS)} participants × {len(ACTIVATION_PER_GESTURE)} "
        f"gestures = {len(PARTICIPANTS) * len(ACTIVATION_PER_GESTURE)} files at {OUTPUT_DIR}",
    )
    print(
        f"Each file: {TOTAL_SAMPLES:,} samples = {TOTAL_SECONDS} s "
        f"({REPS_PER_GESTURE} reps × ({GESTURE_SECONDS} s gesture + {REST_SECONDS} s rest))",
    )


if __name__ == "__main__":
    main()
