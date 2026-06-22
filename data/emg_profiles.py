"""Synthetic EMG activation profiles per gesture per channel."""

import numpy as np

NUM_CHANNELS = 4

# Rows = gestures (0-6), Cols = channels (0-3).
# Values are mean activation levels [0, 1].
# Ch0: Flexor Superficialis Digitorum (finger flexion)
# Ch1: Flexor Carpi Radialis (wrist flexion)
# Ch2: Extensor Communis Digitorum (finger extension)
# Ch3: Extensor Carpi Ulnaris (wrist extension)

ACTIVATION_PROFILES = np.array([
    # REST
    [0.05, 0.05, 0.05, 0.05],
    # FIST
    [0.90, 0.85, 0.10, 0.15],
    # OPEN_HAND
    [0.10, 0.10, 0.90, 0.80],
    # PINCH
    [0.70, 0.60, 0.30, 0.20],
    # POINT
    [0.40, 0.30, 0.60, 0.25],
    # THUMBS_UP (other fingers flexed, thumb via ext. pollicis)
    [0.65, 0.45, 0.15, 0.15],
    # FINGER_ABDUCTION (extend + spread via interossei)
    [0.15, 0.10, 0.70, 0.60],
], dtype=np.float32)

CHANNEL_NAMES = [
    "Flexor Sup. Digitorum",
    "Flexor Carpi Radialis",
    "Ext. Communis Digitorum",
    "Ext. Carpi Ulnaris",
]

# 8-channel Myo armband layout (approximate mapping around forearm circumference)
NINAPRO_CHANNEL_NAMES = [
    "Flexor Dig. Sup.",
    "Flexor Carpi Rad.",
    "Brachioradialis",
    "Ext. Carpi Rad.",
    "Ext. Digitorum",
    "Ext. Carpi Uln.",
    "Flexor Carpi Uln.",
    "Palmaris Longus",
]

# 8-channel activation profiles for NinaPro Myo armband simulation.
# Channels 0-1: flexor group (ventral), 2-3: lateral, 4-5: extensor (dorsal), 6-7: medial
ACTIVATION_PROFILES_8CH = np.array([
    # REST
    [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    # FIST
    [0.90, 0.85, 0.50, 0.15, 0.10, 0.15, 0.80, 0.75],
    # OPEN_HAND
    [0.10, 0.10, 0.40, 0.80, 0.90, 0.75, 0.10, 0.15],
    # PINCH
    [0.70, 0.55, 0.35, 0.25, 0.30, 0.20, 0.50, 0.55],
    # POINT
    [0.40, 0.30, 0.35, 0.55, 0.60, 0.25, 0.35, 0.30],
    # THUMBS_UP
    [0.65, 0.45, 0.40, 0.20, 0.15, 0.15, 0.55, 0.50],
    # FINGER_ABDUCTION
    [0.15, 0.10, 0.45, 0.65, 0.70, 0.55, 0.20, 0.15],
], dtype=np.float32)
