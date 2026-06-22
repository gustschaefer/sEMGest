"""Gesture definitions: enum, display names, joint angles, and NinaPro DB5 mapping."""

from enum import IntEnum
import numpy as np


class Gesture(IntEnum):
    REST = 0
    FIST = 1
    OPEN_HAND = 2
    PINCH = 3
    POINT = 4
    THUMBS_UP = 5
    FINGER_ABDUCTION = 6


GESTURE_NAMES = {
    Gesture.REST: "Repouso",
    Gesture.FIST: "Punho Fechado",
    Gesture.OPEN_HAND: "Mao Aberta",
    Gesture.PINCH: "Pinca",
    Gesture.POINT: "Apontar",
    Gesture.THUMBS_UP: "Polegar Cima",
    Gesture.FINGER_ABDUCTION: "Abducao Dedos",
}

NUM_GESTURES = len(Gesture)

# NinaPro DB5 mapping: Gesture -> (exercise_number, stimulus_id)
# REST uses stimulus 0 in any exercise (exercise=None).
NINAPRO_DB5_MAPPING = {
    Gesture.REST: (None, 0),
    Gesture.FIST: (2, 6),              # E2 stim 6: fingers flexed in fist
    Gesture.OPEN_HAND: (2, 8),         # E2 stim 8: adduction of extended fingers
    Gesture.PINCH: (3, 14),            # E3 stim 14: prismatic pinch
    Gesture.POINT: (2, 7),             # E2 stim 7: pointing index
    Gesture.THUMBS_UP: (2, 1),         # E2 stim 1: thumb up
    Gesture.FINGER_ABDUCTION: (2, 5),  # E2 stim 5: abduction of all fingers
}

# Joint angles per gesture: dict mapping Gesture -> dict of finger -> (MCP, PIP, DIP) in degrees.
# Positive angles = flexion (curling inward).

POSE_ANGLES = {
    Gesture.REST: {
        "thumb":  (15, 10),        # 2 phalanges (MCP, IP)
        "index":  (20, 15, 10),
        "middle": (20, 15, 10),
        "ring":   (25, 15, 10),
        "pinky":  (25, 15, 10),
    },
    Gesture.FIST: {
        "thumb":  (60, 50),
        "index":  (90, 90, 80),
        "middle": (90, 90, 80),
        "ring":   (90, 90, 80),
        "pinky":  (90, 90, 80),
    },
    Gesture.OPEN_HAND: {
        "thumb":  (0, 0),
        "index":  (0, 0, 0),
        "middle": (0, 0, 0),
        "ring":   (0, 0, 0),
        "pinky":  (0, 0, 0),
    },
    Gesture.PINCH: {
        "thumb":  (60, 45),
        "index":  (65, 55, 40),
        "middle": (15, 10, 5),
        "ring":   (15, 10, 5),
        "pinky":  (15, 10, 5),
    },
    Gesture.POINT: {
        "thumb":  (50, 40),
        "index":  (0, 0, 0),
        "middle": (90, 90, 80),
        "ring":   (90, 90, 80),
        "pinky":  (90, 90, 80),
    },
    Gesture.THUMBS_UP: {
        "thumb":  (0, 0),
        "index":  (90, 90, 80),
        "middle": (90, 90, 80),
        "ring":   (90, 90, 80),
        "pinky":  (90, 90, 80),
    },
    Gesture.FINGER_ABDUCTION: {
        "thumb":  (0, 0),
        "index":  (0, 0, 0),
        "middle": (0, 0, 0),
        "ring":   (0, 0, 0),
        "pinky":  (0, 0, 0),
    },
}

# MCP abduction angles (lateral finger spread) per gesture.
# Only gestures with non-zero spread need entries here.
ABDUCTION_ANGLES = {
    Gesture.PINCH: {
        "thumb": -30,
        "index": 5,
        "middle": 0,
        "ring": 0,
        "pinky": 0,
    },
    Gesture.THUMBS_UP: {
        "thumb": -40,
        "index": 0,
        "middle": 0,
        "ring": 0,
        "pinky": 0,
    },
    Gesture.FINGER_ABDUCTION: {
        "thumb": -25,
        "index": -12,
        "middle": 0,
        "ring": 12,
        "pinky": 20,
    },
}

FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


def get_pose_array(gesture: Gesture) -> np.ndarray:
    """Return flexion angles as (5, 3) array: [finger][joint] in degrees.

    Thumb has 2 phalanges (MCP, IP); padded with 0 to keep shape (5, 3).
    """
    pose = POSE_ANGLES[gesture]
    rows = []
    for f in FINGER_NAMES:
        angles = list(pose[f])
        while len(angles) < 3:
            angles.append(0.0)  # pad thumb to 3
        rows.append(angles)
    return np.array(rows, dtype=np.float32)


def get_abduction_array(gesture: Gesture) -> np.ndarray:
    """Return MCP abduction angles as (5,) array in degrees."""
    if gesture in ABDUCTION_ANGLES:
        abd = ABDUCTION_ANGLES[gesture]
        return np.array([abd[f] for f in FINGER_NAMES], dtype=np.float32)
    return np.zeros(5, dtype=np.float32)
