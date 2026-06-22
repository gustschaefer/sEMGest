"""Classifiers: generic sklearn wrapper and RMS-distance dummy fallback."""

from abc import ABC, abstractmethod
import numpy as np
from pathlib import Path

from simulator.data.gestures import Gesture, NUM_GESTURES


class Classifier(ABC):
    """Base class for gesture classifiers."""

    @abstractmethod
    def predict(self, features: np.ndarray,
                rms_per_channel: np.ndarray | None = None) -> tuple[int, float]:
        """Predict gesture from features.

        Returns (gesture_id, confidence).
        """

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @property
    def model_name(self) -> str:
        return self.__class__.__name__


class SklearnClassifier(Classifier):
    """Wraps any scikit-learn classifier loaded from a .joblib file.

    Supports both plain sklearn models and bundled dicts with metadata:
        {'model': ..., 'scaler': ..., 'feature_set': ..., 'n_channels': ...}
    """

    # Short display names for common sklearn classifiers
    _DISPLAY_NAMES = {
        "SVC": "SVM-RBF",
        "LinearSVC": "SVM-Linear",
        "LinearDiscriminantAnalysis": "LDA",
        "RandomForestClassifier": "Random Forest",
    }

    def __init__(self, model_path: str = ""):
        self.model = None
        self.scaler = None
        self.metadata: dict = {}
        if model_path and Path(model_path).exists():
            self.load(model_path)

    def load(self, path: str):
        import joblib
        loaded = joblib.load(path)
        if isinstance(loaded, dict) and 'model' in loaded:
            self.model = loaded['model']
            self.scaler = loaded.get('scaler')
            self.metadata = loaded
        else:
            self.model = loaded
            self.metadata = {}

    def predict(self, features: np.ndarray,
                rms_per_channel: np.ndarray | None = None) -> tuple[int, float]:
        if self.model is None:
            raise RuntimeError("No model loaded.")

        features_2d = features.reshape(1, -1)

        if self.scaler is not None:
            features_2d = self.scaler.transform(features_2d)

        gesture_id = int(self.model.predict(features_2d)[0])

        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(features_2d)[0]
            confidence = float(proba[gesture_id]) if gesture_id < len(proba) else 0.5
        else:
            confidence = 0.8

        return gesture_id, confidence

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def model_name(self) -> str:
        if self.model is None:
            return "None"
        cls_name = type(self.model).__name__
        return self._DISPLAY_NAMES.get(cls_name, cls_name)


class DummyClassifier(Classifier):
    """RMS-distance classifier using activation profiles. No training needed."""

    def __init__(self, n_channels: int = 4):
        from simulator.data.emg_profiles import ACTIVATION_PROFILES, ACTIVATION_PROFILES_8CH
        if n_channels <= 4:
            self.profiles = ACTIVATION_PROFILES
        else:
            self.profiles = ACTIVATION_PROFILES_8CH

    def predict(self, features: np.ndarray,
                rms_per_channel: np.ndarray | None = None) -> tuple[int, float]:
        if rms_per_channel is not None and len(rms_per_channel) > 0:
            rms = rms_per_channel
        else:
            return int(Gesture.REST), 0.5

        n_ch = min(len(rms), self.profiles.shape[1])
        rms = rms[:n_ch]
        profiles = self.profiles[:, :n_ch]

        rms_sum = rms.sum()
        if rms_sum > 1e-6:
            rms_norm = rms / rms_sum
        else:
            return int(Gesture.REST), 0.95

        profiles_norm = profiles / (profiles.sum(axis=1, keepdims=True) + 1e-8)
        distances = np.sqrt(np.sum((profiles_norm - rms_norm) ** 2, axis=1))

        inv_dist = 1.0 / (distances + 1e-6)
        confidence_scores = inv_dist / inv_dist.sum()

        gesture_id = int(np.argmax(confidence_scores))
        confidence = float(confidence_scores[gesture_id])
        return gesture_id, confidence

    @property
    def is_loaded(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "Dummy (RMS)"
