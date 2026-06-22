"""EMG feature extraction: TD4, TD9, and Huang-extended time-domain feature sets.

TD4: {MFL, MSR, WAMP, LS} — 4 features/channel (Phinyomark et al. 2018)
TD9: {LS, MFL, MSR, WAMP, ZC, RMS, IAV, DASDV, VAR} — 9 features/channel (Mendes Jr. et al. 2023)
Huang: {MAV, WL, ZC, SSC, RMS, AR1-6, MFL, MSR, WAMP} — 14 features/channel (legacy)
"""

from abc import ABC, abstractmethod
import numpy as np


class FeatureExtractor(ABC):
    """Base class for EMG feature extractors."""

    @abstractmethod
    def extract(self, window: np.ndarray) -> np.ndarray:
        """Extract features from window (n_channels, window_size) -> flat array."""

    @property
    @abstractmethod
    def n_features_per_channel(self) -> int: ...

    @property
    @abstractmethod
    def feature_names(self) -> list[str]: ...


# ---------------------------------------------------------------------------
# Shared feature functions
# ---------------------------------------------------------------------------

def _mfl(x: np.ndarray) -> float:
    """Maximum Fractal Length: log10(sqrt(sum(diff(x)^2)))."""
    if len(x) < 2:
        return 0.0
    diff_sq = np.sum(np.diff(x) ** 2)
    return np.log10(np.sqrt(diff_sq)) if diff_sq > 0 else 0.0


def _msr(x: np.ndarray) -> float:
    """Mean value of Square Root: (mean(sqrt(|x|)))^2."""
    return float(np.mean(np.sqrt(np.abs(x))) ** 2)


def _wamp(x: np.ndarray, threshold: float = 0.05) -> float:
    """Willison Amplitude: count of |diff(x)| >= threshold."""
    if len(x) < 2:
        return 0.0
    return float(np.sum(np.abs(np.diff(x)) >= threshold))


def _l_scale(x: np.ndarray) -> float:
    """L-Scale (2nd L-moment): (2/(N(N-1))) * sum((2i - N + 1) * x_sorted[i])."""
    n = len(x)
    if n < 2:
        return 0.0
    x_sorted = np.sort(x)
    i = np.arange(n, dtype=np.float64)
    weights = (2.0 * i - n + 1) / (n * (n - 1))
    return float(np.sum(weights * x_sorted))


def _zero_crossings(x: np.ndarray, threshold: float = 0.02) -> float:
    """Zero Crossings with amplitude threshold."""
    n = len(x)
    if n < 2:
        return 0.0
    count = 0
    for i in range(n - 1):
        if (x[i] > 0 and x[i + 1] < 0) or (x[i] < 0 and x[i + 1] > 0):
            if abs(x[i] - x[i + 1]) >= threshold:
                count += 1
    return float(count)


def _rms(x: np.ndarray) -> float:
    """Root Mean Square."""
    return float(np.sqrt(np.mean(x ** 2)))


def _iav(x: np.ndarray) -> float:
    """Integral of Absolute Value: sum(|x|)."""
    return float(np.sum(np.abs(x)))


def _dasdv(x: np.ndarray) -> float:
    """Difference Absolute Standard Deviation Value: sqrt((1/(N-1)) * sum(diff(x)^2))."""
    n = len(x)
    if n < 2:
        return 0.0
    return float(np.sqrt(np.sum(np.diff(x) ** 2) / (n - 1)))


def _var(x: np.ndarray) -> float:
    """Variance of EMG signal: (1/(N-1)) * sum(x^2)."""
    n = len(x)
    if n < 2:
        return 0.0
    return float(np.sum(x ** 2) / (n - 1))


# ---------------------------------------------------------------------------
# TD4: 4 features/channel — Phinyomark et al. 2018
# ---------------------------------------------------------------------------

class TD4Extractor(FeatureExtractor):
    """TD4: {MFL, MSR, WAMP, LS} — optimized for low-rate wearable sensors."""

    def __init__(self, wamp_threshold: float = 0.05):
        self.wamp_threshold = wamp_threshold

    def extract(self, window: np.ndarray) -> np.ndarray:
        parts = []
        for ch in range(window.shape[0]):
            x = window[ch]
            parts.append(np.array([
                _mfl(x), _msr(x), _wamp(x, self.wamp_threshold), _l_scale(x),
            ], dtype=np.float64))
        return np.concatenate(parts)

    @property
    def n_features_per_channel(self) -> int:
        return 4

    @property
    def feature_names(self) -> list[str]:
        return ["MFL", "MSR", "WAMP", "LS"]


# ---------------------------------------------------------------------------
# TD9: 9 features/channel — Mendes Jr. et al. 2023 / Phinyomark et al. 2018
# ---------------------------------------------------------------------------

class TD9Extractor(FeatureExtractor):
    """TD9: {LS, MFL, MSR, WAMP, ZC, RMS, IAV, DASDV, VAR} — 9 features/channel.

    Reference: Mendes Jr. et al. (2023), Table from Phinyomark et al. (2018).
    TD9 = TD4 + {ZC, RMS, IAV, DASDV, VAR}.
    """

    def __init__(self, wamp_threshold: float = 0.05, zc_threshold: float = 0.02):
        self.wamp_threshold = wamp_threshold
        self.zc_threshold = zc_threshold

    def extract(self, window: np.ndarray) -> np.ndarray:
        parts = []
        for ch in range(window.shape[0]):
            x = window[ch]
            parts.append(np.array([
                _l_scale(x),
                _mfl(x),
                _msr(x),
                _wamp(x, self.wamp_threshold),
                _zero_crossings(x, self.zc_threshold),
                _rms(x),
                _iav(x),
                _dasdv(x),
                _var(x),
            ], dtype=np.float64))
        return np.concatenate(parts)

    @property
    def n_features_per_channel(self) -> int:
        return 9

    @property
    def feature_names(self) -> list[str]:
        return ["LS", "MFL", "MSR", "WAMP", "ZC", "RMS", "IAV", "DASDV", "VAR"]


# ---------------------------------------------------------------------------
# Huang Extended: 14 features/channel — legacy set (MAV, WL, ZC, SSC, RMS, AR1-6, MFL, MSR, WAMP)
# ---------------------------------------------------------------------------

class HuangExtendedExtractor(FeatureExtractor):
    """Huang extended set: 14 features/channel (legacy, kept for backward compat)."""

    def __init__(self, zc_threshold: float = 0.02, ssc_threshold: float = 0.02,
                 wamp_threshold: float = 0.05, ar_order: int = 6):
        self.zc_threshold = zc_threshold
        self.ssc_threshold = ssc_threshold
        self.wamp_threshold = wamp_threshold
        self.ar_order = ar_order

    def extract(self, window: np.ndarray) -> np.ndarray:
        parts = []
        for ch in range(window.shape[0]):
            parts.append(self._extract_channel(window[ch]))
        return np.concatenate(parts)

    def _extract_channel(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        if n == 0:
            return np.zeros(self.n_features_per_channel, dtype=np.float64)

        mav = np.mean(np.abs(x))
        wl = np.sum(np.abs(np.diff(x)))
        zc = _zero_crossings(x, self.zc_threshold)
        ssc = self._slope_sign_changes(x)
        rms = _rms(x)
        ar_coeffs = self._burg_ar(x, self.ar_order)

        return np.array(
            [mav, wl, zc, ssc, rms] + list(ar_coeffs) + [_mfl(x), _msr(x), _wamp(x, self.wamp_threshold)],
            dtype=np.float64,
        )

    def _slope_sign_changes(self, x: np.ndarray) -> float:
        n = len(x)
        if n < 3:
            return 0.0
        count = 0
        for i in range(1, n - 1):
            d1 = x[i] - x[i - 1]
            d2 = x[i] - x[i + 1]
            if d1 * d2 > 0:
                if abs(d1) >= self.ssc_threshold or abs(d2) >= self.ssc_threshold:
                    count += 1
        return float(count)

    def _burg_ar(self, x: np.ndarray, order: int) -> np.ndarray:
        n = len(x)
        if n <= order:
            return np.zeros(order, dtype=np.float64)
        ef = x.copy().astype(np.float64)
        eb = x.copy().astype(np.float64)
        a = np.zeros(order, dtype=np.float64)
        for i in range(order):
            ef_slice = ef[i + 1:]
            eb_slice = eb[i:-1] if i > 0 else eb[:-1]
            num = -2.0 * np.dot(ef_slice, eb_slice)
            den = np.dot(ef_slice, ef_slice) + np.dot(eb_slice, eb_slice)
            if abs(den) < 1e-12:
                break
            k = num / den
            a_new = np.zeros(i + 1, dtype=np.float64)
            a_new[i] = k
            for j in range(i):
                a_new[j] = a[j] + k * a[i - 1 - j]
            a[:i + 1] = a_new
            ef_new = ef[i + 1:] + k * eb[i:-1] if i > 0 else ef[1:] + k * eb[:-1]
            eb_new = eb[i:-1] + k * ef[i + 1:] if i > 0 else eb[:-1] + k * ef[1:]
            n_new = len(ef_new)
            ef[i + 1:i + 1 + n_new] = ef_new
            eb[i:i + n_new] = eb_new if i > 0 else eb_new
        return a

    @property
    def n_features_per_channel(self) -> int:
        return 5 + self.ar_order + 3

    @property
    def feature_names(self) -> list[str]:
        names = ["MAV", "WL", "ZC", "SSC", "RMS"]
        names += [f"AR{i+1}" for i in range(self.ar_order)]
        names += ["MFL", "MSR", "WAMP"]
        return names


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_extractor(feature_set: str = "td4", **kwargs) -> FeatureExtractor:
    """Factory: create feature extractor by name."""
    if feature_set == "td4":
        return TD4Extractor(**kwargs)
    elif feature_set == "td9":
        return TD9Extractor(**kwargs)
    elif feature_set == "huang":
        return HuangExtendedExtractor(**kwargs)
    raise ValueError(f"Unknown feature set: {feature_set!r}. Use 'td4', 'td9', or 'huang'.")
