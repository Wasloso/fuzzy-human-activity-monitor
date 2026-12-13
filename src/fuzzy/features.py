import numpy as np

from har.data import CHANNELS


def _validated_axes(signal: np.ndarray) -> np.ndarray:
    axes = np.asarray(signal, dtype=np.float64)
    if axes.ndim != 2 or axes.shape[0] != CHANNELS or axes.shape[1] == 0:
        raise ValueError("expected an unpadded window shaped (6, length) with length >= 1")
    if not np.isfinite(axes).all():
        raise ValueError("sensor values must be finite")
    return axes


def motion_rms(signal: np.ndarray) -> tuple[float, float]:
    """Return RMS vector magnitudes for acceleration (m/s²) and rotation (rad/s)."""
    axes = _validated_axes(signal)
    # Sum squared axes before averaging over the recorded time steps.
    axis_mean_squares = np.mean(np.square(axes), axis=1)
    return float(np.sqrt(axis_mean_squares[:3].sum())), float(np.sqrt(axis_mean_squares[3:].sum()))


def locomotion_features(signal: np.ndarray) -> tuple[float, float, float | None]:
    """Acceleration RMS, normalized autocorrelation peak and its period at 100 Hz."""
    axes = _validated_axes(signal)
    magnitude = np.linalg.norm(axes[:3], axis=0)
    intensity = float(np.sqrt(np.mean(magnitude ** 2)))
    # Require at least two periods of data and search 0.3–2 s inclusively.
    sample_rate = 100
    first_lag = 30
    last_lag = min(200, magnitude.size // 2)
    if last_lag < first_lag or np.ptp(magnitude) == 0:
        return intensity, 0.0, None

    centered = magnitude - magnitude.mean()
    # Include the adjacent lags so a rising or falling slope at the search
    # boundary cannot be mistaken for a peak.
    lags = range(first_lag - 1, last_lag + 2)
    correlation = np.array([centered[:-lag] @ centered[lag:] for lag in lags])
    peaks = correlation[1:-1]
    candidates = np.flatnonzero(
        (peaks > 0) & (peaks > correlation[:-2]) & (peaks >= correlation[2:])
    )
    if not candidates.size:
        return intensity, 0.0, None
    best = candidates[np.argmax(peaks[candidates])]
    rhythm = float(peaks[best] / (centered @ centered))
    return intensity, rhythm, float(first_lag + best) / sample_rate
