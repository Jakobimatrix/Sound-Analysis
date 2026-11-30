"""Spectral resampling and PSD calculations."""

from math import gcd

import numpy as np
from scipy.signal import find_peaks, resample_poly, spectrogram, welch


def power_db(power: np.ndarray) -> np.ndarray:
    """Convert linear power to decibels with the analyzer floor.
    @param power: Linear power values.
    @return Power in dB with a 1e-30 floor.
    @throws None
    """
    return 10 * np.log10(np.maximum(power, 1e-30))


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample mono audio with gcd-reduced polyphase factors.
    @param audio: Source mono samples.
    @param source_rate: Source sample rate.
    @param target_rate: Desired sample rate.
    @return Resampled samples using the existing gcd-reduced factors.
    @throws ValueError If resampling parameters are invalid.
    """
    divisor = gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // divisor, source_rate // divisor)


def calculate_spectrogram(
    audio: np.ndarray,
    rate: int,
    nperseg: int,
    overlap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Hann-windowed, density-scaled STFT power.
    @param audio: Analysis samples.
    @param rate: Analysis sample rate.
    @param nperseg: STFT segment length.
    @param overlap: STFT segment overlap.
    @return Frequency, time, and PSD arrays.
    @throws ValueError If SciPy rejects the parameters.
    """
    return spectrogram(
        audio,
        fs=rate,
        window="hann",
        nperseg=nperseg,
        noverlap=overlap,
        detrend="constant",
        scaling="density",
        mode="psd",
    )


def calculate_welch(
    audio: np.ndarray,
    rate: int,
    nperseg: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Hann-windowed Welch PSD.
    @param audio: Averaging interval samples.
    @param rate: Analysis sample rate.
    @param nperseg: Welch segment length.
    @return Welch frequencies and linear PSD values.
    @throws ValueError If SciPy rejects the parameters.
    """
    return welch(
        audio,
        fs=rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
    )


def select_peaks(
    frequencies: np.ndarray,
    levels_db: np.ndarray,
    prominence_db: float,
    top_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rank detected peaks by prominence and select display flags.
    @param frequencies: Display frequencies.
    @param levels_db: Display levels.
    @param prominence_db: Minimum peak prominence.
    @param top_count: Number of peaks marked for display.
    @return All peak arrays and selection flags.
    @throws None
    """
    peaks, properties = find_peaks(levels_db, prominence=prominence_db)
    order = np.argsort(properties["prominences"])[::-1]
    all_peaks = peaks[order]
    prominences = properties["prominences"][order]
    selected = np.arange(len(all_peaks)) < top_count
    return frequencies[all_peaks], levels_db[all_peaks], prominences, selected
