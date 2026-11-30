"""Morlet CWT and CWT average PSD calculations."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import fftconvolve

from .spectral import power_db


def frequency_edges(frequencies: np.ndarray) -> np.ndarray:
    """Calculate logarithmic frequency-bin edges for CWT plots.
    @param frequencies: CWT center frequencies.
    @return Lower/upper bin edges compatible with plotting.
    @throws None
    """
    if len(frequencies) == 1:
        return np.array([frequencies[0] / np.sqrt(2), frequencies[0] * np.sqrt(2)])
    middle = np.sqrt(frequencies[:-1] * frequencies[1:])
    return np.concatenate(([frequencies[0] ** 2 / middle[0]], middle,
                           [frequencies[-1] ** 2 / middle[-1]]))


def calculate_frequency(
    item: tuple[int, float],
    audio: np.ndarray,
    rate: int,
    omega0: float,
    sample_indices: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Convolve the signal with one frequency-specific Morlet wavelet.
    @param item: Frequency index and value.
    @param audio: Analysis samples.
    @param rate: Analysis sample rate.
    @param omega0: Morlet omega.
    @param sample_indices: Time columns to retain.
    @return Frequency row index and power values.
    @throws None
    """
    i, frequency = item
    wavelet = morlet_wavelet(frequency, rate, omega0)
    kernel = np.conj(wavelet[::-1])
    coefficients = fftconvolve(audio, kernel, mode="same")
    return i, np.abs(coefficients[sample_indices]) ** 2


def morlet_wavelet(frequency: float, rate: int,
                   omega0: float) -> np.ndarray:
    """Build and normalize one discrete Morlet wavelet.
    @param frequency: Wavelet center frequency.
    @param rate: Analysis sample rate.
    @param omega0: Morlet width parameter.
    @return Four-sigma, zero-mean-corrected unit-energy wavelet.
    @throws None
    """
    sigma = omega0 * rate / (2 * np.pi * frequency)
    radius = max(1, int(np.ceil(4 * sigma)))
    samples = np.arange(-radius, radius + 1, dtype=np.float64)
    phase = 2 * np.pi * frequency * samples / rate
    correction = np.exp(-0.5 * omega0 ** 2)
    wavelet = (np.exp(1j * phase) - correction) * np.exp(-0.5 * (samples / sigma) ** 2)
    return wavelet / np.sqrt(np.sum(np.abs(wavelet) ** 2))


def morlet_cwt(
    audio: np.ndarray,
    rate: int,
    frequencies: np.ndarray,
    omega0: float = 6,
    max_columns: int = 1500,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate sampled Morlet CWT power for all requested frequencies.
    @param audio: Analysis samples.
    @param rate: Analysis sample rate.
    @param frequencies: CWT center frequencies.
    @param omega0: Morlet omega.
    @param max_columns: Maximum retained time columns.
    @return CWT times and relative power.
    @throws None
    """
    step = max(1, int(np.ceil(len(audio) / max_columns)))
    sample_indices = np.arange(0, len(audio), step)
    times = sample_indices / rate
    power = np.empty((len(frequencies), len(sample_indices)), dtype=np.float64)
    if len(frequencies) == 0:
        return times, power
    workers = min(4, len(frequencies), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = executor.map(
            lambda item: calculate_frequency(item, audio, rate, omega0, sample_indices),
            enumerate(frequencies),
        )
        for i, row_power in rows:
            power[i] = row_power
    return times, power


def average_cwt_psd(
    cwt_time: np.ndarray,
    cwt_freq: np.ndarray,
    cwt_power: np.ndarray,
    rate: int,
    start_time: float,
    end_time: float,
    omega: float,
) -> np.ndarray:
    """Average CWT power over the interval and apply PSD scaling.
    @param cwt_time: CWT time columns.
    @param cwt_freq: CWT frequencies.
    @param cwt_power: CWT power.
    @param rate: Analysis sample rate.
    @param start_time: Averaging interval start.
    @param end_time: Averaging interval end.
    @param omega: Morlet omega.
    @return Linear average CWT PSD per frequency.
    @throws None
    """
    average_power = np.full(len(cwt_freq), np.nan)
    indices = np.rint(cwt_time * rate).astype(np.int64)
    start_sample = round(start_time * rate)
    end_sample = round(end_time * rate)
    for i, frequency in enumerate(cwt_freq):
        sigma = omega * rate / (2 * np.pi * frequency)
        radius = max(1, int(np.ceil(4 * sigma)))
        valid = ((indices >= start_sample + radius) &
                 (indices + radius < end_sample))
        if np.any(valid):
            average_power[i] = np.mean(cwt_power[i, valid])
    return 2 * average_power / rate


def average_cwt_psd_db(
    cwt_time: np.ndarray,
    cwt_freq: np.ndarray,
    cwt_power: np.ndarray,
    rate: int,
    start_time: float,
    end_time: float,
    omega: float,
) -> np.ndarray:
    """Convert the interval-averaged CWT PSD to decibels.
    @param cwt_time: CWT time columns.
    @param cwt_freq: CWT frequencies.
    @param cwt_power: CWT power.
    @param rate: Analysis sample rate.
    @param start_time: Averaging interval start.
    @param end_time: Averaging interval end.
    @param omega: Morlet omega.
    @return Average CWT PSD in dB.
    @throws None
    """
    linear = average_cwt_psd(cwt_time, cwt_freq, cwt_power, rate,
                             start_time, end_time, omega)
    return power_db(linear)
