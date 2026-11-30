"""Coordinate spectral and CWT stages for an analysis update."""

import numpy as np

from ..models import AnalysisCache, AnalysisResult, AnalysisSettings
from .cwt import average_cwt_psd, morlet_cwt
from .spectral import (
    calculate_spectrogram,
    calculate_welch,
    power_db,
    resample_audio,
    select_peaks,
)


def nperseg_for_window(audio_length: int, rate: int, window_ms: float) -> int:
    """Choose the STFT segment length from the window and sample rate.
    @param audio_length: Analysis audio length.
    @param rate: Analysis sample rate.
    @param window_ms: Window size in milliseconds.
    @return Segment length matching the application formula.
    @throws None
    """
    return min(audio_length, max(8, round(window_ms * rate / 1000)))


def analysis_frequency_limits(max_freq: float, slider_min: float) -> tuple[float, float]:
    """Clamp the analysis and CWT lower-frequency limits.
    @param max_freq: Selected maximum frequency.
    @param slider_min: CWT minimum-frequency slider value.
    @return Welch lower frequency and bounded CWT minimum.
    @throws None
    """
    return min(2.0, max_freq / 2), min(slider_min, max_freq * 0.9)


def get_analysis_audio(audio: np.ndarray, source_rate: int,
                       max_freq: float, cache: AnalysisCache) -> tuple[np.ndarray, int]:
    """Reuse or resample audio at the required analysis rate.
    @param audio: Source mono samples.
    @param source_rate: Source sample rate.
    @param max_freq: Selected maximum frequency.
    @param cache: Resampled audio cache.
    @return Cached or newly resampled samples and their rate.
    @throws ValueError If the resampling rates are invalid.
    """
    target_rate = min(source_rate, int(np.ceil(4 * max_freq)))
    if cache.analysis_rate != target_rate or cache.resampled_audio is None:
        cache.resampled_audio = resample_audio(audio, source_rate, target_rate)
        cache.analysis_rate = target_rate
        cache.cwt_key = None
    return cache.resampled_audio, target_rate


def make_spectrogram(audio: np.ndarray, rate: int, window_ms: float,
                     overlap_percent: float) -> tuple:
    """Compute STFT frequencies, times, power, and window parameters.
    @param audio: Resampled analysis audio.
    @param rate: Analysis sample rate.
    @param window_ms: Selected window duration.
    @param overlap_percent: Selected STFT overlap percentage.
    @return STFT frequencies, times, power, segment length, overlap, and hop.
    @throws ValueError If SciPy rejects analysis parameters.
    """
    segment = nperseg_for_window(len(audio), rate, window_ms)
    overlap = min(round(segment * overlap_percent / 100), segment - 1)
    frequency, times, power = calculate_spectrogram(audio, rate, segment, overlap)
    return frequency, times, power, segment, overlap, segment - overlap


def make_welch(audio: np.ndarray, rate: int, segment: int,
               interval: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch PSD for the selected averaging interval.
    @param audio: Resampled analysis audio.
    @param rate: Analysis sample rate.
    @param segment: Welch segment length.
    @param interval: Averaging interval in seconds.
    @return Full Welch frequency and linear PSD arrays.
    @throws ValueError If SciPy rejects the audio or settings.
    """
    start = round(interval[0] * rate)
    end = round(interval[1] * rate)
    return calculate_welch(audio[start:end], rate, segment)


def select_display_peaks(frequency: np.ndarray, power: np.ndarray,
                         settings: AnalysisSettings,
                         minimum: float) -> tuple:
    """Filter the PSD to display limits and rank prominent peaks.
    @param frequency: Full Welch frequency array.
    @param power: Full Welch PSD array.
    @param settings: Current peak controls.
    @param minimum: Minimum displayed frequency.
    @return Peak frequencies, levels, prominence, and display flags.
    @throws None
    """
    mask = (frequency >= minimum) & (frequency <= settings.max_freq)
    levels = power_db(power[mask])
    return select_peaks(frequency[mask], levels, settings.prominence_db,
                        settings.top_peak_count)


def cwt_frequencies(settings: AnalysisSettings, minimum: float) -> np.ndarray:
    """Create the logarithmic frequency grid for the CWT.
    @param settings: Current CWT controls.
    @param minimum: Bounded CWT minimum frequency.
    @return Logarithmically spaced CWT frequencies.
    @throws ValueError If the frequency range is invalid.
    """
    voices = max(1, settings.cwt_voices)
    count = max(2, int(np.ceil(np.log2(settings.max_freq / minimum) * voices)) + 1)
    return np.geomspace(minimum, settings.max_freq, count)


def prepare_analysis(audio: np.ndarray, source_rate: int,
                     settings: AnalysisSettings,
                     cache: AnalysisCache) -> dict:
    """Prepare resampled audio and its STFT for one update.
    @param audio: Source mono samples.
    @param source_rate: Source sample rate.
    @param settings: Current numerical controls.
    @param cache: Resampling cache.
    @return Rate, resampled samples, duration, and STFT arrays/settings.
    @throws ValueError If signal-processing parameters are invalid.
    """
    samples, rate = get_analysis_audio(audio, source_rate, settings.max_freq, cache)
    stft = make_spectrogram(samples, rate, settings.window_ms,
                            settings.overlap_percent)
    return {"audio": samples, "rate": rate, "duration": len(samples) / rate,
            "stft": stft}


def cached_cwt(audio: np.ndarray, rate: int, frequencies: np.ndarray,
               settings: AnalysisSettings, minimum: float,
               cache: AnalysisCache) -> tuple:
    """Reuse cached CWT arrays or calculate them for a new cache key.
    @param audio: Resampled analysis audio.
    @param rate: Analysis sample rate.
    @param frequencies: Logarithmic CWT frequency array.
    @param settings: Current CWT controls.
    @param minimum: Bounded CWT minimum frequency.
    @param cache: CWT result cache.
    @return Cache key, CWT times, and CWT power.
    @throws None
    """
    key = (rate, minimum, settings.max_freq, settings.cwt_omega,
           max(1, settings.cwt_voices))
    if cache.cwt_key != key or cache.cwt_time is None or cache.cwt_power is None:
        cache.cwt_time, cache.cwt_power = morlet_cwt(
            audio, rate, frequencies, settings.cwt_omega)
        cache.cwt_key = key
    return key, cache.cwt_time, cache.cwt_power


def run_pipeline(audio: np.ndarray, source_rate: int,
                 settings: AnalysisSettings,
                 interval: tuple[float, float],
                 cache: AnalysisCache | None = None,
                 prepared: dict | None = None) -> AnalysisResult:
    """Coordinate numerical stages and assemble complete analysis results.
    @param audio: Source mono audio.
    @param source_rate: Source sample rate.
    @param settings: Current numerical controls.
    @param interval: Averaging interval in seconds.
    @param cache: Optional reusable resampling and CWT cache.
    @param prepared: Optional output from prepare_analysis.
    @return Complete dictionary consumed by plots and export.
    @throws ValueError If signal-processing parameters are invalid.
    """
    state = cache or AnalysisCache()
    minimum, cwt_min = analysis_frequency_limits(settings.max_freq, settings.cwt_min_freq)
    prepared = prepared or prepare_analysis(audio, source_rate, settings, state)
    samples, rate, stft = prepared["audio"], prepared["rate"], prepared["stft"]
    welch = make_welch(samples, rate, stft[3], interval)
    peaks = select_display_peaks(*welch, settings, minimum)
    frequencies = cwt_frequencies(settings, cwt_min)
    key, cwt_time, cwt_power = cached_cwt(samples, rate, frequencies, settings, cwt_min, state)
    average = average_cwt_psd(cwt_time, frequencies, cwt_power, rate,
                              interval[0], interval[1], settings.cwt_omega)
    return assemble_results(samples, rate, settings, interval, minimum, cwt_min,
                            stft, welch, peaks, frequencies, key,
                            cwt_time, cwt_power, average)


def assemble_results(audio: np.ndarray, rate: int, settings: AnalysisSettings,
                     interval: tuple[float, float], minimum: float, cwt_min: float,
                     stft: tuple, welch: tuple, peaks: tuple,
                     cwt_freq: np.ndarray, key: tuple, cwt_time: np.ndarray,
                     cwt_power: np.ndarray,
                     cwt_average: np.ndarray) -> AnalysisResult:
    """Package stage outputs into the complete analysis result mapping.
    @param audio: Analysis-rate mono audio.
    @param rate: Analysis sample rate.
    @param settings: Current numerical controls.
    @param interval: Averaging interval.
    @param minimum: Welch lower frequency.
    @param cwt_min: CWT lower frequency.
    @param stft: STFT arrays and window parameters.
    @param welch: Welch frequency and power arrays.
    @param peaks: Peak frequency, level, prominence, and display arrays.
    @param cwt_freq: CWT frequency array.
    @param key: CWT cache and plot key.
    @param cwt_time: CWT times.
    @param cwt_power: CWT power matrix.
    @param cwt_average: Averaged CWT PSD.
    @return Complete mapping of legacy analysis fields.
    @throws None
    """
    sf, st, sp, segment, overlap, hop = stft
    frequency, power = welch
    result: AnalysisResult = {
        "analysis_rate": rate, "analysis_audio": audio,
        "duration": len(audio) / rate, "nperseg": segment,
        "spectrogram_overlap": overlap, "hop_samples": hop,
        "welch_overlap": segment // 2, "min_freq": minimum,
        "max_freq": settings.max_freq, "cwt_min": cwt_min,
        "omega": settings.cwt_omega, "voices": max(1, settings.cwt_voices),
        "average_start": interval[0], "average_end": interval[1],
        "stft_frequency": sf, "stft_time": st, "stft_power": sp,
        "welch_frequency": frequency, "welch_power": power,
        "cwt_frequency": cwt_freq, "cwt_time": cwt_time,
        "cwt_power": cwt_power, "cwt_average_psd": cwt_average,
        "peak_frequency": peaks[0], "peak_level_db": peaks[1],
        "peak_prominence_db": peaks[2], "peak_selected": peaks[3],
        "cwt_cache_key": key,
    }
    return result
