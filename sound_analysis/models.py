"""Typed records shared by analysis, GUI, and export code."""

from dataclasses import dataclass
from typing import TypedDict
import numpy as np


@dataclass(frozen=True)
class SourceMetadata:
    """Describe the source WAV without changing its sample values."""

    sample_count: int
    channel_count: int
    dtype: str


@dataclass(frozen=True)
class AnalysisSettings:
    """Hold the user controls used by the numerical pipeline."""

    max_freq: float
    window_ms: float
    overlap_percent: float
    prominence_db: float
    top_peak_count: int
    log_frequency: bool
    cwt_omega: float
    cwt_voices: int
    cwt_min_freq: float


class AnalysisResult(TypedDict):
    """Typed mapping retaining every value consumed by plots and export."""

    analysis_rate: int
    analysis_audio: np.ndarray
    duration: float
    nperseg: int
    spectrogram_overlap: int
    hop_samples: int
    welch_overlap: int
    min_freq: float
    max_freq: float
    cwt_min: float
    omega: float
    voices: int
    average_start: float
    average_end: float
    stft_frequency: np.ndarray
    stft_time: np.ndarray
    stft_power: np.ndarray
    welch_frequency: np.ndarray
    welch_power: np.ndarray
    cwt_frequency: np.ndarray
    cwt_time: np.ndarray
    cwt_power: np.ndarray
    cwt_average_psd: np.ndarray
    peak_frequency: np.ndarray
    peak_level_db: np.ndarray
    peak_prominence_db: np.ndarray
    peak_selected: np.ndarray
    cwt_cache_key: tuple


@dataclass(frozen=True)
class LoadedAudio:
    """Return WAV decoding data and source metadata."""

    rate: int
    audio: np.ndarray
    metadata: SourceMetadata


@dataclass
class AnalysisCache:
    """Keep rate-dependent audio and CWT results between control updates."""

    analysis_rate: int | None = None
    resampled_audio: np.ndarray | None = None
    cwt_key: tuple | None = None
    cwt_time: np.ndarray | None = None
    cwt_power: np.ndarray | None = None
