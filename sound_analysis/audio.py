"""WAV decoding and conversion independent of GUI libraries."""

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from scipy.io import wavfile

from .models import SourceMetadata


def describe_audio(data: np.ndarray) -> SourceMetadata:
    """Extract the original sample, channel, and dtype metadata.
    @param data: Decoded WAV samples.
    @return Source metadata for sample count, channel count, and dtype.
    @throws None
    """
    channel_count = 1 if data.ndim == 1 else data.shape[1]
    return SourceMetadata(len(data), channel_count, str(data.dtype))


def normalize_samples(data: np.ndarray) -> np.ndarray:
    """Apply the existing PCM normalization and float conversion rules.
    @param data: Samples returned by SciPy wavfile.read.
    @return Float64 mono or not-yet-mono samples with existing PCM scaling.
    @throws None
    """
    if data.dtype == np.uint8:
        return (data.astype(np.float64) - 128) / 128
    if np.issubdtype(data.dtype, np.integer):
        limits = np.iinfo(data.dtype)
        scale = max(abs(limits.min), limits.max)
        return data.astype(np.float64) / scale
    return data.astype(np.float64)


def load_wav(
    path: Union[str, Path],
    include_metadata: bool = False,
) -> Union[Tuple[int, np.ndarray], Tuple[int, np.ndarray, dict]]:
    """Read WAV data, normalize it, and optionally return metadata.
    @param path: WAV path.
    @param include_metadata: Include a legacy metadata dictionary when true.
    @return (rate, audio), or (rate, audio, metadata) for compatibility.
    @throws OSError If SciPy cannot read the file.
    @throws ValueError If the WAV payload is invalid.
    """
    rate, data = wavfile.read(path)
    metadata = describe_audio(data)
    audio = normalize_samples(data)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    legacy = {
        "sample_count": metadata.sample_count,
        "channel_count": metadata.channel_count,
        "dtype": metadata.dtype,
    }
    if include_metadata:
        return rate, audio, legacy
    return rate, audio
