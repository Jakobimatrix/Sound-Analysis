"""CSV serialization with exact existing schemas."""

import csv
from pathlib import Path

import numpy as np

from ..analysis.spectral import power_db
from ..models import AnalysisResult


def finite(value: object) -> object:
    """Replace non-finite numeric values with empty CSV cells.
    @param value: Numeric or text value.
    @return Empty string for NaN/Inf, otherwise the original value.
    @throws None
    """
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    return value


def write_series_csv(path: Path, coordinate_name: str, value_name: str,
                     coordinates: np.ndarray, values: np.ndarray) -> None:
    """Write coordinate and value columns to a CSV file.
    @param path: Output file.
    @param coordinate_name: Header for coordinates.
    @param value_name: Header for values.
    @param coordinates: Coordinate array.
    @param values: Value array.
    @return None
    @throws OSError If the file cannot be written.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((coordinate_name, value_name))
        writer.writerows((coordinate, finite(value))
                         for coordinate, value in zip(coordinates, values))


def write_audio_csv(path: Path, values: np.ndarray, rate: float) -> None:
    """Write audio samples with their time coordinates.
    @param path: Output file.
    @param values: Mono audio samples.
    @param rate: Analysis sample rate.
    @return None
    @throws OSError If the file cannot be written.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time_s", "audio_amplitude"))
        writer.writerows((index / rate, finite(value))
                         for index, value in enumerate(values))


def write_time_frequency_csv(path: Path, frequencies: np.ndarray,
                             times: np.ndarray, values: np.ndarray,
                             transform=None) -> None:
    """Write frequency rows and time-labeled matrix columns.
    @param path: Output file.
    @param frequencies: Row frequencies.
    @param times: Column times.
    @param values: Matrix values.
    @param transform: Optional value transform.
    @return None
    @throws OSError If the file cannot be written.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frequency_hz", *(f"time_s={time:.9g}" for time in times)))
        for frequency, row in zip(frequencies, values):
            output = transform(row) if transform is not None else row
            writer.writerow((frequency, *(finite(value) for value in output)))


def write_detected_peaks(path: Path, results: AnalysisResult) -> None:
    """Write prominence-ranked peak rows and display flags.
    @param path: Output file.
    @param results: Legacy result dictionary.
    @return None
    @throws OSError If the file cannot be written.
    """
    columns = zip(results["peak_frequency"], results["peak_level_db"],
                  results["peak_prominence_db"], results["peak_selected"])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("rank", "frequency_hz", "level_db_hz",
                         "prominence_db", "selected_for_display"))
        for rank, row in enumerate(columns, start=1):
            writer.writerow((rank, *(finite(value) for value in row)))


def write_parameters_csv(path: Path, parameters: tuple[tuple, ...]) -> None:
    """Write parameter names, values, and units to CSV.
    @param path: parameters.csv destination.
    @param parameters: Parameter, value, and unit rows.
    @return None
    @throws OSError If the file cannot be written.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("parameter", "value", "unit"))
        writer.writerows(parameters)


def write_result_csvs(output_folder: Path, results: AnalysisResult) -> None:
    """Write all analysis datasets to their legacy CSV filenames.
    @param output_folder: Destination folder.
    @param results: Legacy result dictionary.
    @return None
    @throws OSError If any file cannot be written.
    """
    write_audio_csv(output_folder / "result_analysis_audio.csv",
                    results["analysis_audio"], results["analysis_rate"])
    _write_welch_csvs(output_folder, results)
    _write_cwt_average_csvs(output_folder, results)
    _write_stft_csvs(output_folder, results)
    _write_cwt_power_csvs(output_folder, results)
    write_detected_peaks(output_folder / "result_detected_peaks.csv", results)


def _write_welch_csvs(folder: Path, results: AnalysisResult) -> None:
    """Write linear and decibel Welch PSD series.
    @param folder: Export destination folder.
    @param results: Complete analysis result mapping.
    @return None
    @throws OSError If either CSV cannot be written.
    """
    write_series_csv(folder / "result_welch_psd_linear.csv", "frequency_hz",
                     "psd_power_per_hz", results["welch_frequency"],
                     results["welch_power"])
    write_series_csv(folder / "result_welch_psd_db_hz.csv", "frequency_hz",
                     "psd_db_hz", results["welch_frequency"],
                     power_db(results["welch_power"]))


def _write_cwt_average_csvs(folder: Path, results: AnalysisResult) -> None:
    """Write linear and decibel CWT average PSD series.
    @param folder: Export destination folder.
    @param results: Complete analysis result mapping.
    @return None
    @throws OSError If either CSV cannot be written.
    """
    frequency, power = results["cwt_frequency"], results["cwt_average_psd"]
    write_series_csv(folder / "result_cwt_average_psd_linear.csv",
                     "frequency_hz", "psd_power_per_hz", frequency, power)
    write_series_csv(folder / "result_cwt_average_psd_db_hz.csv",
                     "frequency_hz", "psd_db_hz", frequency, power_db(power))


def _write_stft_csvs(folder: Path, results: AnalysisResult) -> None:
    """Write linear and decibel STFT matrices.
    @param folder: Export destination folder.
    @param results: Complete analysis result mapping.
    @return None
    @throws OSError If either CSV cannot be written.
    """
    args = results["stft_frequency"], results["stft_time"], results["stft_power"]
    write_time_frequency_csv(folder / "result_stft_psd_linear.csv", *args)
    write_time_frequency_csv(folder / "result_stft_psd_db_hz.csv", *args, power_db)


def _write_cwt_power_csvs(folder: Path, results: AnalysisResult) -> None:
    """Write linear and decibel CWT power matrices.
    @param folder: Export destination folder.
    @param results: Complete analysis result mapping.
    @return None
    @throws OSError If either CSV cannot be written.
    """
    args = results["cwt_frequency"], results["cwt_time"], results["cwt_power"]
    write_time_frequency_csv(folder / "result_cwt_power_linear.csv", *args)
    write_time_frequency_csv(folder / "result_cwt_power_db.csv", *args, power_db)


def build_parameter_rows(source: Path, source_rate: int, metadata: dict,
                         audio_count: int, result: AnalysisResult, settings: dict,
                         limits: dict, created_at: str) -> tuple[tuple, ...]:
    """Build the complete parameter table in legacy row order.
    @param source: Source WAV path.
    @param source_rate: Source sample rate.
    @param metadata: Source sample count, channels, and dtype.
    @param audio_count: Loaded mono sample count.
    @param result: Complete analysis result mapping.
    @param settings: Current GUI setting values.
    @param limits: Maximum and window slider limits.
    @param created_at: Local ISO timestamp.
    @return Parameter, value, and unit rows in legacy order.
    @throws OSError If resolving the source path fails.
    """
    source_rows = _source_rows(source, source_rate, metadata, audio_count,
                               result, created_at)
    control_rows = _control_rows(result, settings, limits)
    algorithm_rows = _algorithm_rows(result)
    return source_rows + control_rows + algorithm_rows


def _source_rows(source: Path, rate: int, metadata: dict, audio_count: int,
                 result: AnalysisResult, created_at: str) -> tuple[tuple, ...]:
    """Build source metadata and analysis audio parameter rows.
    @param source: Source WAV path.
    @param rate: Source sample rate.
    @param metadata: Source metadata dictionary.
    @param audio_count: Loaded mono sample count.
    @param result: Complete analysis result mapping.
    @param created_at: Local ISO timestamp.
    @return Source and analysis audio parameter rows.
    @throws OSError If resolving the source path fails.
    """
    duration = metadata["sample_count"] / rate
    return (
        ("export_created_at", created_at, "local time"),
        ("input_file_name", source.name, ""),
        ("input_file_path", str(source.resolve()), ""),
        ("source_sample_rate_hz", rate, "Hz"),
        ("source_sample_count", metadata["sample_count"], "frames"),
        ("source_channel_count", metadata["channel_count"], "channels"),
        ("source_duration_s", duration, "s"),
        ("source_audio_dtype", metadata["dtype"], ""),
        ("audio_conversion", "integer PCM normalized; channels averaged to mono; float samples cast to float64", ""),
        ("loaded_mono_sample_count", audio_count, "samples"),
        ("analysis_sample_rate_hz", result["analysis_rate"], "Hz"),
        ("analysis_sample_count", len(result["analysis_audio"]), "samples"),
        ("analysis_duration_s", result["duration"], "s"),
    )


def _control_rows(result: AnalysisResult, settings: dict,
                  limits: dict) -> tuple[tuple, ...]:
    """Combine parameter rows for the current analysis controls.
    @param result: Complete analysis result mapping.
    @param settings: Current GUI setting values.
    @param limits: Maximum and window slider limits.
    @return Control and averaging parameter rows.
    @throws None
    """
    return (_frequency_window_rows(result, settings, limits)
            + _peak_interval_rows(result, settings)
            + _cwt_control_rows(result, settings))


def _frequency_window_rows(result: AnalysisResult, settings: dict,
                           limits: dict) -> tuple[tuple, ...]:
    """Build frequency, window, and overlap parameter rows.
    @param result: Complete analysis result mapping.
    @param settings: Current GUI setting values.
    @param limits: Maximum and window slider limits.
    @return Frequency and window control parameter rows.
    @throws None
    """
    return (
        ("maximum_frequency_hz", settings["max_freq"], "Hz"),
        ("maximum_frequency_slider_limit_hz", limits["max_freq"], "Hz"),
        ("minimum_frequency_hz", result["min_freq"], "Hz"),
        ("window_slider_ms", settings["window_ms"], "ms"),
        ("window_slider_min_ms", limits["window_min"], "ms"),
        ("window_slider_max_ms", limits["window_limit"], "ms"),
        ("window_samples", result["nperseg"], "samples"),
        ("overlap_percent", settings["overlap"], "%"),
        ("stft_overlap_samples", result["spectrogram_overlap"], "samples"),
        ("stft_hop_samples", result["hop_samples"], "samples"),
        ("stft_frequency_bin_spacing_hz", result["analysis_rate"] / result["nperseg"], "Hz"),
        ("welch_overlap_samples", result["welch_overlap"], "samples"),
    )


def _peak_interval_rows(result: AnalysisResult, settings: dict) -> tuple[tuple, ...]:
    """Build peak-selection and averaging-interval rows.
    @param result: Complete analysis result mapping.
    @param settings: Current GUI setting values.
    @return Peak, scale, and averaging interval parameter rows.
    @throws None
    """
    return (
        ("prominence_threshold_db", settings["prominence"], "dB"),
        ("requested_top_peak_count", settings["peak_count"], "peaks"),
        ("frequency_scale", "log" if settings["log_frequency"] else "linear", ""),
        ("average_region_start_s", result["average_start"], "s"),
        ("average_region_end_s", result["average_end"], "s"),
    )


def _cwt_control_rows(result: AnalysisResult, settings: dict) -> tuple[tuple, ...]:
    """Build CWT parameter rows.
    @param result: Complete analysis result mapping.
    @param settings: Current GUI setting values.
    @return CWT control parameter rows.
    @throws None
    """
    return (
        ("cwt_omega", result["omega"], ""),
        ("cwt_voices_per_octave", result["voices"], "voices/octave"),
        ("cwt_min_frequency_slider_hz", settings["cwt_min_freq"], "Hz"),
        ("cwt_min_frequency_used_hz", result["cwt_min"], "Hz"),
    )


def _algorithm_rows(result: AnalysisResult) -> tuple[tuple, ...]:
    """Build algorithm and output-layout parameter rows.
    @param result: Complete analysis result mapping.
    @return Output-shape and algorithm parameter rows.
    @throws None
    """
    return (
        ("cwt_frequency_count", len(result["cwt_frequency"]), "frequencies"),
        ("cwt_time_column_count", len(result["cwt_time"]), "columns"),
        ("cwt_max_time_columns", 1500, "columns"),
        ("stft_frequency_bin_count", len(result["stft_frequency"]), "bins"),
        ("stft_time_frame_count", len(result["stft_time"]), "frames"),
        ("stft_window", "hann", ""),
        ("stft_scaling", "density", ""),
        ("stft_detrend", "constant", ""),
        ("welch_window", "hann", ""),
        ("welch_detrend", "constant", ""),
        ("cwt_wavelet", "complex Morlet", ""),
        ("cwt_frequency_spacing", "logarithmic", ""),
        ("cwt_normalization", "unit discrete L2 energy", ""),
        ("cwt_gaussian_support_sigma", 4, "sigma"),
        ("resampling_method", "scipy.signal.resample_poly", ""),
        ("results_csv_layout", "one file per dataset; curves use coordinate/value columns; matrix rows are frequencies and columns are times", ""),
        ("results_png_contents", "rendered graphs and settings; desktop screenshot unavailable", ""),
        ("missing_numeric_values", "empty cells represent NaN", ""),
    )
