import tempfile
import unittest
from pathlib import Path

import numpy as np

from sound_analysis.export.csv_export import (
    finite,
    write_result_csvs,
    write_time_frequency_csv,
)


class CsvTests(unittest.TestCase):
    def test_finite_values(self):
        """Verify CSV serialization of finite and non-finite numbers.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If non-finite values are not emptied.
        """
        self.assertEqual(finite(np.nan), "")
        self.assertEqual(finite(np.inf), "")
        self.assertEqual(finite(3.5), 3.5)

    def test_matrix_orientation_and_header(self):
        """Verify CSV matrix row orientation and time-column headers.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If matrix CSV orientation differs.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matrix.csv"
            write_time_frequency_csv(path, np.array([10, 20]),
                                     np.array([0.0, 1.0]),
                                     np.array([[1.0, np.nan], [2.0, 3.0]]))
            lines = path.read_text().splitlines()
        self.assertEqual(lines[0], "frequency_hz,time_s=0,time_s=1")
        self.assertEqual(lines[1], "10,1.0,")

    def test_all_result_file_names_and_headers(self):
        """Verify all result CSV filenames and their headers.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If result CSV names or headers differ.
        """
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            write_result_csvs(folder, sample_results())
            actual = {path.name: path.read_text().splitlines()[0]
                      for path in folder.glob("*.csv")}
        self.assertEqual(actual, expected_headers())


def sample_results() -> dict:
    """Create a minimal result mapping for export schema tests.
    @return Minimal valid result mapping for CSV schema tests.
    @throws None
    """
    curve = np.array([1.0, 2.0])
    return {
        "analysis_audio": curve, "analysis_rate": 10,
        "welch_frequency": curve, "welch_power": curve,
        "cwt_frequency": curve, "cwt_average_psd": curve,
        "stft_frequency": curve, "stft_time": curve,
        "stft_power": np.ones((2, 2)), "cwt_time": curve,
        "cwt_power": np.ones((2, 2)), "peak_frequency": curve,
        "peak_level_db": curve, "peak_prominence_db": curve,
        "peak_selected": np.array([True, False]),
    }


def expected_headers() -> dict[str, str]:
    """Return the exact legacy result CSV headers.
    @return Exact legacy result CSV file names and headers.
    @throws None
    """
    return {
        "result_analysis_audio.csv": "time_s,audio_amplitude",
        "result_welch_psd_linear.csv": "frequency_hz,psd_power_per_hz",
        "result_welch_psd_db_hz.csv": "frequency_hz,psd_db_hz",
        "result_cwt_average_psd_linear.csv": "frequency_hz,psd_power_per_hz",
        "result_cwt_average_psd_db_hz.csv": "frequency_hz,psd_db_hz",
        "result_stft_psd_linear.csv": "frequency_hz,time_s=1,time_s=2",
        "result_stft_psd_db_hz.csv": "frequency_hz,time_s=1,time_s=2",
        "result_cwt_power_linear.csv": "frequency_hz,time_s=1,time_s=2",
        "result_cwt_power_db.csv": "frequency_hz,time_s=1,time_s=2",
        "result_detected_peaks.csv": (
            "rank,frequency_hz,level_db_hz,prominence_db,selected_for_display"),
    }


if __name__ == "__main__":
    unittest.main()
