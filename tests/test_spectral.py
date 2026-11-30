import unittest

import numpy as np

from sound_analysis.analysis.pipeline import run_pipeline
from sound_analysis.analysis.spectral import power_db, select_peaks
from sound_analysis.models import AnalysisCache, AnalysisSettings


class SpectralTests(unittest.TestCase):
    def test_db_floor(self):
        """Verify the dB conversion applies the fixed lower floor.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If the dB floor differs.
        """
        actual = power_db(np.array([0.0, 1e-40, 1.0]))
        np.testing.assert_allclose(actual[0], -300)
        np.testing.assert_allclose(actual[1], -300)
        np.testing.assert_allclose(actual[2], 0)

    def test_peak_selection_rank(self):
        """Verify detected peaks are ranked by prominence.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If peaks are not ranked and selected.
        """
        frequencies = np.arange(11)
        levels = np.array([-40, -20, -40, -10, -40, -30, -40, -5, -40, -35, -40])
        freq, db, prominences, selected = select_peaks(frequencies, levels, 1, 2)
        self.assertGreaterEqual(len(freq), 2)
        self.assertTrue(selected[:2].all())

    def test_pipeline_outputs_and_cache_invalidation(self):
        """Verify result fields, resampling, and CWT cache reuse/invalidation.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If result fields or cache keys differ.
        """
        rate = 200
        times = np.arange(rate * 2) / rate
        audio = np.sin(2 * np.pi * 10 * times)
        settings = AnalysisSettings(40, 1000, 50, 6, 5, False, 6, 12, 2)
        cache = AnalysisCache()
        result = run_pipeline(audio, rate, settings, (0.25, 1.75), cache)
        first_cwt = cache.cwt_power
        self.assertEqual(result["analysis_rate"], 160)
        self.assertIn("peak_selected", result)
        self.assertEqual(result["cwt_cache_key"], cache.cwt_key)
        changed = AnalysisSettings(40, 1000, 25, 6, 5, False, 6, 12, 2)
        run_pipeline(audio, rate, changed, (0.25, 1.75), cache)
        self.assertIs(cache.cwt_power, first_cwt)
        changed = AnalysisSettings(40, 1000, 25, 6, 5, False, 7, 12, 2)
        run_pipeline(audio, rate, changed, (0.25, 1.75), cache)
        self.assertIsNot(cache.cwt_power, first_cwt)


if __name__ == "__main__":
    unittest.main()
