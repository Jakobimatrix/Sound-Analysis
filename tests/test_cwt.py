import unittest

import numpy as np

from sound_analysis.analysis.cwt import (
    average_cwt_psd,
    frequency_edges,
    morlet_cwt,
    morlet_wavelet,
)


class CwtTests(unittest.TestCase):
    def test_frequency_edges_one_frequency(self):
        """Verify the logarithmic edge rule for one CWT frequency.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If a single frequency edge is incorrect.
        """
        np.testing.assert_allclose(frequency_edges(np.array([10.0])), [10 / np.sqrt(2), 10 * np.sqrt(2)])

    def test_cwt_shape_and_column_cap(self):
        """Verify CWT matrix dimensions and the time-column cap.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If CWT dimensions or column cap differ.
        """
        audio = np.sin(2 * np.pi * 10 * np.arange(4000) / 1000)
        times, power = morlet_cwt(audio, 1000, np.array([10.0, 20.0]))
        self.assertEqual(power.shape, (2, len(times)))
        self.assertLessEqual(len(times), 1500)

    def test_morlet_wavelet_has_unit_energy(self):
        """Verify the discrete Morlet wavelet has unit energy.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If discrete wavelet energy is not one.
        """
        wavelet = morlet_wavelet(20, 1000, 6)
        self.assertAlmostEqual(float(np.sum(np.abs(wavelet) ** 2)), 1.0, places=14)

    def test_average_psd(self):
        """Verify interval-averaged CWT PSD output shape and finiteness.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If CWT PSD is not finite and shaped correctly.
        """
        time = np.arange(10) / 10
        power = np.ones((1, len(time)))
        average = average_cwt_psd(time, np.array([10.0]), power, 10, 0.0, 1.0, 6)
        self.assertEqual(average.shape, (1,))
        self.assertTrue(np.isfinite(average[0]))

    def test_average_psd_excludes_wavelet_edges(self):
        """Verify CWT averaging excludes partial wavelets at interval edges.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If boundary columns affect the average.
        """
        times = np.arange(100) / 100
        power = np.ones((1, len(times)))
        power[0, 40:60] = 3
        average = average_cwt_psd(times, np.array([20.0]), power,
                                  100, 0.2, 0.8, 6)
        self.assertAlmostEqual(average[0], 0.06)


if __name__ == "__main__":
    unittest.main()
