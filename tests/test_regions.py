import unittest

import numpy as np

from sound_analysis.gui.interaction import RegionSelection, enforce_gap, nearest_stft_index


class RegionTests(unittest.TestCase):
    def test_nearest_ties(self):
        """Verify nearest-frame ties select the earlier frame.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If ties do not prefer the earlier frame.
        """
        times = np.array([0.0, 1.0, 2.0])
        self.assertEqual(nearest_stft_index(times, 1.5), 1)

    def test_minimum_gap_and_translation(self):
        """Verify region gap enforcement and width-preserving translation.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If interval gap or translation differs.
        """
        selection = RegionSelection(np.arange(10, dtype=float), 3)
        selection.configure(4, 2, 9)
        selection.indices = (2, 4)
        selection.average = (2.0, 4.0)
        self.assertTrue(selection.translate(100))
        self.assertEqual(selection.indices, (7, 9))

    def test_enforce_gap_both_limits(self):
        """Verify a short interval expands within either recording boundary.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If interval limits are not enforced.
        """
        self.assertEqual(enforce_gap(0, 1, 3, 9), (0, 3))
        self.assertEqual(enforce_gap(8, 9, 3, 9), (6, 9))

    def test_configuration_reversed_and_boundary_moves(self):
        """Verify reversed intervals, boundary moves, and repeated no-op moves.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If region ordering, dragging, or no-op differs.
        """
        selection = RegionSelection(np.arange(10, dtype=float), average=(7, 2))
        selection.configure(4, 2, 9)
        self.assertEqual(selection.indices, (2, 7))
        self.assertTrue(selection.move_boundary("left", 9))
        self.assertEqual(selection.indices, (7, 9))
        self.assertTrue(selection.move_boundary("right", 0))
        self.assertEqual(selection.indices, (0, 2))
        self.assertFalse(selection.move_boundary("right", 0))

    def test_empty_and_single_frame_regions(self):
        """Verify empty and one-frame region configuration.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If empty or one-frame setup differs.
        """
        empty = RegionSelection(np.empty(0))
        empty.configure(4, 2, 1)
        self.assertIsNone(empty.average)
        single = RegionSelection(np.array([0.5]))
        single.configure(4, 2, 1)
        self.assertEqual(single.average, (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
