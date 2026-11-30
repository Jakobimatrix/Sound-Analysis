import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from sound_analysis.export.service import choose_export_folder, export_results


class ExportServiceTests(unittest.TestCase):
    def test_timestamped_collision_suffix(self):
        """Verify export folder collision suffix ordering.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If collision suffix naming differs.
        """
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "tone.wav"
            source.touch()
            now = datetime(2026, 11, 30, 21, 38)
            base = source.parent / "tone_2026_11_30_21_38"
            base.mkdir()
            (source.parent / "tone_2026_11_30_21_38_02").mkdir()
            folder = choose_export_folder(source, now)
        self.assertEqual(folder.name, "tone_2026_11_30_21_38_03")

    def test_writer_failure_is_not_success(self):
        """Verify export writer failures never report success.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If a writer error is reported as success.
        """
        source = Path("/definitely/missing/tone.wav")
        outcome = export_results(source, {}, (), (), "title", ())
        self.assertFalse(outcome.success)
        self.assertIsNotNone(outcome.error)


if __name__ == "__main__":
    unittest.main()
