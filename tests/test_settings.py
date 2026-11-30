import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sound_analysis.settings import read_last_directory, write_last_directory


class SettingsTests(unittest.TestCase):
    def test_last_directory_round_trip_and_invalid_fallback(self):
        """Verify directory persistence and invalid-path fallback.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If persistence or fallback differs.
        """
        with tempfile.TemporaryDirectory() as config:
            with tempfile.TemporaryDirectory() as selected:
                with patch.dict(os.environ, {"XDG_CONFIG_HOME": config}):
                    self._assert_round_trip(Path(selected))
                    self._assert_invalid_fallback(config)

    def _assert_round_trip(self, selected: Path) -> None:
        """Verify a saved directory can be read back.
        @param selected: Directory to save and restore.
        @return None
        @throws AssertionError If the saved directory cannot be restored.
        """
        self.assertIsNone(write_last_directory(selected))
        restored, error = read_last_directory()
        self.assertIsNone(error)
        self.assertEqual(restored, selected)

    def _assert_invalid_fallback(self, config: str) -> None:
        """Verify an invalid saved path falls back to the home directory.
        @param config: XDG configuration root.
        @return None
        @throws AssertionError If an invalid directory is not rejected.
        """
        settings = Path(config) / "sound-analysis" / "last_directory"
        settings.write_text("/path/that/does/not/exist", encoding="utf-8")
        restored, error = read_last_directory()
        self.assertIsNone(error)
        self.assertEqual(restored, Path.home())


if __name__ == "__main__":
    unittest.main()
