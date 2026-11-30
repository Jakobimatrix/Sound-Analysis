import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from sound_analysis.audio import load_wav


class AudioTests(unittest.TestCase):
    def test_uint8_and_mono_conversion(self):
        """Verify unsigned PCM normalization, WAV rate, and metadata.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If WAV conversion or metadata differs.
        """
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            wavfile.write(file.name, 8000, np.array([0, 128, 255], dtype=np.uint8))
            rate, audio, metadata = load_wav(file.name, True)
        np.testing.assert_allclose(audio, [-1.0, 0.0, 127 / 128])
        self.assertEqual(rate, 8000)
        self.assertEqual(metadata["channel_count"], 1)
        self.assertEqual(metadata["dtype"], "uint8")

    def test_signed_and_multichannel_conversion(self):
        """Verify signed PCM scaling and channel averaging.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If signed PCM conversion differs.
        """
        data = np.array([[1000, -1000], [2000, 2000]], dtype=np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            wavfile.write(file.name, 16000, data)
            _, audio, metadata = load_wav(file.name, True)
        np.testing.assert_allclose(audio, [0.0, 2000 / 32768])
        self.assertEqual(metadata["channel_count"], 2)
        self.assertEqual(len(audio), 2)

    def test_float_audio_cast_and_empty_file(self):
        """Verify float casting and zero-length WAV loading.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If float casting or empty audio loading differs.
        """
        with tempfile.TemporaryDirectory() as directory:
            float_path = Path(directory) / "float.wav"
            empty_path = Path(directory) / "empty.wav"
            wavfile.write(float_path, 8000, np.array([0.25, -0.5], dtype=np.float32))
            wavfile.write(empty_path, 8000, np.array([], dtype=np.int16))
            _, floating = load_wav(float_path)
            _, empty, metadata = load_wav(empty_path, True)
        np.testing.assert_array_equal(floating, [0.25, -0.5])
        self.assertEqual(floating.dtype, np.float64)
        self.assertEqual(len(empty), 0)
        self.assertEqual(metadata["sample_count"], 0)


if __name__ == "__main__":
    unittest.main()
