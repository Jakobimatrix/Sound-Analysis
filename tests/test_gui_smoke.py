import os
import tempfile
import tkinter as tk
import unittest
from pathlib import Path

import numpy as np
from matplotlib.backend_bases import MouseEvent
from scipy.io import wavfile

from sound_analysis.app import Analyzer


EXPECTED_EXPORTS = {
    "result_analysis_audio.csv", "result_welch_psd_linear.csv",
    "result_welch_psd_db_hz.csv", "result_cwt_average_psd_linear.csv",
    "result_cwt_average_psd_db_hz.csv", "result_stft_psd_linear.csv",
    "result_stft_psd_db_hz.csv", "result_cwt_power_linear.csv",
    "result_cwt_power_db.csv", "result_detected_peaks.csv",
    "parameters.csv", "results.png",
}


def create_wav(directory: str) -> Path:
    """Write deterministic two-tone samples to a temporary WAV.
    @param directory: Temporary directory for the synthetic WAV.
    @return Path to a deterministic two-tone WAV.
    @throws OSError If the test WAV cannot be written.
    """
    path = Path(directory) / "smoke.wav"
    rate = 800
    times = np.arange(rate * 4) / rate
    signal = 0.6 * np.sin(2 * np.pi * 10 * times)
    signal += 0.3 * np.sin(2 * np.pi * 25 * times)
    wavfile.write(path, rate, np.asarray(signal * 32767, dtype=np.int16))
    return path


def exercise_controls(app: Analyzer) -> None:
    """Change controls and verify analysis reflects the new maximum.
    @param app: Live analyzer instance.
    @return None
    @throws AssertionError If controls do not update analysis results.
    """
    app.change_max_frequency(str(np.log10(100)))
    app.change_window("1000")
    app.overlap.set(35)
    app.prominence.set(4)
    app.peak_count.set(7)
    app.log_frequency.set(True)
    app.cwt_omega.set(7)
    app.cwt_voices.set(10)
    app.cwt_min_freq.set(3)
    app.schedule_update()
    app._flush_pending_update()
    assert app.current_results["max_freq"] == 100


def dispatch_drag(app: Analyzer, button: int, from_index: int,
                  to_index: int) -> None:
    """Send a simulated mouse drag to the plot interaction controller.
    @param app: Live analyzer instance.
    @param button: Mouse button, one for boundary drag or three for translation.
    @param from_index: STFT frame at which to press.
    @param to_index: STFT frame to move to.
    @return None
    @throws AssertionError If a mouse event cannot be constructed.
    """
    axis = app.plots.spectrogram.axis
    canvas = app.plots.spectrogram.canvas
    canvas.draw()
    yvalue = sum(axis.get_ylim()) / 2
    start = app.interaction.region.stft_times[from_index]
    stop = app.interaction.region.stft_times[to_index]
    x0, y0 = axis.transData.transform((start, yvalue))
    x1, y1 = axis.transData.transform((stop, yvalue))
    press = MouseEvent("button_press_event", canvas, x0, y0, button=button)
    move = MouseEvent("motion_notify_event", canvas, x1, y1, button=button)
    release = MouseEvent("button_release_event", canvas, x1, y1, button=button)
    app.interaction.on_mouse_press(press)
    app.interaction.on_mouse_move(move)
    app.interaction.on_mouse_release(release)


@unittest.skipUnless(os.environ.get("DISPLAY"), "requires a display server")
class GuiSmokeTests(unittest.TestCase):
    def test_controls_region_export_and_close(self):
        """Verify GUI controls, linked gestures, export, and pending-update cleanup.
        @param self: Test fixture instance.
        @return None
        @throws AssertionError If GUI plots, gestures, or export differ.
        """
        with tempfile.TemporaryDirectory() as directory:
            self._exercise_live_application(directory)

    def _exercise_live_application(self, directory: str) -> None:
        """Run the complete GUI test against a temporary WAV.
        @param directory: Temporary directory for source and outputs.
        @return None
        @throws AssertionError If GUI behavior or exported files differ.
        """
        root = tk.Tk()
        app = Analyzer(root)
        try:
            self._load_and_update(app, root, directory)
            self._drag_region(app)
            app.export_results()
            self._assert_exports(directory)
            app.schedule_update()
        finally:
            app.close()

    def _load_and_update(self, app: Analyzer, root: tk.Tk,
                         directory: str) -> None:
        """Open the synthetic WAV and apply all analysis controls.
        @param app: Live analyzer instance.
        @param root: Tk root.
        @param directory: Temporary WAV folder.
        @return None
        @throws AssertionError If file load or control updates fail.
        """
        app._load_file(create_wav(directory))
        root.update_idletasks()
        self.assertEqual(len(app.plots.views), 3)
        self.assertIsNotNone(app.current_results)
        exercise_controls(app)
        self.assertGreaterEqual(len(app.plots.spectrum.axis.lines), 2)

    def _drag_region(self, app: Analyzer) -> None:
        """Verify left-boundary dragging and right-button translation.
        @param app: Live analyzer instance.
        @return None
        @throws AssertionError If boundary drag or interval translation differs.
        """
        start, end = app.interaction.region.indices
        dispatch_drag(app, 1, start, start + 1)
        updated = app.interaction.region.indices
        self.assertNotEqual(updated[0], start)
        dispatch_drag(app, 3, updated[0], updated[0] + 1)
        self.assertEqual(np.diff(app.interaction.region.indices),
                         np.diff(updated))
        app._flush_pending_update()

    def _assert_exports(self, directory: str) -> None:
        """Check expected result files exist in the timestamped folder.
        @param directory: Temporary folder containing timestamped export.
        @return None
        @throws AssertionError If an expected export file is absent.
        """
        folders = list(Path(directory).glob("smoke_*"))
        self.assertEqual(len(folders), 1)
        self.assertTrue(EXPECTED_EXPORTS.issubset(
            {path.name for path in folders[0].iterdir()}))


if __name__ == "__main__":
    unittest.main()
