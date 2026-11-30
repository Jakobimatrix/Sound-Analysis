"""Tk application controller for loading, analysis, interaction, and export."""

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .analysis.pipeline import prepare_analysis, run_pipeline
from .audio import load_wav
from .export.csv_export import build_parameter_rows
from .export.service import export_results as write_export
from .gui.controls import add_slider
from .gui.interaction import InteractionController
from .gui.plots import PlotManager
from .models import AnalysisCache, AnalysisResult, AnalysisSettings
from .settings import read_last_directory, write_last_directory


class Analyzer:
    """Own app state and coordinate GUI, analysis, and export modules."""

    def __init__(self, root: tk.Tk):
        """Initialize application state and construct the GUI.
        @param root: Application Tk root.
        @return None
        @throws tk.TclError If Tk widgets cannot be constructed.
        """
        self.root = root
        self._initialize_state()
        self._configure_root()
        self._initialize_controls()
        self._build_layout()

    def _initialize_state(self) -> None:
        """Set initial application state and load the saved directory.
        @return None
        @throws None
        """
        self.rate = self.audio = self.file_path = self.file_metadata = None
        self.current_results: AnalysisResult | None = None
        self.pending = None
        self.cache = AnalysisCache()
        self.last_directory, error = read_last_directory()
        if error is not None:
            self._show_warning("Settings unavailable", str(error))

    def _configure_root(self) -> None:
        """Set the application title, geometry, and close callback.
        @return None
        @throws tk.TclError If the root window cannot be configured.
        """
        self.root.title("Low-frequency spectrum analyzer")
        self.root.geometry("1200x1000")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _initialize_controls(self) -> None:
        """Create Tk variables with the analyzer default values.
        @return None
        @throws tk.TclError If Tk variables cannot be created.
        """
        self.max_freq, self.max_freq_slider = tk.DoubleVar(value=400), tk.DoubleVar(value=np.log10(400))
        self.max_freq_limit = 2000
        self.window_ms, self.window_limit = tk.DoubleVar(value=6000), 60000
        self.window_min, self.window_readout = 250, tk.StringVar(value="6000 ms")
        self.overlap, self.prominence = tk.IntVar(value=50), tk.DoubleVar(value=6)
        self.peak_count, self.log_frequency = tk.IntVar(value=5), tk.BooleanVar(value=False)
        self.cwt_omega, self.cwt_voices = tk.DoubleVar(value=6), tk.IntVar(value=12)
        self.cwt_min_freq = tk.DoubleVar(value=2)
        self.status = tk.StringVar(value="Open a WAV file to begin.")
        self.cursor = tk.StringVar(value="Hover over a graph for coordinates.")

    def _build_layout(self) -> None:
        """Construct the controls, plot canvases, and interaction controller.
        @return None
        @throws tk.TclError If a widget or plot canvas cannot be constructed.
        """
        self._build_toolbar()
        self._build_plot_hosts()
        self._build_cwt_controls()
        self.plots = PlotManager(self.plot_hosts)
        self.interaction = InteractionController(self.plots, self.cursor,
                                                 self.schedule_update)

    def _build_toolbar(self) -> None:
        """Build the file controls, analysis sliders, and status labels.
        @return None
        @throws tk.TclError If a toolbar widget cannot be constructed.
        """
        controls = ttk.Frame(self.root, padding=6)
        controls.pack(fill="x")
        self._build_file_buttons(controls)
        self._build_main_sliders(controls)
        ttk.Checkbutton(controls, text="Log", variable=self.log_frequency,
                        command=self.schedule_update).pack(side="left", padx=6)
        ttk.Label(self.root, textvariable=self.status).pack(fill="x")
        ttk.Label(self.root, textvariable=self.cursor).pack(fill="x")

    def _build_file_buttons(self, parent) -> None:
        """Add file-open and initially disabled export buttons.
        @param parent: Toolbar frame.
        @return None
        @throws tk.TclError If button creation fails.
        """
        ttk.Button(parent, text="Open WAV", command=self.open_file).pack(side="left", padx=6)
        self.export_button = ttk.Button(parent, text="Export results",
                                        command=self.export_results, state="disabled")
        self.export_button.pack(side="left", padx=6)

    def _build_main_sliders(self, parent) -> None:
        """Create frequency and window sliders plus standard controls.
        @param parent: Toolbar frame.
        @return None
        @throws tk.TclError If slider creation fails.
        """
        self.max_scale = add_slider(parent, "Max frequency (Hz)", self.max_freq_slider,
                                    np.log10(50), np.log10(self.max_freq_limit),
                                    self.change_max_frequency, self.max_freq)
        self.window_scale = add_slider(parent, "Window (ms)", self.window_ms,
                                       250, self.window_limit, self.change_window,
                                       self.window_readout)
        self._add_standard_sliders(parent)

    def _add_standard_sliders(self, parent) -> None:
        """Add overlap, prominence, and peak-count controls.
        @param parent: Toolbar frame.
        @return None
        @throws tk.TclError If slider creation fails.
        """
        for label, variable, low, high, step in (
            ("Overlap (%)", self.overlap, 0, 99, None),
            ("Prominence (dB)", self.prominence, 1, 30, None),
            ("Top peaks", self.peak_count, 1, 25, 1),
        ):
            add_slider(parent, label, variable, low, high,
                       self._schedule_from_slider, step=step)

    def _build_plot_hosts(self) -> None:
        """Create separate Tk frames for the first two graph canvases.
        @return None
        @throws tk.TclError If plot host frames cannot be created.
        """
        self.spectrum_host = ttk.Frame(self.root)
        self.spectrum_host.pack(fill="both", expand=True)
        self.spectrogram_host = ttk.Frame(self.root)
        self.spectrogram_host.pack(fill="both", expand=True)

    def _build_cwt_controls(self) -> None:
        """Add the CWT control frame and its graph host.
        @return None
        @throws tk.TclError If CWT controls or plot host cannot be created.
        """
        controls = ttk.LabelFrame(self.root, text="Morlet CWT parameters", padding=6)
        controls.pack(fill="x", padx=6, pady=4)
        self._add_cwt_sliders(controls)
        self.cwt_host = ttk.Frame(self.root)
        self.cwt_host.pack(fill="both", expand=True)
        self.plot_hosts = (self.spectrum_host, self.spectrogram_host, self.cwt_host)

    def _add_cwt_sliders(self, parent) -> None:
        """Create the three wavelet parameter sliders.
        @param parent: CWT parameter frame.
        @return None
        @throws tk.TclError If slider creation fails.
        """
        controls = (("Wavelet width (omega)", self.cwt_omega, 4, 16),
                    ("Voices per octave", self.cwt_voices, 4, 24),
                    ("Minimum frequency (Hz)", self.cwt_min_freq, 1, 100))
        for label, variable, low, high in controls:
            add_slider(parent, label, variable, low, high,
                       self._schedule_from_slider)

    def _schedule_from_slider(self, value: str) -> None:
        """Debounce analysis after a generic slider value changes.
        @param value: Current Tk scale value, unused by generic controls.
        @return None
        @throws tk.TclError If Tk cannot schedule the analysis.
        """
        self.schedule_update()

    def _show_warning(self, title: str, text: str) -> None:
        """Display a settings warning owned by the application window.
        @param title: Warning dialog title.
        @param text: Warning message.
        @return None
        @throws tk.TclError If the warning dialog cannot be displayed.
        """
        messagebox.showwarning(title, text, parent=self.root)

    def open_file(self) -> None:
        """Open the WAV file chooser and load a selected recording.
        @return None
        @throws tk.TclError If the file dialog or GUI update fails.
        """
        path = self._choose_file()
        if path:
            self._load_file(Path(path))

    def _choose_file(self) -> str:
        """Show the WAV file chooser at the last-used directory.
        @return Selected WAV path, or an empty string on cancellation.
        @throws tk.TclError If the file dialog fails.
        """
        return filedialog.askopenfilename(
            initialdir=str(self.last_directory),
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])

    def _load_file(self, path: Path) -> None:
        """Decode a selected WAV and handle expected loading errors.
        @param path: Selected WAV path.
        @return None
        @throws tk.TclError If GUI updates fail.
        """
        try:
            rate, audio, metadata = load_wav(path, include_metadata=True)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open WAV", str(error), parent=self.root)
            return
        if not self._accept_audio(path, rate, audio, metadata):
            return
        self._configure_loaded_file()

    def _accept_audio(self, path: Path, rate: int, audio: np.ndarray,
                      metadata: dict) -> bool:
        """Reject empty samples or store valid source audio and metadata.
        @param path: Source WAV path.
        @param rate: Source sample rate.
        @param audio: Loaded mono samples.
        @param metadata: Original WAV metadata.
        @return True when the non-empty audio was accepted.
        @throws tk.TclError If the error dialog cannot be displayed.
        """
        if len(audio) == 0:
            messagebox.showerror("Invalid WAV", "The file is empty.", parent=self.root)
            return False
        self.rate, self.audio = rate, audio
        self.file_path, self.file_metadata = path, metadata
        return True

    def _configure_loaded_file(self) -> None:
        """Reset state and configure controls for the loaded recording.
        @return None
        @throws tk.TclError If control or canvas updates fail.
        """
        self.export_button.configure(state="normal")
        self._reset_file_state()
        self._persist_directory()
        self._update_frequency_limit()
        self._update_window_limit()
        self.update_window_readout()
        self.update_graphs()

    def _reset_file_state(self) -> None:
        """Clear analysis caches and invalidate plot rebuild keys.
        @return None
        @throws None
        """
        self.current_results = None
        self.cache = AnalysisCache()
        self.interaction.region.average = None
        self.plots.reset()

    def _persist_directory(self) -> None:
        """Save the selected WAV directory and report filesystem errors.
        @return None
        @throws tk.TclError If a settings warning cannot be displayed.
        """
        self.last_directory = self.file_path.parent
        error = write_last_directory(self.last_directory)
        if error is not None:
            self._show_warning("Settings unavailable", str(error))

    def _update_frequency_limit(self) -> None:
        """Clamp the maximum frequency to the source Nyquist limit.
        @return None
        @throws tk.TclError If slider values cannot be updated.
        """
        upper = self.rate / 2
        lower = min(50, upper)
        self.max_freq_limit = upper
        self.max_freq.set(min(max(self.max_freq.get(), lower), upper))
        self.max_freq_slider.set(np.log10(self.max_freq.get()))
        self.max_scale.configure(from_=np.log10(lower), to=np.log10(upper))

    def _update_window_limit(self) -> None:
        """Set the window slider range from recording duration.
        @return None
        @throws tk.TclError If slider values cannot be updated.
        """
        duration_ms = len(self.audio) / self.rate * 1000
        self.window_limit = max(1, duration_ms / 2)
        self.window_min = min(250, self.window_limit)
        self.window_scale.configure(from_=self.window_min, to=self.window_limit)
        initial = min(max(duration_ms * 0.05, self.window_min), self.window_limit)
        self.window_ms.set(initial)

    def change_max_frequency(self, value: str) -> None:
        """Convert the logarithmic slider value and schedule analysis.
        @param value: Log10 frequency slider value.
        @return None
        @throws tk.TclError If a variable or callback cannot be updated.
        """
        self.max_freq.set(min(10 ** float(value), self.max_freq_limit))
        self.schedule_update()

    def change_window(self, value: str) -> None:
        """Quantize and clamp the window control, then schedule analysis.
        @param value: Requested window duration in milliseconds.
        @return None
        @throws tk.TclError If a variable or callback cannot be updated.
        """
        rounded = round(float(value) / 250) * 250
        self.window_ms.set(min(max(rounded, self.window_min), self.window_limit))
        self.update_window_readout()
        self.schedule_update()

    def update_window_readout(self) -> None:
        """Display the current window and its maximum value.
        @return None
        @throws tk.TclError If the readout variable cannot be updated.
        """
        self.window_readout.set(f"{self.window_ms.get():.0f} / {self.window_limit:.0f} ms")

    def schedule_update(self) -> None:
        """Cancel a pending update and debounce analysis by 250 ms.
        @return None
        @throws tk.TclError If Tk cannot cancel or schedule a callback.
        """
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(250, self.update_graphs)

    def _settings(self) -> AnalysisSettings:
        """Read the current Tk controls into an analysis settings record.
        @return Current numerical controls as an immutable record.
        @throws tk.TclError If Tk variables cannot be read.
        """
        return AnalysisSettings(
            self.max_freq.get(), self.window_ms.get(), self.overlap.get(),
            self.prominence.get(), self.peak_count.get(), self.log_frequency.get(),
            self.cwt_omega.get(), self.cwt_voices.get(), self.cwt_min_freq.get())

    def update_graphs(self) -> None:
        """Run an analysis update when valid audio is loaded.
        @return None
        @throws tk.TclError If the application cannot update GUI widgets.
        """
        self.pending = None
        if self.audio is None or len(self.audio) == 0:
            return
        self._update_analysis()

    def _update_analysis(self) -> None:
        """Prepare signal frames, run analysis, and refresh plots and status.
        @return None
        @throws ValueError If the numerical pipeline rejects current inputs.
        @throws tk.TclError If Tk cannot update status or plots.
        """
        settings = self._settings()
        prepared = prepare_analysis(self.audio, self.rate, settings, self.cache)
        self.interaction.configure_region(prepared["stft"][1], prepared["stft"][3],
                                          prepared["stft"][5], prepared["duration"])
        if self._cwt_needs_calculation(prepared, settings):
            self._show_analysis_progress()
        result = run_pipeline(self.audio, self.rate, settings,
                              self.interaction.average_region, self.cache, prepared)
        result["cwt_cache_key"] = self.cache.cwt_key
        self.current_results = result
        self.plots.update(result, settings.log_frequency, self.overlap.get(),
                          self.interaction)
        self._set_analysis_status(result)

    def _cwt_needs_calculation(self, prepared: dict,
                               settings: AnalysisSettings) -> bool:
        """Check whether current CWT settings match the cache key.
        @param prepared: Prepared signal and STFT values.
        @param settings: Current numerical controls.
        @return True when the current CWT cache key does not match.
        @throws None
        """
        key = (prepared["rate"], min(settings.cwt_min_freq, settings.max_freq * 0.9),
               settings.max_freq, settings.cwt_omega, max(1, settings.cwt_voices))
        return self.cache.cwt_key != key

    def _show_analysis_progress(self) -> None:
        """Show and flush the CWT calculation status message.
        @return None
        @throws tk.TclError If Tk cannot flush the progress message.
        """
        self.status.set("Calculating Morlet CWT...")
        self.root.update_idletasks()

    def _set_analysis_status(self, result: AnalysisResult) -> None:
        """Display source, analysis, interval, and CWT status values.
        @param result: Completed analysis result mapping.
        @return None
        @throws tk.TclError If the status variable cannot be updated.
        """
        self.status.set(
            f"Original: {self.rate} Hz | Analysis: {result['analysis_rate']} Hz | "
            f"Window: {result['nperseg'] / result['analysis_rate'] * 1000:.0f} ms | "
            f"Average: {result['average_start']:.3f}-{result['average_end']:.3f} s | "
            f"FFT bin spacing: {result['analysis_rate'] / result['nperseg']:.3f} Hz | "
            f"CWT frequencies: {len(result['cwt_frequency'])} | "
            f"CWT omega: {result['omega']:.1f}")

    def export_results(self) -> None:
        """Write all export files and report explicit success or failure.
        @return None
        @throws tk.TclError If export status or error dialogs fail.
        """
        if not self._export_ready():
            return
        self._flush_pending_update()
        self._perform_export()

    def _export_ready(self) -> bool:
        """Verify export state and explain when results are unavailable.
        @return True when a source WAV and analysis result are available.
        @throws tk.TclError If the readiness dialog cannot be displayed.
        """
        if self.file_path is not None and self.current_results is not None:
            return True
        messagebox.showerror("No results to export",
                             "Open a WAV file and wait for its analysis to finish.",
                             parent=self.root)
        return False

    def _flush_pending_update(self) -> None:
        """Run pending debounced analysis before exporting.
        @return None
        @throws tk.TclError If Tk cannot cancel or perform analysis.
        """
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
            self.update_graphs()

    def _perform_export(self) -> None:
        """Build metadata and coordinate CSV and image export.
        @return None
        @throws tk.TclError If Tk cannot render plots or display messages.
        """
        now = datetime.now()
        try:
            parameters = self._parameter_rows(now)
        except OSError as error:
            messagebox.showerror("Export failed", str(error), parent=self.root)
            return
        self.root.update_idletasks()
        outcome = write_export(self.file_path, self.current_results, parameters,
                               tuple(view.figure for view in self.plots.views),
                               f"Sound Analysis - {self.file_path.stem}",
                               self._export_details(), now)
        if outcome.success:
            self.status.set(outcome.message)
        else:
            messagebox.showerror("Export failed", outcome.message, parent=self.root)

    def _parameter_rows(self, now: datetime) -> tuple[tuple, ...]:
        """Serialize source, controls, and analysis parameters for export.
        @param now: Export creation time.
        @return Complete export parameter rows.
        @throws OSError If the source path cannot be resolved.
        """
        result = self.current_results
        return build_parameter_rows(
            self.file_path, self.rate, self.file_metadata, len(self.audio),
            result, self._settings_dict(), self._limit_dict(),
            now.isoformat(timespec="seconds"))

    def _settings_dict(self) -> dict:
        """Read current controls for export metadata.
        @return Current UI control values for parameter serialization.
        @throws tk.TclError If Tk variables cannot be read.
        """
        return {"max_freq": self.max_freq.get(), "window_ms": self.window_ms.get(),
                "overlap": self.overlap.get(), "prominence": self.prominence.get(),
                "peak_count": self.peak_count.get(),
                "log_frequency": self.log_frequency.get(),
                "cwt_min_freq": self.cwt_min_freq.get()}

    def _limit_dict(self) -> dict:
        """Return current frequency and window slider limits.
        @return Current frequency and window slider limits.
        @throws None
        """
        return {"max_freq": self.max_freq_limit, "window_min": self.window_min,
                "window_limit": self.window_limit}

    def _export_details(self) -> tuple[str, ...]:
        """Build the settings text displayed above the exported plots.
        @return Settings and source text displayed above exported plots.
        @throws tk.TclError If Tk variables cannot be read.
        """
        settings, result = self._settings_dict(), self.current_results
        scale = "logarithmic" if settings["log_frequency"] else "linear"
        return (
            f"Input: {self.file_path.name}",
            f"Sample rate: {result['analysis_rate']} Hz; duration: {result['duration']:.3f} s",
            f"Window: {settings['window_ms']:.0f} ms; overlap: {settings['overlap']}%; frequency scale: {scale}",
            f"Maximum frequency: {settings['max_freq']:.3f} Hz; peak prominence: {settings['prominence']:.1f} dB; top peaks: {settings['peak_count']}",
            f"CWT omega: {result['omega']:.1f}; voices per octave: {result['voices']}; minimum frequency: {settings['cwt_min_freq']:.3f} Hz",
            f"Average region: {result['average_start']:.3f} s to {result['average_end']:.3f} s",
            f"Cursor: {self.cursor.get()}",
            "Rendered graphs and settings; not a desktop screenshot.")

    def close(self) -> None:
        """Cancel scheduled analysis and destroy the Tk root.
        @return None
        @throws tk.TclError If Tk cannot cancel callbacks or close.
        """
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.root.destroy()


def main() -> None:
    """Create the Tk root and start the analyzer event loop.
    @return None
    @throws tk.TclError If Tk cannot create or run the application.
    """
    root = tk.Tk()
    Analyzer(root)
    root.mainloop()
