"""Create and update the analyzer's three independent plot canvases."""

from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..analysis.spectral import power_db
from ..models import AnalysisResult


@dataclass
class PlotView:
    """Pair one Matplotlib figure, axis, and Tk canvas."""

    figure: Figure
    axis: object
    canvas: FigureCanvasTkAgg


def create_plot_view(parent, size: tuple[float, float]) -> PlotView:
    """Create and pack one figure, axis, and Tk canvas.
    @param parent: Parent Tk frame.
    @param size: Figure width and height in inches.
    @return A packed figure, axis, and Tk canvas.
    @throws tk.TclError If Tk cannot create a canvas.
    """
    figure = Figure(figsize=size, constrained_layout=True)
    axis = figure.subplots()
    canvas = FigureCanvasTkAgg(figure, master=parent)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return PlotView(figure, axis, canvas)


class PlotManager:
    """Own the three plot views and their rebuild keys."""

    def __init__(self, parents: tuple):
        """Create the three plot views and initialize their rebuild keys.
        @param parents: Spectrum, spectrogram, and CWT parent frames.
        @return None
        @throws tk.TclError If Tk cannot create plot canvases.
        """
        self.spectrum = create_plot_view(parents[0], (10, 2.5))
        self.spectrogram = create_plot_view(parents[1], (10, 2.5))
        self.cwt = create_plot_view(parents[2], (10, 3))
        self.spectrogram_key = None
        self.cwt_key = None

    @property
    def views(self) -> tuple[PlotView, PlotView, PlotView]:
        """Return plot views in display and export order.
        @return Plot views in export and layout order.
        @throws None
        """
        return self.spectrum, self.spectrogram, self.cwt

    @property
    def axes(self) -> tuple[object, object, object]:
        """Return spectrum, spectrogram, and CWT axes.
        @return Spectrum, spectrogram, and CWT axes.
        @throws None
        """
        return tuple(view.axis for view in self.views)

    @property
    def canvases(self) -> dict:
        """Map each plot axis to its independent canvas.
        @return Mapping from each plot axis to its canvas.
        @throws None
        """
        return {view.axis: view.canvas for view in self.views}

    def reset(self) -> None:
        """Invalidate plot keys and restore constrained figure layouts.
        @return None
        @throws None
        """
        self.spectrogram_key = None
        self.cwt_key = None
        for view in self.views:
            view.figure.set_layout_engine("constrained")

    def update(self, results: AnalysisResult, log_scale: bool, overlap: int,
               interaction) -> tuple[bool, bool]:
        """Update the spectrum and rebuild only changed time-frequency plots.
        @param results: Complete current analysis result mapping.
        @param log_scale: Whether frequency axes use logarithmic scale.
        @param overlap: STFT overlap percentage for the axis label.
        @param interaction: Interaction controller managing plot artists.
        @return Whether the spectrogram and CWT were rebuilt.
        @throws ValueError If Matplotlib rejects plot data or limits.
        """
        scale = "log" if log_scale else "linear"
        lower = results["min_freq"] if log_scale else 0
        keys = self._plot_keys(results, lower, scale)
        rebuild_s, rebuild_c = keys[0] != self.spectrogram_key, keys[1] != self.cwt_key
        rebuilt = {self.spectrum.axis}
        if rebuild_s:
            rebuilt.add(self.spectrogram.axis)
        if rebuild_c:
            rebuilt.add(self.cwt.axis)
        self._clear_rebuilt_axes(rebuild_s, rebuild_c, interaction)
        self._render_spectrum(results, scale, lower)
        if rebuild_s:
            self._render_spectrogram(results, scale, lower, overlap)
            self.spectrogram_key = keys[0]
        if rebuild_c:
            self._render_cwt(results, scale, lower)
            self.cwt_key = keys[1]
        self._refresh_interaction(rebuilt, interaction)
        self._draw(rebuild_s, rebuild_c, interaction)
        return rebuild_s, rebuild_c

    def _refresh_interaction(self, rebuilt: set, interaction) -> None:
        """Recreate interaction artists and reposition boundaries.
        @param rebuilt: Axes rebuilt during this plot update.
        @param interaction: Interaction controller.
        @return None
        @throws None
        """
        interaction.add_artists(rebuilt)
        interaction.update_region_lines()

    def _plot_keys(self, result: AnalysisResult, lower: float, scale: str) -> tuple:
        """Build independent spectrogram and CWT rebuild keys.
        @param result: Current analysis data.
        @param lower: Lower axis frequency bound.
        @param scale: Frequency scale name.
        @return Separate spectrogram and CWT rebuild keys.
        @throws None
        """
        duration = result["duration"]
        stft = (result["analysis_rate"], result["nperseg"],
                result["spectrogram_overlap"], result["min_freq"],
                result["max_freq"], scale, duration)
        cache = result["cwt_cache_key"]
        return stft, (cache, lower, duration, scale)

    def _clear_rebuilt_axes(self, rebuild_s: bool, rebuild_c: bool,
                            interaction) -> None:
        """Remove interaction artists and clear axes that need rebuilding.
        @param rebuild_s: Whether to clear the spectrogram.
        @param rebuild_c: Whether to clear the CWT.
        @param interaction: Interaction controller.
        @return None
        @throws None
        """
        rebuilt = {self.spectrum.axis}
        if rebuild_s:
            rebuilt.add(self.spectrogram.axis)
        if rebuild_c:
            rebuilt.add(self.cwt.axis)
        interaction.remove_artists(rebuilt)
        for axis in rebuilt:
            axis.clear()

    def _render_spectrum(self, result: AnalysisResult, scale: str, lower: float) -> None:
        """Draw Welch, CWT average, and detected peaks.
        @param result: Current analysis data.
        @param scale: Frequency scale name.
        @param lower: Lower axis frequency bound.
        @return None
        @throws ValueError If axis limits are invalid.
        """
        axis = self.spectrum.axis
        axis.set_xscale(scale)
        self._draw_average_curves(axis, result)
        self._draw_peaks(axis, result)
        axis.set(title="Average spectrum", xlabel="Frequency (Hz)",
                 ylabel="PSD (dB/Hz)", xlim=(lower, result["max_freq"]))
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, loc="upper right")

    def _draw_average_curves(self, axis, result: AnalysisResult) -> None:
        """Draw the frequency-limited Welch and CWT average curves.
        @param axis: Spectrum axis.
        @param result: Current analysis data.
        @return None
        @throws None
        """
        welch_db = power_db(result["welch_power"])
        cwt_db = power_db(result["cwt_average_psd"])
        mask = ((result["welch_frequency"] >= result["min_freq"]) &
                (result["welch_frequency"] <= result["max_freq"]))
        axis.plot(result["welch_frequency"][mask], welch_db[mask],
                  label="Welch PSD")
        axis.plot(result["cwt_frequency"], cwt_db, label="CWT average",
                  linestyle="--")

    def _draw_peaks(self, axis, result: AnalysisResult) -> None:
        """Draw peaks selected for display.
        @param axis: Spectrum axis.
        @param result: Current analysis data.
        @return None
        @throws None
        """
        indices = np.flatnonzero(result["peak_selected"])
        for order, index in enumerate(indices):
            self._draw_peak(axis, result, index, order, len(indices))

    def _draw_peak(self, axis, result: AnalysisResult, index: int, order: int,
                   count: int) -> None:
        """Draw one prominence-ranked peak and its legend label.
        @param axis: Spectrum axis.
        @param result: Current analysis data.
        @param index: Index into prominence-ranked peak arrays.
        @param order: Position among displayed peaks.
        @param count: Number of displayed peaks.
        @return None
        @throws None
        """
        color = colormaps["turbo"](order / max(count - 1, 1))
        frequency = result["peak_frequency"][index]
        level = result["peak_level_db"][index]
        axis.scatter(frequency, level, s=24, color=color, zorder=3,
                     label=f"{frequency:.1f} Hz, {level:.1f} dB")

    def _render_spectrogram(self, result: AnalysisResult, scale: str, lower: float,
                            overlap: int) -> None:
        """Draw the STFT power map and its axis labels.
        @param result: Current analysis data.
        @param scale: Frequency scale name.
        @param lower: Lower axis frequency bound.
        @param overlap: STFT overlap percentage.
        @return None
        @throws ValueError If Matplotlib rejects the plot data.
        """
        axis = self.spectrogram.axis
        axis.set_yscale(scale)
        mask = ((result["stft_frequency"] >= result["min_freq"]) &
                (result["stft_frequency"] <= result["max_freq"]))
        if np.any(mask):
            axis.pcolormesh(result["stft_time"], result["stft_frequency"][mask],
                            power_db(result["stft_power"][mask]), shading="nearest")
        axis.set(title="Spectrogram", xlabel=f"Time (s; {overlap}% overlap)",
                 ylabel="Frequency (Hz)", xlim=(0, result["duration"]),
                 ylim=(lower, result["max_freq"]))

    def _render_cwt(self, result: AnalysisResult, scale: str, lower: float) -> None:
        """Draw the Morlet CWT power map and its axis labels.
        @param result: Current analysis data.
        @param scale: Frequency scale name.
        @param lower: Lower axis frequency bound.
        @return None
        @throws ValueError If Matplotlib rejects the plot data.
        """
        axis = self.cwt.axis
        axis.set_yscale(scale)
        axis.pcolormesh(result["cwt_time"], result["cwt_frequency"],
                        power_db(result["cwt_power"]), shading="nearest")
        axis.set(title="Morlet CWT", xlabel="Time (s)", ylabel="Frequency (Hz)",
                 xlim=(0, result["duration"]),
                 ylim=(lower, result["max_freq"]))

    def _draw(self, rebuild_s: bool, rebuild_c: bool, interaction) -> None:
        """Schedule drawing for all three plot canvases.
        @param rebuild_s: Whether the spectrogram was rebuilt.
        @param rebuild_c: Whether the CWT was rebuilt.
        @param interaction: Interaction controller for blitting.
        @return None
        @throws tk.TclError If Tk cannot schedule canvas drawing.
        """
        self.spectrum.canvas.draw_idle()
        self._draw_one(self.spectrogram, rebuild_s, interaction)
        self._draw_one(self.cwt, rebuild_c, interaction)

    def _draw_one(self, view: PlotView, rebuilt: bool, interaction) -> None:
        """Draw a rebuilt canvas or blit an unchanged axis.
        @param view: Plot view to redraw.
        @param rebuilt: Whether this axis was rebuilt.
        @param interaction: Interaction controller for blitting.
        @return None
        @throws tk.TclError If Tk cannot schedule canvas drawing.
        """
        if rebuilt:
            view.canvas.draw_idle()
        else:
            interaction.redraw_axes((view.axis,))

