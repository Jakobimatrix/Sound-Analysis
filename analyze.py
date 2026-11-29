import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.io import wavfile
from scipy.signal import find_peaks, resample_poly, welch, spectrogram


def load_wav(path):
    rate, data = wavfile.read(path)

    if np.issubdtype(data.dtype, np.integer):
        scale = max(
            abs(np.iinfo(data.dtype).min),
            np.iinfo(data.dtype).max,
        )
        data = data.astype(np.float64) / scale
    else:
        data = data.astype(np.float64)

    if data.ndim == 2:
        data = data.mean(axis=1)

    return rate, data


def power_db(power):
    return 10 * np.log10(np.maximum(power, 1e-30))


class Analyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Low-frequency spectrum analyzer")
        self.root.geometry("1100x850")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.rate = None
        self.audio = None
        self.filtered = None
        self.filtered_rate = None
        self.pending = None

        config_root = Path(
            os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
        )
        self.last_directory_file = config_root / "sound-analysis" / "last_directory"
        self.last_directory = Path.home()
        try:
            saved_directory = self.last_directory_file.read_text(
                encoding="utf-8"
            ).strip()
        except FileNotFoundError:
            saved_directory = ""
        except OSError as error:
            messagebox.showwarning(
                "Settings unavailable",
                f"Could not read the saved file location:\n{error}",
                parent=self.root,
            )
            saved_directory = ""
        if saved_directory and Path(saved_directory).is_dir():
            self.last_directory = Path(saved_directory)

        self.max_freq = tk.DoubleVar(value=400)
        self.max_freq_slider = tk.DoubleVar(value=np.log10(400))
        self.max_freq_limit = 2000
        self.window_ms_limit = 60000
        self.window_ms_min = 250
        self.window_ms = tk.DoubleVar(value=6000)
        self.window_readout = tk.StringVar(value="6000 / 60000 ms")
        self.spectrogram_overlap_percent = tk.IntVar(value=50)
        self.prominence = tk.DoubleVar(value=6)
        self.peak_count = tk.IntVar(value=5)
        self.log_frequency = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Open a WAV file to begin.")
        self.cursor_position = tk.StringVar(
            value="Hover over a graph to see coordinates."
        )

        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")

        ttk.Button(
            controls, text="Open WAV", command=self.open_file
        ).pack(side="left", padx=8)

        frequency_frame = ttk.Frame(controls)
        frequency_frame.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(frequency_frame, text="Max frequency (Hz)").pack()
        self.max_freq_scale = ttk.Scale(
            frequency_frame,
            from_=np.log10(50),
            to=np.log10(self.max_freq_limit),
            variable=self.max_freq_slider,
            command=self.schedule_max_freq_update,
        )
        self.max_freq_scale.pack(fill="x")
        ttk.Label(frequency_frame, textvariable=self.max_freq).pack()

        window_frame = ttk.Frame(controls)
        window_frame.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(window_frame, text="Window (ms)").pack()
        self.window_ms_scale = ttk.Scale(
            window_frame,
            from_=250,
            to=self.window_ms_limit,
            variable=self.window_ms,
            command=self.schedule_window_update,
        )
        self.window_ms_scale.pack(fill="x")
        ttk.Label(window_frame, textvariable=self.window_readout).pack()

        for label, variable, low, high, step in [
            (
                "Spectrogram overlap (%)",
                self.spectrogram_overlap_percent,
                0,
                75,
                1,
            ),
            ("Prominence (dB)", self.prominence, 1, 30, None),
            ("Top peaks in legend", self.peak_count, 1, 25, 1),
        ]:
            frame = ttk.Frame(controls)
            frame.pack(side="left", fill="x", expand=True, padx=8)

            ttk.Label(frame, text=label).pack()
            ttk.Scale(
                frame,
                from_=low,
                to=high,
                variable=variable,
                command=lambda value, variable=variable, step=step: (
                    self.schedule_update(value, variable, step)
                ),
            ).pack(fill="x")

            ttk.Label(frame, textvariable=variable).pack()

        ttk.Checkbutton(
            controls,
            text="Log frequency",
            variable=self.log_frequency,
            command=self.set_frequency_scale,
        ).pack(side="left", padx=8)

        ttk.Label(root, textvariable=self.status).pack(fill="x")
        ttk.Label(root, textvariable=self.cursor_position).pack(fill="x")

        self.figure = Figure(figsize=(10, 7), constrained_layout=True)
        self.axes = self.figure.subplots(2, 1)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.crosshairs = {}
        self.crosshair_backgrounds = {}
        self.active_crosshair_axis = None
        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.canvas.mpl_connect(
            "draw_event", self.cache_crosshair_backgrounds
        )

    def open_file(self):
        path = filedialog.askopenfilename(
            initialdir=str(
                self.last_directory
                if self.last_directory.is_dir()
                else Path.home()
            ),
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")]
        )
        if not path:
            return

        self.last_directory = Path(path).parent
        try:
            self.last_directory_file.parent.mkdir(parents=True, exist_ok=True)
            self.last_directory_file.write_text(
                str(self.last_directory), encoding="utf-8"
            )
        except OSError as error:
            messagebox.showwarning(
                "Could not save file location",
                f"The file will open, but its folder could not be saved:\n{error}",
                parent=self.root,
            )

        self.rate, self.audio = load_wav(path)
        self.set_frequency_limit(self.rate / 2)
        # max window size is 50% of duration.
        duration_ms = len(self.audio) / self.rate * 1000
        self.set_window_limit(duration_ms / 2, duration_ms * 0.05)
        self.filtered = None
        self.filtered_rate = None
        self.update_graphs()

    def set_frequency_limit(self, upper):
        lower = min(upper, 2 if upper < 50 else 50)
        self.max_freq_limit = upper
        current = min(max(self.max_freq.get(), lower), upper)
        self.max_freq_scale.configure(
            from_=np.log10(lower),
            to=np.log10(upper),
        )
        self.max_freq.set(current)
        self.max_freq_slider.set(np.log10(current))

    def set_window_limit(self, upper, default):
        lower = min(250, upper, default)
        self.window_ms_limit = upper
        self.window_ms_min = lower
        self.window_ms_scale.configure(from_=lower, to=upper)
        self.window_ms.set(default)
        self.update_window_readout()

    def update_window_readout(self):
        self.window_readout.set(
            f"{self.window_ms.get():.0f} / {self.window_ms_limit:.0f} ms"
        )

    def schedule_max_freq_update(self, slider_value):
        self.max_freq.set(
            min(round(10 ** float(slider_value)), self.max_freq_limit)
        )
        self.schedule_update()

    def schedule_window_update(self, slider_value):
        value = float(slider_value)
        if value >= self.window_ms_limit - 125:
            value = self.window_ms_limit
        else:
            value = round(value / 250) * 250
        self.window_ms.set(
            min(max(value, self.window_ms_min), self.window_ms_limit)
        )
        self.update_window_readout()
        self.schedule_update()

    def schedule_update(self, _value=None, variable=None, step=None):
        if variable is not None and step is not None:
            variable.set(round(float(_value) / step) * step)

        if self.pending is not None:
            self.root.after_cancel(self.pending)

        self.pending = self.root.after(200, self.update_graphs)

    def set_frequency_scale(self):
        scale = "log" if self.log_frequency.get() else "linear"
        min_frequency = 2 if scale == "log" else 0
        self.axes[0].set_xscale(scale)
        self.axes[1].set_yscale(scale)
        self.axes[0].set_xlim(min_frequency, self.max_freq.get())
        self.axes[1].set_ylim(min_frequency, self.max_freq.get())

        if self.audio is not None:
            if self.pending is not None:
                self.root.after_cancel(self.pending)
                self.pending = None
            self.update_graphs()
        else:
            self.canvas.draw_idle()

    def on_mouse_move(self, event):
        if (
            event.inaxes in self.crosshairs
            and event.xdata is not None
            and event.ydata is not None
        ):
            active_axis = event.inaxes
            position = (
                f"Spectrum: {event.xdata:.2f} Hz, "
                f"{event.ydata:.2f} dB/Hz"
                if active_axis is self.axes[0]
                else f"Spectrogram: {event.xdata:.3f} s, "
                f"{event.ydata:.2f} Hz"
            )
        else:
            active_axis = None
            position = "Hover over a graph to see coordinates."

        previous_axis = self.active_crosshair_axis
        for axis, (vertical, horizontal) in self.crosshairs.items():
            visible = axis is active_axis
            vertical.set_visible(visible)
            horizontal.set_visible(visible)
            if visible:
                vertical.set_xdata([event.xdata, event.xdata])
                horizontal.set_ydata([event.ydata, event.ydata])

        if self.cursor_position.get() != position:
            self.cursor_position.set(position)
        self.active_crosshair_axis = active_axis

        axes_to_redraw = {
            axis for axis in (previous_axis, active_axis) if axis is not None
        }
        if not axes_to_redraw:
            return
        if not self.canvas.supports_blit:
            self.canvas.draw_idle()
            return

        for axis in axes_to_redraw:
            background = self.crosshair_backgrounds.get(axis)
            if background is None:
                self.canvas.draw_idle()
                return

            self.canvas.restore_region(background)
            if axis is active_axis:
                for artist in self.crosshairs[axis]:
                    axis.draw_artist(artist)
            self.canvas.blit(axis.bbox)

    def cache_crosshair_backgrounds(self, _event):
        if self.canvas.supports_blit:
            self.crosshair_backgrounds = {
                axis: self.canvas.copy_from_bbox(axis.bbox)
                for axis in self.axes
            }

    def close(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None

        self.root.destroy()

    def update_graphs(self):
        self.pending = None
        if self.audio is None or len(self.audio) == 0:
            return

        max_freq = self.max_freq.get()
        window_ms = self.window_ms.get()
        overlap_percent = self.spectrogram_overlap_percent.get()
        prominence = self.prominence.get()
        peak_count = self.peak_count.get()

        # Keep a generous anti-aliasing transition band.
        target_rate = min(self.rate, int(np.ceil(4 * max_freq)))

        if self.filtered_rate != target_rate:
            from math import gcd

            divisor = gcd(self.rate, target_rate)
            self.filtered = resample_poly(
                self.audio,
                target_rate // divisor,
                self.rate // divisor,
            )
            self.filtered_rate = target_rate

        audio = self.filtered
        rate = self.filtered_rate
        nperseg = min(len(audio), max(8, round(window_ms * rate / 1000)))
        overlap = nperseg // 2

        freq, power = welch(
            audio,
            fs=rate,
            window="hann",
            nperseg=nperseg,
            noverlap=overlap,
            detrend="constant",
        )

        spectrogram_overlap = round(nperseg * overlap_percent / 100)
        mask = (freq >= 2) & (freq <= max_freq)
        f = freq[mask]
        levels = power_db(power[mask])

        peaks, peak_properties = find_peaks(levels, prominence=prominence)
        peak_freq = f[peaks]
        peak_prominences = peak_properties["prominences"]

        sf, st, sp = spectrogram(
            audio,
            fs=rate,
            window="hann",
            nperseg=nperseg,
            noverlap=spectrogram_overlap,
            detrend="constant",
            scaling="density",
            mode="psd",
        )

        ax, sx = self.axes
        ax.clear()
        sx.clear()
        self.crosshairs = {}
        self.crosshair_backgrounds = {}
        self.active_crosshair_axis = None
        frequency_scale = "log" if self.log_frequency.get() else "linear"
        ax.set_xscale(frequency_scale)
        sx.set_yscale(frequency_scale)

        ax.plot(f, levels)
        top_peaks = peaks[
            np.argsort(peak_prominences)[::-1][:peak_count]
        ]
        for index, peak in enumerate(top_peaks):
            frequency = f[peak]
            level = levels[peak]
            color = colormaps["turbo"](
                index / max(len(top_peaks) - 1, 1)
            )
            ax.scatter(
                frequency,
                level,
                s=24,
                color=color,
                label=f"{frequency:.1f} Hz\n{level:.1f} dB",
                zorder=3,
            )
        ax.set(
            title="Average spectrum",
            xlabel="Frequency (Hz)",
            ylabel="PSD (dB/Hz)",
            xlim=(2 if frequency_scale == "log" else 0, max_freq),
        )
        ax.grid(alpha=0.3)
        if top_peaks.size:
            ax.legend(
                fontsize=8,
                loc="upper right",
                ncol=min(3, top_peaks.size),
            )

        smask = (sf >= 2) & (sf <= max_freq)
        frequency_indices = np.flatnonzero(smask)
        frequency_spacing = sf[1] - sf[0]
        frequency_edges = (
            np.arange(frequency_indices[0], frequency_indices[-1] + 2) - 0.5
        ) * frequency_spacing
        time_step = (nperseg - spectrogram_overlap) / rate
        time_edges = (
            st[0]
            - time_step / 2
            + np.arange(len(st) + 1) * time_step
        )
        sx.pcolormesh(
            time_edges,
            frequency_edges,
            power_db(sp[smask]),
            shading="flat",
        )
        sx.set(
            title="Spectrogram",
            xlabel=f"Time (s; {overlap_percent}% window overlap)",
            ylabel="Frequency (Hz)",
            xlim=(0, len(audio) / rate),
            ylim=(2 if frequency_scale == "log" else 0, max_freq),
        )

        for axis in self.axes:
            x_midpoint = sum(axis.get_xlim()) / 2
            y_midpoint = sum(axis.get_ylim()) / 2
            vertical = axis.axvline(
                x_midpoint,
                color="magenta",
                linestyle="--",
                linewidth=0.8,
                alpha=0.8,
                visible=False,
                zorder=10,
                animated=self.canvas.supports_blit,
            )
            horizontal = axis.axhline(
                y_midpoint,
                color="magenta",
                linestyle="--",
                linewidth=0.8,
                alpha=0.8,
                visible=False,
                zorder=10,
                animated=self.canvas.supports_blit,
            )
            self.crosshairs[axis] = (vertical, horizontal)

        self.status.set(
            f"Original: {self.rate} Hz | "
            f"Analysis: {rate} Hz | "
            f"Window: {nperseg / rate * 1000:.0f} ms | "
            f"Spectrogram overlap: {overlap_percent}% | "
            f"Spectrogram hop: {time_step * 1000:.0f} ms | "
            f"FFT bin spacing: {rate / nperseg:.3f} Hz | "
            f"Peaks: {len(peaks)}"
        )

        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = Analyzer(root)
    root.mainloop()