import csv
from io import BytesIO
import os
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import gcd
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps, font_manager
from matplotlib.backend_bases import cursors
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.io import wavfile
from scipy.signal import fftconvolve, find_peaks, resample_poly
from scipy.signal import spectrogram, welch


def load_wav(path, include_metadata=False):
    rate, data = wavfile.read(path)
    metadata = {
        "sample_count": len(data),
        "channel_count": 1 if data.ndim == 1 else data.shape[1],
        "dtype": str(data.dtype),
    }

    if data.dtype == np.uint8:
        data = (data.astype(np.float64) - 128) / 128
    elif np.issubdtype(data.dtype, np.integer):
        scale = max(
            abs(np.iinfo(data.dtype).min),
            np.iinfo(data.dtype).max,
        )
        data = data.astype(np.float64) / scale
    else:
        data = data.astype(np.float64)

    if data.ndim == 2:
        data = data.mean(axis=1)

    if include_metadata:
        return rate, data, metadata
    return rate, data


def power_db(power):
    return 10 * np.log10(np.maximum(power, 1e-30))


def average_cwt_psd(
    cwt_time,
    cwt_freq,
    cwt_power,
    rate,
    start_time,
    end_time,
    omega,
):
    average_power = np.full(len(cwt_freq), np.nan)
    sample_indices = np.rint(cwt_time * rate).astype(np.int64)
    start_sample = round(start_time * rate)
    end_sample = round(end_time * rate)

    for i, frequency in enumerate(cwt_freq):
        sigma_samples = omega * rate / (2 * np.pi * frequency)
        radius = max(1, int(np.ceil(4 * sigma_samples)))
        valid = (
            (sample_indices >= start_sample + radius)
            & (sample_indices + radius < end_sample)
        )
        if np.any(valid):
            average_power[i] = np.mean(cwt_power[i, valid])

    return 2 * average_power / rate


def average_cwt_psd_db(
    cwt_time,
    cwt_freq,
    cwt_power,
    rate,
    start_time,
    end_time,
    omega,
):
    return power_db(
        average_cwt_psd(
            cwt_time,
            cwt_freq,
            cwt_power,
            rate,
            start_time,
            end_time,
            omega,
        )
    )


def write_series_csv(path, coordinate_name, value_name, coordinates, values):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((coordinate_name, value_name))
        writer.writerows(
            (
                coordinate,
                value if np.isfinite(value) else "",
            )
            for coordinate, value in zip(coordinates, values)
        )


def write_audio_csv(path, values, rate):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time_s", "audio_amplitude"))
        writer.writerows(
            (
                index / rate,
                value if np.isfinite(value) else "",
            )
            for index, value in enumerate(values)
        )


def write_time_frequency_csv(
    path, frequencies, times, values, transform=None
):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "frequency_hz",
            *(f"time_s={time_value:.9g}" for time_value in times),
        ))
        for frequency, row in zip(frequencies, values):
            output_row = transform(row) if transform is not None else row
            writer.writerow((
                frequency,
                *(
                    value if np.isfinite(value) else ""
                    for value in output_row
                ),
            ))


def write_results_image(path, figures, title, details):
    graph_images = []
    for figure in figures:
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=figure.dpi)
        buffer.seek(0)
        with Image.open(buffer) as image:
            graph_images.append(image.convert("RGB"))

    width = max(image.width for image in graph_images)
    padding = 16
    font_path = font_manager.findfont("DejaVu Sans")
    title_font = ImageFont.truetype(font_path, 20)
    detail_font = ImageFont.truetype(font_path, 15)
    text_image = Image.new("RGB", (width, 1), "white")
    draw = ImageDraw.Draw(text_image)
    max_text_width = width - 2 * padding
    wrapped_details = []
    for detail in details:
        words = detail.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if line and draw.textlength(candidate, font=detail_font) > max_text_width:
                wrapped_details.append(line)
                line = word
            else:
                line = candidate
        if line:
            wrapped_details.append(line)

    title_height = 30
    detail_height = 22
    panel_height = (
        2 * padding + title_height + detail_height * len(wrapped_details)
    )
    output = Image.new(
        "RGB",
        (width, panel_height + sum(image.height for image in graph_images)),
        "white",
    )
    draw = ImageDraw.Draw(output)
    draw.text((padding, padding), title, fill="#202020", font=title_font)
    y = padding + title_height
    for detail in wrapped_details:
        draw.text((padding, y), detail, fill="#404040", font=detail_font)
        y += detail_height

    for image in graph_images:
        output.paste(image, (0, panel_height))
        panel_height += image.height
    output.save(path)


def frequency_edges(frequencies):
    """Return logarithmically spaced bin edges."""
    if len(frequencies) == 1:
        return np.array([
            frequencies[0] / np.sqrt(2),
            frequencies[0] * np.sqrt(2),
        ])

    middle = np.sqrt(frequencies[:-1] * frequencies[1:])

    return np.concatenate((
        [frequencies[0] ** 2 / middle[0]],
        middle,
        [frequencies[-1] ** 2 / middle[-1]],
    ))


def morlet_cwt(audio, rate, frequencies, omega0, max_columns=1500):
    """
    Calculate a complex Morlet CWT.

    Each wavelet is normalized to unit discrete L2 energy.
    The returned power is relative wavelet power, not PSD.

    Time columns are reduced after convolution to limit plot size.
    """
    step = max(1, int(np.ceil(len(audio) / max_columns)))
    sample_indices = np.arange(0, len(audio), step)
    times = sample_indices / rate

    power = np.empty(
        (len(frequencies), len(sample_indices)),
        dtype=np.float64,
    )
    if len(frequencies) == 0:
        return times, power

    def calculate_frequency(item):
        i, frequency = item
        # Gaussian standard deviation in samples.
        sigma = omega0 * rate / (2 * np.pi * frequency)

        # Truncate the Gaussian at four standard deviations.
        radius = max(1, int(np.ceil(4 * sigma)))
        t = np.arange(-radius, radius + 1, dtype=np.float64)

        phase = 2 * np.pi * frequency * t / rate

        # The correction makes the Morlet wavelet approximately
        # zero-mean even for smaller omega0 values.
        correction = np.exp(-0.5 * omega0 ** 2)

        wavelet = (
            np.exp(1j * phase) - correction
        ) * np.exp(-0.5 * (t / sigma) ** 2)

        wavelet /= np.sqrt(np.sum(np.abs(wavelet) ** 2))

        # Correlation with the complex wavelet.
        kernel = np.conj(wavelet[::-1])
        coefficients = fftconvolve(audio, kernel, mode="same")

        return i, np.abs(coefficients[sample_indices]) ** 2

    workers = min(4, len(frequencies), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, row_power in executor.map(
            calculate_frequency, enumerate(frequencies)
        ):
            power[i] = row_power

    return times, power


class Analyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Low-frequency spectrum analyzer")
        self.root.geometry("1200x1000")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.rate = None
        self.audio = None
        self.file_path = None
        self.file_metadata = None
        self.filtered = None
        self.filtered_rate = None
        self.pending = None
        self.cwt_cache = None
        self.current_results = None

        config_root = Path(
            os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
        )
        self.last_directory_file = config_root / "sound-analysis" / "last_directory"
        self.last_directory = Path.home()

        try:
            saved = self.last_directory_file.read_text(
                encoding="utf-8"
            ).strip()
            if saved and Path(saved).is_dir():
                self.last_directory = Path(saved)
        except FileNotFoundError:
            pass
        except OSError as error:
            messagebox.showwarning(
                "Settings unavailable", str(error), parent=root
            )

        self.max_freq = tk.DoubleVar(value=400)
        self.max_freq_slider = tk.DoubleVar(value=np.log10(400))
        self.max_freq_limit = 2000

        self.window_ms = tk.DoubleVar(value=6000)
        self.window_limit = 60000
        self.window_min = 250
        self.window_readout = tk.StringVar(value="6000 ms")

        self.overlap = tk.IntVar(value=50)
        self.prominence = tk.DoubleVar(value=6)
        self.peak_count = tk.IntVar(value=5)
        self.log_frequency = tk.BooleanVar(value=False)

        self.cwt_omega = tk.DoubleVar(value=6)
        self.cwt_voices = tk.IntVar(value=12)
        self.cwt_min_freq = tk.DoubleVar(value=2)

        self.status = tk.StringVar(value="Open a WAV file to begin.")
        self.cursor = tk.StringVar(value="Hover over a graph for coordinates.")

        controls = ttk.Frame(root, padding=6)
        controls.pack(fill="x")

        ttk.Button(
            controls, text="Open WAV", command=self.open_file
        ).pack(side="left", padx=6)

        self.export_button = ttk.Button(
            controls,
            text="Export results",
            command=self.export_results,
            state="disabled",
        )
        self.export_button.pack(side="left", padx=6)

        self.max_scale = self.add_slider(
            controls, "Max frequency (Hz)", self.max_freq_slider,
            np.log10(50), np.log10(self.max_freq_limit),
            self.change_max_frequency,
            readout=self.max_freq,
        )

        self.window_scale = self.add_slider(
            controls, "Window (ms)", self.window_ms,
            250, self.window_limit,
            self.change_window,
            readout=self.window_readout,
        )

        self.add_slider(
            controls, "Overlap (%)", self.overlap, 0, 75
        )
        self.add_slider(
            controls, "Prominence (dB)", self.prominence, 1, 30
        )
        self.add_slider(
            controls, "Top peaks", self.peak_count, 1, 25,
            step=1,
        )

        ttk.Checkbutton(
            controls,
            text="Log",
            variable=self.log_frequency,
            command=self.schedule_update,
        ).pack(side="left", padx=6)

        ttk.Label(root, textvariable=self.status).pack(fill="x")
        ttk.Label(root, textvariable=self.cursor).pack(fill="x")

        # Keep each graph on its own canvas so unchanged plots need not redraw.
        self.figure = Figure(figsize=(10, 2.5), constrained_layout=True)
        spectrum_axis = self.figure.subplots()
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.spectrogram_figure = Figure(
            figsize=(10, 2.5), constrained_layout=True
        )
        spectrogram_axis = self.spectrogram_figure.subplots()
        self.spectrogram_canvas = FigureCanvasTkAgg(
            self.spectrogram_figure, master=root
        )
        self.spectrogram_canvas.get_tk_widget().pack(
            fill="both", expand=True
        )
        self.axes = [spectrum_axis, spectrogram_axis]

        # Controls between the spectrogram and CWT.
        cwt_controls = ttk.LabelFrame(
            root, text="Morlet CWT parameters", padding=6
        )
        cwt_controls.pack(fill="x", padx=6, pady=4)

        self.add_slider(
            cwt_controls, "Wavelet width (omega)", self.cwt_omega,
            4, 16,
        )
        self.add_slider(
            cwt_controls, "Voices per octave", self.cwt_voices,
            4, 24,
        )
        self.add_slider(
            cwt_controls, "Minimum frequency (Hz)", self.cwt_min_freq,
            1, 100,
        )

        # Third graph.
        self.cwt_figure = Figure(figsize=(10, 3), constrained_layout=True)
        self.cwt_axis = self.cwt_figure.subplots()
        self.cwt_canvas = FigureCanvasTkAgg(self.cwt_figure, master=root)
        self.cwt_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.spectrogram_plot_key = None
        self.cwt_plot_key = None
        self.crosshairs = {}
        self.region_lines = {}
        self.crosshair_backgrounds = {}
        self.active_axis = None
        self.dragging_boundary = None
        self.translating_region = False
        self.translation_anchor_index = None
        self.translation_region_indices = None
        self.average_region = None
        self.region_indices = (0, 0)
        self.stft_times = np.empty(0)
        self.minimum_region_gap = 1
        self.axis_canvases = {
            self.axes[0]: self.canvas,
            self.axes[1]: self.spectrogram_canvas,
        }
        self.axis_canvases[self.cwt_axis] = self.cwt_canvas
        self.canvas_cursors = {
            self.canvas: cursors.SELECT_REGION,
            self.spectrogram_canvas: cursors.SELECT_REGION,
            self.cwt_canvas: cursors.SELECT_REGION,
        }

        for canvas in (
            self.canvas,
            self.spectrogram_canvas,
            self.cwt_canvas,
        ):
            canvas.set_cursor(cursors.SELECT_REGION)
            canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
            canvas.mpl_connect("button_press_event", self.on_mouse_press)
            canvas.mpl_connect("button_release_event", self.on_mouse_release)
            canvas.mpl_connect("figure_leave_event", self.on_figure_leave)
            canvas.mpl_connect(
                "draw_event", self.cache_crosshair_backgrounds
            )

    def add_slider(
        self, parent, label, variable, low, high,
        command=None, readout=None, step=None,
    ):
        frame = ttk.Frame(parent)
        frame.pack(side="left", fill="x", expand=True, padx=5)

        ttk.Label(frame, text=label).pack()

        def changed(value):
            if step is not None:
                value = round(float(value) / step) * step
                variable.set(value)

            if command is not None:
                command(value)
            else:
                self.schedule_update()

        scale = ttk.Scale(
            frame,
            from_=low,
            to=high,
            variable=variable,
            command=changed,
        )
        scale.pack(fill="x")

        ttk.Label(
            frame, textvariable=readout or variable
        ).pack()

        return scale

    def open_file(self):
        path = filedialog.askopenfilename(
            initialdir=str(self.last_directory),
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            rate, audio, metadata = load_wav(path, include_metadata=True)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open WAV", str(error))
            return

        if len(audio) == 0:
            messagebox.showerror("Invalid WAV", "The file is empty.")
            return

        self.rate = rate
        self.audio = audio
        self.file_path = Path(path)
        self.file_metadata = metadata
        self.export_button.configure(state="normal")
        self.filtered = None
        self.filtered_rate = None
        self.cwt_cache = None
        self.current_results = None
        self.average_region = None
        self.spectrogram_plot_key = None
        self.cwt_plot_key = None
        for figure in (
            self.figure,
            self.spectrogram_figure,
            self.cwt_figure,
        ):
            figure.set_layout_engine("constrained")

        self.last_directory = Path(path).parent

        try:
            self.last_directory_file.parent.mkdir(
                parents=True, exist_ok=True
            )
            self.last_directory_file.write_text(
                str(self.last_directory), encoding="utf-8"
            )
        except OSError as error:
            messagebox.showwarning("Settings unavailable", str(error))

        upper = self.rate / 2
        lower = min(50, upper)
        self.max_freq_limit = upper
        self.max_freq.set(min(max(self.max_freq.get(), lower), upper))
        self.max_freq_slider.set(np.log10(self.max_freq.get()))
        self.max_scale.configure(
            from_=np.log10(lower),
            to=np.log10(upper),
        )

        duration_ms = len(audio) / rate * 1000
        self.window_limit = max(1, duration_ms / 2)
        self.window_min = min(250, self.window_limit)
        self.window_scale.configure(
            from_=self.window_min,
            to=self.window_limit,
        )
        self.window_ms.set(
            min(
                max(duration_ms * 0.05, self.window_min),
                self.window_limit,
            )
        )
        self.update_window_readout()
        self.update_graphs()

    def change_max_frequency(self, value):
        self.max_freq.set(
            min(10 ** float(value), self.max_freq_limit)
        )
        self.schedule_update()

    def change_window(self, value):
        value = round(float(value) / 250) * 250
        self.window_ms.set(
            min(max(value, self.window_min), self.window_limit)
        )
        self.update_window_readout()
        self.schedule_update()

    def update_window_readout(self):
        self.window_readout.set(
            f"{self.window_ms.get():.0f} / "
            f"{self.window_limit:.0f} ms"
        )

    def schedule_update(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)

        self.pending = self.root.after(250, self.update_graphs)

    def write_result_csvs(self, output_folder):
        results = self.current_results
        write_audio_csv(
            output_folder / "result_analysis_audio.csv",
            results["analysis_audio"],
            results["analysis_rate"],
        )
        write_series_csv(
            output_folder / "result_welch_psd_linear.csv",
            "frequency_hz",
            "psd_power_per_hz",
            results["welch_frequency"],
            results["welch_power"],
        )
        write_series_csv(
            output_folder / "result_welch_psd_db_hz.csv",
            "frequency_hz",
            "psd_db_hz",
            results["welch_frequency"],
            power_db(results["welch_power"]),
        )
        write_series_csv(
            output_folder / "result_cwt_average_psd_linear.csv",
            "frequency_hz",
            "psd_power_per_hz",
            results["cwt_frequency"],
            results["cwt_average_psd"],
        )
        write_series_csv(
            output_folder / "result_cwt_average_psd_db_hz.csv",
            "frequency_hz",
            "psd_db_hz",
            results["cwt_frequency"],
            power_db(results["cwt_average_psd"]),
        )
        write_time_frequency_csv(
            output_folder / "result_stft_psd_linear.csv",
            results["stft_frequency"],
            results["stft_time"],
            results["stft_power"],
        )
        write_time_frequency_csv(
            output_folder / "result_stft_psd_db_hz.csv",
            results["stft_frequency"],
            results["stft_time"],
            results["stft_power"],
            transform=power_db,
        )
        write_time_frequency_csv(
            output_folder / "result_cwt_power_linear.csv",
            results["cwt_frequency"],
            results["cwt_time"],
            results["cwt_power"],
        )
        write_time_frequency_csv(
            output_folder / "result_cwt_power_db.csv",
            results["cwt_frequency"],
            results["cwt_time"],
            results["cwt_power"],
            transform=power_db,
        )
        with (output_folder / "result_detected_peaks.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow((
                "rank",
                "frequency_hz",
                "level_db_hz",
                "prominence_db",
                "selected_for_display",
            ))
            for rank, (frequency, level, prominence, selected) in enumerate(
                zip(
                    results["peak_frequency"],
                    results["peak_level_db"],
                    results["peak_prominence_db"],
                    results["peak_selected"],
                ),
                start=1,
            ):
                writer.writerow((
                    rank,
                    frequency,
                    level,
                    prominence,
                    selected,
                ))

    def write_parameters_csv(self, path, created_at):
        results = self.current_results
        source_duration = len(self.audio) / self.rate
        parameters = (
            ("export_created_at", created_at, "local time"),
            ("input_file_name", self.file_path.name, ""),
            ("input_file_path", str(self.file_path.resolve()), ""),
            ("source_sample_rate_hz", self.rate, "Hz"),
            (
                "source_sample_count",
                self.file_metadata["sample_count"],
                "frames",
            ),
            (
                "source_channel_count",
                self.file_metadata["channel_count"],
                "channels",
            ),
            ("source_duration_s", source_duration, "s"),
            ("source_audio_dtype", self.file_metadata["dtype"], ""),
            (
                "audio_conversion",
                "integer PCM normalized; channels averaged to mono; "
                "float samples cast to float64",
                "",
            ),
            ("loaded_mono_sample_count", len(self.audio), "samples"),
            ("analysis_sample_rate_hz", results["analysis_rate"], "Hz"),
            (
                "analysis_sample_count",
                len(results["analysis_audio"]),
                "samples",
            ),
            ("analysis_duration_s", results["duration"], "s"),
            ("maximum_frequency_hz", self.max_freq.get(), "Hz"),
            (
                "maximum_frequency_slider_limit_hz",
                self.max_freq_limit,
                "Hz",
            ),
            ("minimum_frequency_hz", results["min_freq"], "Hz"),
            ("window_slider_ms", self.window_ms.get(), "ms"),
            ("window_slider_min_ms", self.window_min, "ms"),
            ("window_slider_max_ms", self.window_limit, "ms"),
            ("window_samples", results["nperseg"], "samples"),
            ("overlap_percent", self.overlap.get(), "%"),
            (
                "stft_overlap_samples",
                results["spectrogram_overlap"],
                "samples",
            ),
            ("stft_hop_samples", results["hop_samples"], "samples"),
            (
                "stft_frequency_bin_spacing_hz",
                results["analysis_rate"] / results["nperseg"],
                "Hz",
            ),
            ("welch_overlap_samples", results["welch_overlap"], "samples"),
            ("prominence_threshold_db", self.prominence.get(), "dB"),
            ("requested_top_peak_count", self.peak_count.get(), "peaks"),
            (
                "frequency_scale",
                "log" if self.log_frequency.get() else "linear",
                "",
            ),
            ("average_region_start_s", results["average_start"], "s"),
            ("average_region_end_s", results["average_end"], "s"),
            ("cwt_omega", results["omega"], ""),
            ("cwt_voices_per_octave", results["voices"], "voices/octave"),
            ("cwt_min_frequency_slider_hz", self.cwt_min_freq.get(), "Hz"),
            ("cwt_min_frequency_used_hz", results["cwt_min"], "Hz"),
            (
                "cwt_frequency_count",
                len(results["cwt_frequency"]),
                "frequencies",
            ),
            (
                "cwt_time_column_count",
                len(results["cwt_time"]),
                "columns",
            ),
            ("cwt_max_time_columns", 1500, "columns"),
            (
                "stft_frequency_bin_count",
                len(results["stft_frequency"]),
                "bins",
            ),
            (
                "stft_time_frame_count",
                len(results["stft_time"]),
                "frames",
            ),
            ("stft_window", "hann", ""),
            ("stft_scaling", "density", ""),
            ("stft_detrend", "constant", ""),
            ("welch_window", "hann", ""),
            ("welch_detrend", "constant", ""),
            ("cwt_wavelet", "complex Morlet", ""),
            ("cwt_frequency_spacing", "logarithmic", ""),
            ("cwt_normalization", "unit discrete L2 energy", ""),
            ("cwt_gaussian_support_sigma", 4, "sigma"),
            ("resampling_method", "scipy.signal.resample_poly", ""),
            (
                "results_csv_layout",
                "one file per dataset; curves use coordinate/value columns; "
                "matrix rows are frequencies and columns are times",
                "",
            ),
            (
                "results_png_contents",
                "rendered graphs and settings; desktop screenshot unavailable",
                "",
            ),
            ("missing_numeric_values", "empty cells represent NaN", ""),
        )
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("parameter", "value", "unit"))
            writer.writerows(parameters)

    def export_results(self):
        if self.file_path is None or self.current_results is None:
            messagebox.showerror(
                "No results to export",
                "Open a WAV file and wait for its analysis to finish.",
                parent=self.root,
            )
            return

        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
            self.update_graphs()

        results = self.current_results
        now = datetime.now()
        created_at = now.isoformat(timespec="seconds")
        folder_name = (
            f"{self.file_path.stem}_{now.strftime('%Y_%m_%d_%H_%M')}"
        )
        export_folder = self.file_path.parent / folder_name
        suffix = 2
        while export_folder.exists():
            export_folder = self.file_path.parent / (
                f"{folder_name}_{suffix:02d}"
            )
            suffix += 1

        try:
            export_folder.mkdir()
            self.root.update_idletasks()
            self.write_result_csvs(export_folder)
            self.write_parameters_csv(
                export_folder / "parameters.csv", created_at
            )
            write_results_image(
                export_folder / "results.png",
                (
                    self.figure,
                    self.spectrogram_figure,
                    self.cwt_figure,
                ),
                f"Sound Analysis - {self.file_path.stem}",
                (
                    f"Input: {self.file_path.name}",
                    f"Sample rate: {results['analysis_rate']} Hz; "
                    f"duration: {results['duration']:.3f} s",
                    f"Window: {self.window_ms.get():.0f} ms; "
                    f"overlap: {self.overlap.get()}%; "
                    f"frequency scale: "
                    f"{'logarithmic' if self.log_frequency.get() else 'linear'}",
                    f"Maximum frequency: {self.max_freq.get():.3f} Hz; "
                    f"peak prominence: {self.prominence.get():.1f} dB; "
                    f"top peaks: {self.peak_count.get()}",
                    f"CWT omega: {self.cwt_omega.get():.1f}; "
                    f"voices per octave: {self.cwt_voices.get()}; "
                    f"minimum frequency: {self.cwt_min_freq.get():.3f} Hz",
                    f"Average region: {results['average_start']:.3f} s to "
                    f"{results['average_end']:.3f} s",
                    f"Cursor: {self.cursor.get()}",
                    "Rendered graphs and settings; not a desktop screenshot.",
                ),
            )
        except (OSError, tk.TclError) as error:
            messagebox.showerror(
                "Export failed",
                f"Could not complete the export in:\n{export_folder}\n"
                f"Partial files may remain there.\n\n{error}",
                parent=self.root,
            )
            return

        self.status.set(
            f"Exported results to {export_folder} "
            "(results.png contains rendered graphs and settings)"
        )

    def close(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.root.destroy()

    def nearest_stft_index(self, time_value):
        index = int(np.searchsorted(self.stft_times, time_value))
        if index <= 0:
            return 0
        if index >= len(self.stft_times):
            return len(self.stft_times) - 1
        if time_value - self.stft_times[index - 1] <= (
            self.stft_times[index] - time_value
        ):
            return index - 1
        return index

    def configure_average_region(
        self, stft_times, nperseg, hop_samples, duration
    ):
        self.stft_times = stft_times
        last_index = len(stft_times) - 1
        if last_index < 0:
            self.average_region = None
            return

        if last_index == 0:
            self.minimum_region_gap = 0
            self.region_indices = (0, 0)
            self.average_region = (0.0, float(duration))
            return

        self.minimum_region_gap = min(
            max(1, (nperseg + hop_samples - 1) // hop_samples),
            last_index,
        )

        if self.average_region is None:
            start_index, end_index = 0, last_index
        else:
            start_index = self.nearest_stft_index(self.average_region[0])
            end_index = self.nearest_stft_index(self.average_region[1])
            if start_index > end_index:
                start_index, end_index = end_index, start_index

        if end_index - start_index < self.minimum_region_gap:
            center = (start_index + end_index) / 2
            start_index = int(
                np.floor(center - self.minimum_region_gap / 2)
            )
            end_index = start_index + self.minimum_region_gap
            if start_index < 0:
                start_index = 0
                end_index = self.minimum_region_gap
            if end_index > last_index:
                end_index = last_index
                start_index = end_index - self.minimum_region_gap

        self.region_indices = (start_index, end_index)
        self.average_region = (
            float(stft_times[start_index]),
            float(stft_times[end_index]),
        )

    def move_region_boundary(self, boundary, time_value):
        if len(self.stft_times) < 2:
            return False

        start_index, end_index = self.region_indices
        last_index = len(self.stft_times) - 1
        gap = self.minimum_region_gap
        target_index = self.nearest_stft_index(time_value)

        if boundary == "left":
            start_index = target_index
            if end_index - start_index < gap:
                end_index = min(last_index, start_index + gap)
                if end_index - start_index < gap:
                    start_index = end_index - gap
        else:
            end_index = target_index
            if end_index - start_index < gap:
                start_index = max(0, end_index - gap)
                if end_index - start_index < gap:
                    end_index = start_index + gap

        return self.set_region_indices(start_index, end_index)

    def set_region_indices(self, start_index, end_index):
        new_indices = (start_index, end_index)
        if new_indices == self.region_indices:
            return False

        self.region_indices = new_indices
        self.average_region = (
            float(self.stft_times[start_index]),
            float(self.stft_times[end_index]),
        )
        for axis in self.region_lines:
            self.update_region_line_positions(axis)

        self.schedule_update()
        return True

    def update_region_line_positions(self, axis):
        if axis not in self.region_lines:
            return

        for line, time_value in zip(
            self.region_lines[axis], self.average_region
        ):
            line.set_xdata([time_value, time_value])

    def move_region_by(self, frame_offset):
        if self.translation_region_indices is None:
            return False

        start_index, end_index = self.translation_region_indices
        last_index = len(self.stft_times) - 1
        frame_offset = max(
            -start_index,
            min(frame_offset, last_index - end_index),
        )
        return self.set_region_indices(
            start_index + frame_offset,
            end_index + frame_offset,
        )

    def boundary_near_mouse(self, event):
        axis = event.inaxes
        if axis not in self.region_lines or event.x is None:
            return None

        y_min, y_max = axis.get_ylim()
        y_value = (
            np.sqrt(y_min * y_max)
            if axis.get_yscale() == "log"
            else (y_min + y_max) / 2
        )
        boundaries = self.region_lines[axis]
        distances = []
        for boundary, line in zip(("left", "right"), boundaries):
            x_value = line.get_xdata()[0]
            x_pixel = axis.transData.transform((x_value, y_value))[0]
            distances.append((abs(event.x - x_pixel), boundary))

        distance, boundary = min(distances)
        return boundary if distance <= 8 else None

    def set_canvas_cursor(self, canvas, cursor):
        if self.canvas_cursors[canvas] != cursor:
            canvas.set_cursor(cursor)
            self.canvas_cursors[canvas] = cursor

    def on_mouse_press(self, event):
        if event.button not in (1, 3) or event.xdata is None:
            return

        boundary = self.boundary_near_mouse(event)
        if boundary is not None and len(self.stft_times) >= 2:
            self.dragging_boundary = boundary
            self.translating_region = event.button == 3
            if self.translating_region:
                self.translation_anchor_index = self.nearest_stft_index(
                    event.xdata
                )
                self.translation_region_indices = self.region_indices
            self.set_canvas_cursor(event.canvas, cursors.MOVE)

    def on_mouse_release(self, event):
        if self.dragging_boundary is None:
            return

        self.dragging_boundary = None
        self.translating_region = False
        self.translation_anchor_index = None
        self.translation_region_indices = None
        boundary = self.boundary_near_mouse(event)
        for canvas in (self.canvas, self.cwt_canvas):
            cursor = (
                cursors.MOVE
                if canvas is event.canvas and boundary is not None
                else cursors.SELECT_REGION
            )
            self.set_canvas_cursor(canvas, cursor)

    def on_figure_leave(self, event):
        if self.dragging_boundary is None:
            self.set_canvas_cursor(event.canvas, cursors.SELECT_REGION)

    def on_mouse_move(self, event):
        axis = event.inaxes
        if (
            axis not in self.crosshairs
            or event.xdata is None
            or event.ydata is None
        ):
            axis = None

        region_changed = False
        if (
            self.dragging_boundary is not None
            and event.inaxes in self.region_lines
            and event.xdata is not None
        ):
            if self.translating_region:
                target_index = self.nearest_stft_index(event.xdata)
                region_changed = self.move_region_by(
                    target_index - self.translation_anchor_index
                )
            else:
                region_changed = self.move_region_boundary(
                    self.dragging_boundary, event.xdata
                )

        boundary = (
            self.dragging_boundary
            if self.dragging_boundary is not None
            else self.boundary_near_mouse(event)
        )
        cursor = (
            cursors.MOVE
            if boundary is not None
            else cursors.SELECT_REGION
        )
        self.set_canvas_cursor(event.canvas, cursor)

        for current, (vertical, horizontal) in self.crosshairs.items():
            visible = current is axis
            vertical.set_visible(visible)
            horizontal.set_visible(visible)

            if visible:
                vertical.set_xdata([event.xdata, event.xdata])
                horizontal.set_ydata([event.ydata, event.ydata])

        if axis is not None:
            if axis is self.axes[0]:
                position = (
                    f"Spectrum: {event.xdata:.2f} Hz, "
                    f"{event.ydata:.2f} dB/Hz"
                )
            else:
                name = "CWT" if axis is self.cwt_axis else "Spectrogram"
                position = (
                    f"{name}: {event.xdata:.3f} s, "
                    f"{event.ydata:.2f} Hz"
                )
        else:
            position = "Hover over a graph for coordinates."

        if self.cursor.get() != position:
            self.cursor.set(position)

        previous_axis = self.active_axis
        self.active_axis = axis
        axes_to_redraw = {
            current
            for current in (previous_axis, axis)
            if current is not None
        }
        if region_changed:
            axes_to_redraw.update(self.region_lines)

        self.redraw_axes(axes_to_redraw)

    def redraw_axes(self, axes):
        for axis in axes:
            canvas = self.axis_canvases[axis]
            if not canvas.supports_blit:
                canvas.draw_idle()
                continue

            background = self.crosshair_backgrounds.get(axis)
            if background is None:
                canvas.draw_idle()
                continue

            canvas.restore_region(background)
            if axis in self.region_lines:
                for artist in self.region_lines[axis]:
                    axis.draw_artist(artist)
            if axis is self.active_axis:
                for artist in self.crosshairs[axis]:
                    axis.draw_artist(artist)
            canvas.blit(axis.bbox)

    def cache_crosshair_backgrounds(self, event):
        canvas = event.canvas
        if not canvas.supports_blit:
            return

        if (
            canvas.figure.get_layout_engine() is not None
            and any(axis in self.crosshairs for axis in canvas.figure.axes)
        ):
            canvas.figure.set_layout_engine(None)

        for axis in canvas.figure.axes:
            if axis in self.crosshairs:
                self.crosshair_backgrounds[axis] = (
                    canvas.copy_from_bbox(axis.bbox)
                )
                self.redraw_axes((axis,))

    def add_crosshair(self, axis):
        xmid = sum(axis.get_xlim()) / 2
        ymid = sum(axis.get_ylim()) / 2
        canvas = self.axis_canvases[axis]

        vertical = axis.axvline(
            xmid, color="magenta", linestyle="--",
            linewidth=0.8, visible=False, zorder=10,
            animated=canvas.supports_blit,
        )
        horizontal = axis.axhline(
            ymid, color="magenta", linestyle="--",
            linewidth=0.8, visible=False, zorder=10,
            animated=canvas.supports_blit,
        )
        self.crosshairs[axis] = (vertical, horizontal)

    def add_region_lines(self, axis):
        start_time, end_time = self.average_region
        canvas = self.axis_canvases[axis]
        lines = []
        for time_value in (start_time, end_time):
            lines.append(
                axis.axvline(
                    time_value,
                    color="white",
                    linestyle=":",
                    linewidth=1.5,
                    zorder=11,
                    animated=canvas.supports_blit,
                )
            )
        self.region_lines[axis] = tuple(lines)

    def update_graphs(self):
        self.pending = None

        if self.audio is None or len(self.audio) == 0:
            return

        max_freq = self.max_freq.get()
        min_freq = min(2.0, max_freq / 2)
        cwt_min = min(self.cwt_min_freq.get(), max_freq * 0.9)
        omega = self.cwt_omega.get()
        voices = max(1, self.cwt_voices.get())

        target_rate = min(self.rate, int(np.ceil(4 * max_freq)))

        if self.filtered_rate != target_rate:
            divisor = gcd(self.rate, target_rate)
            self.filtered = resample_poly(
                self.audio,
                target_rate // divisor,
                self.rate // divisor,
            )
            self.filtered_rate = target_rate
            self.cwt_cache = None

        audio = self.filtered
        rate = self.filtered_rate
        duration = len(audio) / rate

        nperseg = min(
            len(audio),
            max(8, round(self.window_ms.get() * rate / 1000)),
        )

        spectrogram_overlap = round(
            nperseg * self.overlap.get() / 100
        )
        spectrogram_overlap = min(spectrogram_overlap, nperseg - 1)

        sf, st, sp = spectrogram(
            audio, fs=rate, window="hann",
            nperseg=nperseg,
            noverlap=spectrogram_overlap,
            detrend="constant",
            scaling="density",
            mode="psd",
        )

        hop_samples = nperseg - spectrogram_overlap
        self.configure_average_region(st, nperseg, hop_samples, duration)
        start_time, end_time = self.average_region
        start_sample = round(start_time * rate)
        end_sample = round(end_time * rate)
        averaging_audio = audio[start_sample:end_sample]

        welch_overlap = nperseg // 2
        freq, power = welch(
            averaging_audio,
            fs=rate,
            window="hann",
            nperseg=nperseg,
            noverlap=welch_overlap,
            detrend="constant",
        )

        mask = (freq >= min_freq) & (freq <= max_freq)
        f = freq[mask]
        levels = power_db(power[mask])

        peaks, properties = find_peaks(
            levels, prominence=self.prominence.get()
        )
        all_peak_order = np.argsort(properties["prominences"])[::-1]
        peak_order = all_peak_order[:self.peak_count.get()]
        top_peaks = peaks[peak_order]
        all_peaks = peaks[all_peak_order]
        all_peak_prominences = properties["prominences"][all_peak_order]

        # Logarithmic frequency sampling for the CWT.
        count = max(
            2,
            int(np.ceil(np.log2(max_freq / cwt_min) * voices)) + 1,
        )
        cwt_freq = np.geomspace(cwt_min, max_freq, count)

        cache_key = (rate, cwt_min, max_freq, omega, voices)

        if self.cwt_cache is None or self.cwt_cache[0] != cache_key:
            self.status.set("Calculating Morlet CWT...")
            self.root.update_idletasks()

            cwt_time, cwt_power = morlet_cwt(
                audio, rate, cwt_freq, omega
            )
            self.cwt_cache = (cache_key, cwt_time, cwt_power)
        else:
            _, cwt_time, cwt_power = self.cwt_cache

        cwt_average_psd = average_cwt_psd(
            cwt_time,
            cwt_freq,
            cwt_power,
            rate,
            start_time,
            end_time,
            omega,
        )
        cwt_average_db = power_db(cwt_average_psd)

        ax, sx = self.axes
        cx = self.cwt_axis

        scale = "log" if self.log_frequency.get() else "linear"
        lower = min_freq if scale == "log" else 0
        spectrogram_plot_key = (
            rate,
            nperseg,
            spectrogram_overlap,
            min_freq,
            max_freq,
            scale,
            duration,
        )
        cwt_plot_key = (cache_key, lower, duration, scale)
        rebuild_spectrogram = (
            self.spectrogram_plot_key != spectrogram_plot_key
        )
        rebuild_cwt = self.cwt_plot_key != cwt_plot_key
        rebuilt_axes = {ax}
        if rebuild_spectrogram:
            rebuilt_axes.add(sx)
        if rebuild_cwt:
            rebuilt_axes.add(cx)

        self.crosshairs = {
            axis: artists
            for axis, artists in self.crosshairs.items()
            if axis not in rebuilt_axes
        }
        self.region_lines = {
            axis: artists
            for axis, artists in self.region_lines.items()
            if axis not in rebuilt_axes
        }
        self.crosshair_backgrounds = {
            axis: background
            for axis, background in self.crosshair_backgrounds.items()
            if axis not in rebuilt_axes
        }
        for axis in rebuilt_axes:
            axis.clear()

        ax.set_xscale(scale)

        # Average spectrum.
        ax.plot(f, levels, label="Welch PSD")
        ax.plot(
            cwt_freq,
            cwt_average_db,
            label="CWT average",
            linestyle="--",
        )

        for index, peak in enumerate(top_peaks):
            color = colormaps["turbo"](
                index / max(len(top_peaks) - 1, 1)
            )
            ax.scatter(
                f[peak], levels[peak],
                s=24, color=color, zorder=3,
                label=f"{f[peak]:.1f} Hz, {levels[peak]:.1f} dB",
            )

        ax.set(
            title="Average spectrum",
            xlabel="Frequency (Hz)",
            ylabel="PSD (dB/Hz)",
            xlim=(lower, max_freq),
        )
        ax.grid(alpha=0.3)

        ax.legend(fontsize=8, loc="upper right")

        if rebuild_spectrogram:
            sx.set_yscale(scale)

            smask = (sf >= min_freq) & (sf <= max_freq)
            if np.any(smask):
                sx.pcolormesh(
                    st, sf[smask], power_db(sp[smask]),
                    shading="nearest",
                )

            sx.set(
                title="Spectrogram",
                xlabel=f"Time (s; {self.overlap.get()}% overlap)",
                ylabel="Frequency (Hz)",
                xlim=(0, duration),
                ylim=(lower, max_freq),
            )
            self.add_crosshair(sx)
            self.add_region_lines(sx)
            self.spectrogram_plot_key = spectrogram_plot_key
        else:
            self.update_region_line_positions(sx)

        if rebuild_cwt:
            cx.set_yscale(scale)
            cx.pcolormesh(
                cwt_time,
                cwt_freq,
                power_db(cwt_power),
                shading="nearest",
            )
            cx.set(
                title="Morlet CWT",
                xlabel="Time (s)",
                ylabel="Frequency (Hz)",
                xlim=(0, duration),
                ylim=(lower, max_freq),
            )
            self.add_crosshair(cx)
            self.add_region_lines(cx)
            self.cwt_plot_key = cwt_plot_key
        else:
            self.update_region_line_positions(cx)

        self.add_crosshair(ax)

        self.status.set(
            f"Original: {self.rate} Hz | "
            f"Analysis: {rate} Hz | "
            f"Window: {nperseg / rate * 1000:.0f} ms | "
            f"Average: {start_time:.3f}-{end_time:.3f} s | "
            f"FFT bin spacing: {rate / nperseg:.3f} Hz | "
            f"CWT frequencies: {len(cwt_freq)} | "
            f"CWT omega: {omega:.1f}"
        )

        self.current_results = {
            "analysis_rate": rate,
            "analysis_audio": audio,
            "duration": duration,
            "nperseg": nperseg,
            "spectrogram_overlap": spectrogram_overlap,
            "hop_samples": hop_samples,
            "welch_overlap": welch_overlap,
            "min_freq": min_freq,
            "max_freq": max_freq,
            "cwt_min": cwt_min,
            "omega": omega,
            "voices": voices,
            "average_start": start_time,
            "average_end": end_time,
            "stft_frequency": sf,
            "stft_time": st,
            "stft_power": sp,
            "welch_frequency": freq,
            "welch_power": power,
            "cwt_frequency": cwt_freq,
            "cwt_time": cwt_time,
            "cwt_power": cwt_power,
            "cwt_average_psd": cwt_average_psd,
            "peak_frequency": f[all_peaks],
            "peak_level_db": levels[all_peaks],
            "peak_prominence_db": all_peak_prominences,
            "peak_selected": np.arange(len(all_peaks)) < len(top_peaks),
        }

        self.canvas.draw_idle()
        if rebuild_spectrogram:
            self.spectrogram_canvas.draw_idle()
        else:
            self.redraw_axes((sx,))
        if rebuild_cwt:
            self.cwt_canvas.draw_idle()
        else:
            self.redraw_axes((cx,))


if __name__ == "__main__":
    root = tk.Tk()
    app = Analyzer(root)
    root.mainloop()