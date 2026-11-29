# Low-Frequency Spectrum Analyzer

The Low-Frequency Spectrum Analyzer analyzes WAV recordings to reveal persistent tones and changes in frequency over time. It combines Welch PSD, STFT, and Morlet CWT analysis in an interactive desktop application.

![Application screenshot](screenshot.png)

## Setup

- Requires Python 3.13.
- Run `./setup.sh` from the project directory to create the virtual environment and install dependencies.
- Run `./run.sh` to launch the analyzer.

## Using the GUI

Open a WAV file to start the analysis. The status line shows the source and analysis rates, window length, averaging interval, FFT bin spacing, and CWT settings. Hover over a graph to view its coordinates.

### Graphs

- **Average spectrum:** Welch PSD and CWT average over the selected time interval, with detected peaks.
- **Spectrogram:** STFT power over time and frequency.
- **Morlet CWT:** Wavelet power over time and frequency.

### Controls

- **Max frequency (Hz):** Sets the upper frequency shown, up to the recording's Nyquist frequency.
- **Window (ms):** Sets the analysis-window length in 250 ms increments, up to half the recording duration. Longer windows improve frequency detail but reduce time detail.
- **Overlap (%):** Sets how much successive STFT windows overlap (0–75%).
- **Prominence (dB)** and **Top peaks:** Set the minimum peak prominence and the number of peaks displayed.
- **Log:** Switches the frequency axes between linear and logarithmic scales.
- **Wavelet width (omega):** Adjusts the CWT time/frequency trade-off.
- **Voices per octave:** Sets CWT frequency spacing.
- **Minimum frequency (Hz):** Sets the lower frequency limit for the CWT.

### Averaging boundaries

The white dotted lines in the Spectrogram and Morlet CWT mark the interval used to calculate the two curves in the Average spectrum. Left-drag a line to move that boundary; right-drag either line to move the whole interval while preserving its width. The lines stay linked, snap to STFT window positions, remain inside the recording, and cannot be closer than one analysis window.

### Export

**Export results** creates a timestamped folder beside the WAV file with a graph-and-settings image, separate CSV files for each dataset, and `parameters.csv`.
