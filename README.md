# Low-Frequency Spectrum Analyzer

The Low-Frequency Spectrum Analyzer analyzes WAV recordings to reveal persistent tones and changes in frequency over time. It combines Welch PSD, STFT, and Morlet CWT analysis in an interactive desktop application.

![Application screenshot](screenshot.png)

## Setup

- Requires Python 3.13.
- Run `./setup.sh` from the project directory to create the virtual environment and install dependencies.
- Run `./run.sh` to launch the analyzer.
- Run `python analyze.py` or `python -m sound_analysis` as alternate launch paths.
- Run the unit tests with `python -m unittest discover -s tests -v`.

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

## Math behind the analyzer

This section follows the analysis from input samples to the plotted curves. Values shown are estimates from finite, windowed data. The analyzer uses SciPy's signal-processing routines with the settings described below.

### 1. Samples and frequency limits

| symbol | unit | short explanation |
|---|---|---|
| $x[n]$ | full-scale amplitude | The mono audio sample at index $n$. |
| $n$ | samples | Integer sample index, starting at zero. |
| $u[n]$ | integer counts | Unsigned 8-bit source sample before conversion. |
| $s[n]$ | integer counts | Signed integer PCM sample before conversion. |
| $s_{\min},s_{\max}$ | integer counts | Lowest and highest representable signed values. |
| $f_s$ | Hz | Sample rate of the source recording. |
| $t$ | seconds | Time corresponding to a sample. |
| $f_N$ | Hz | Nyquist frequency, the highest frequency represented by the sampling rate. |

WAV files store a sequence of samples. Their sample times are

$$
t_n = \frac{n}{f_s}.
$$

For integer PCM, the analyzer scales signed samples by the largest absolute integer value. Unsigned 8-bit samples use a midpoint of 128:

$$
x[n] = \frac{u[n]-128}{128}.
$$

Here $u[n]$ is an unsigned 8-bit sample. Multichannel audio is converted to mono by averaging the channels at each sample time. Floating-point samples are cast to 64-bit floats without additional scaling.

For signed integer PCM, the conversion is

$$
x[n] = \frac{s[n]}{\max(|s_{\min}|,s_{\max})}.
$$

The Nyquist frequency is

$$
f_N = \frac{f_s}{2}.
$$

The displayed maximum frequency cannot exceed this limit.

### 2. Analysis rate and window length

| symbol | unit | short explanation |
|---|---|---|
| $f_a$ | Hz | Sample rate used for analysis after optional resampling. |
| $f_{\max}$ | Hz | Selected maximum display frequency. |
| $N$ | samples | Number of samples in the analysis audio. |
| $T_w$ | milliseconds | Window control value. |
| $L$ | samples | Number of samples in one analysis window. |
| $p$ | percent | Selected STFT overlap percentage. |
| $O$ | samples | Number of overlapping samples. |
| $H$ | samples | Step between adjacent STFT windows. |

The analyzer limits the working rate to four times the selected maximum frequency, unless the source rate is already lower:

$$
f_a = \min\!\left(f_s,\left\lceil 4 f_{\max}\right\rceil\right).
$$

When needed, SciPy's polyphase resampler changes the rate. The up and down factors are reduced by their greatest common divisor.

The number of samples in a window is

$$
L = \min\!\left(N,\max\!\left(8,\operatorname{round}
        \left(\frac{T_w f_a}{1000}\right)\right)\right).
$$

For the STFT, overlap is rounded to a whole sample and capped so that each window advances:

$$
O = \min\!\left(\operatorname{round}\left(\frac{Lp}{100}\right),L-1\right),
\qquad
H = L-O.
$$

The nominal spacing between adjacent Fourier bins is $f_a/L$. A longer window gives closer frequency bins, but produces fewer time positions.

### 3. STFT spectrogram

| symbol | unit | short explanation |
|---|---|---|
| $m$ | windows | Index of an STFT time window. |
| $r$ | samples | Position within a window. |
| $w[r]$ | unitless | Hann window coefficient. |
| $\bar{x}_m$ | amplitude | Mean sample value in frame $m$. |
| $X[m,k]$ | amplitude | Complex STFT value at window $m$ and frequency bin $k$. |
| $k$ | bins | Integer frequency-bin index. |
| $S[m,k]$ | amplitude squared per Hz | STFT power spectral density. |
| $t_m$ | seconds | Time assigned to window $m$. |
| $i$ | unitless | Imaginary unit, with $i^2=-1$. |
| $\pi$ | unitless | The circle constant, approximately 3.14159. |
| $\mathrm e$ | unitless | Euler's number, the base of the natural exponential. |

Each frame is detrended by removing its mean, multiplied by a Hann window, then transformed:

$$
X[m,k] =
\sum_{r=0}^{L-1}
\bigl(x[mH+r]-\bar{x}_m\bigr)w[r]\,
e^{-i2\pi kr/L}.
$$

Here $\bar{x}_m$ is the mean of the samples in that frame. The spectrogram displays a density-scaled power estimate based on $\lvert X[m,k]\rvert^2$. The Hann window reduces leakage from a tone that falls between Fourier bins. Density scaling accounts for the window energy and expresses power per hertz.

The result is a time-frequency map: horizontal position is time, vertical position is frequency, and color represents power. The display is converted to decibels using the same conversion as the average spectrum.

### 4. Welch average spectrum and peak selection

| symbol | unit | short explanation |
|---|---|---|
| $x_I[n]$ | full-scale amplitude | Samples inside the selected averaging interval. |
| $j$ | segments | Index of a Welch segment. |
| $P_j(f)$ | amplitude squared per Hz | Windowed periodogram for Welch segment $j$. |
| $K$ | segments | Number of Welch segments contributing to the estimate. |
| $P_W(f)$ | amplitude squared per Hz | Welch PSD estimate. |
| $P_{\mathrm{dB}}(f)$ | dB/Hz | PSD expressed on a logarithmic scale. |
| $f$ | Hz | Frequency at a PSD bin. |

The selected audio interval is divided into Hann-windowed segments. Adjacent Welch segments overlap by half a segment. Their periodograms are averaged:

$$
P_W(f) = \frac{1}{K}\sum_{j=0}^{K-1} P_j(f).
$$

This averaging reduces random variation in the spectrum. The analyzer converts each PSD value to decibels as

$$
P_{\mathrm{dB}}(f)
= 10\log_{10}\!\left(\max(P_W(f),10^{-30})\right).
$$

For example, a linear PSD value of $0.01$ becomes $10\log_{10}(0.01)=-20$ dB/Hz. Values below $10^{-30}$, including zero, use the floor and do not produce negative infinity.

Only frequencies between the selected lower and upper limits are shown. A peak is a local maximum whose prominence meets the selected threshold. Prominence measures how far the peak rises above its surrounding baseline. The analyzer ranks peaks by prominence and marks up to the requested number.

### 5. Morlet continuous wavelet transform

| symbol | unit | short explanation |
|---|---|---|
| $f_{\min}$ | Hz | CWT lower frequency after limiting it to $0.9f_{\max}$. |
| $V$ | voices per octave | Number of frequency steps per octave. |
| $M$ | frequency bins | Number of logarithmically spaced CWT frequencies. |
| $f_j$ | Hz | CWT frequency at index $j$. |
| $j$ | frequencies | Index of a CWT frequency. |
| $\omega_0$ | unitless | Morlet wavelet width control. |
| $\sigma_j$ | samples | Gaussian standard deviation at frequency $f_j$. |
| $\psi_j[r]$ | unitless | Discrete Morlet wavelet at frequency $f_j$. |
| $W_j[n]$ | amplitude | CWT coefficient at time sample $n$ and frequency $f_j$. |
| $Q_j[n]$ | amplitude squared | Squared magnitude of the CWT coefficient. |
| $I_j$ | samples | CWT time samples kept for averaging at frequency $f_j$. |
| $P_C(f_j)$ | amplitude squared per Hz | Averaged CWT PSD at frequency $f_j$. |
| $P_{C,\mathrm{dB}}(f_j)$ | dB/Hz | Averaged CWT PSD in decibels. |
| $i$ | unitless | Imaginary unit, with $i^2=-1$. |
| $\mathrm e$ | unitless | Euler's number, the base of the natural exponential. |

The CWT evaluates logarithmically spaced frequencies. Their count and values are

$$
M = \max\!\left(2,\left\lceil
V\log_2\!\left(\frac{f_{\max}}{f_{\min}}\right)
\right\rceil+1\right),
\qquad
f_j \in \operatorname{geomspace}(f_{\min},f_{\max},M).
$$

At each frequency, the wavelet's width in samples is

$$
\sigma_j = \frac{\omega_0 f_a}{2\pi f_j}.
$$

The analyzer uses a complex sinusoid inside a Gaussian envelope. A correction term makes the wavelet approximately zero-mean:

$$
\psi_j[r] =
\left(
e^{i2\pi f_j r/f_a} - e^{-\omega_0^2/2}
\right)
e^{-\frac{1}{2}(r/\sigma_j)^2}.
$$

The wavelet is truncated at four standard deviations and normalized to unit discrete energy. It is convolved with the signal using the conjugated, reversed wavelet. The CWT power is

$$
Q_j[n] = \lvert W_j[n]\rvert^2.
$$

Large $\omega_0$ gives more cycles per wavelet and finer frequency detail, with less precise timing. Smaller values give more precise timing and broader frequency responses. The analyzer limits the number of displayed time columns to 1500; this reduces display size, not the underlying frequency calculation.

To form the CWT average curve, the analyzer excludes times whose four-standard-deviation wavelet support would extend outside the selected interval. It averages the remaining power at each frequency and applies the current PSD scaling:

$$
P_C(f_j) = \frac{2}{f_a}\,
\operatorname{mean}_{n\in I_j}\!\left(Q_j[n]\right),
\qquad
P_{C,\mathrm{dB}}(f_j)=10\log_{10}\!\left(\max(P_C(f_j),10^{-30})\right).
$$

The exclusion prevents the interval's edges from contributing partial wavelets.

### 6. Averaging interval and sampling

| symbol | unit | short explanation |
|---|---|---|
| $t_{\mathrm{start}}$ | seconds | Left boundary of the averaging interval. |
| $t_{\mathrm{end}}$ | seconds | Right boundary of the averaging interval. |
| $n_{\mathrm{start}}$ | samples | Sample index at the left boundary. |
| $n_{\mathrm{end}}$ | samples | Sample index at the right boundary. |
| $i_{\mathrm{start}}$ | frames | STFT frame nearest to the left boundary. |
| $i_{\mathrm{end}}$ | frames | STFT frame nearest to the right boundary. |

The boundaries snap to STFT frame times. Their corresponding audio slice uses rounded sample indices:

$$
n_{\mathrm{start}} = \operatorname{round}(t_{\mathrm{start}}f_a),
\qquad
n_{\mathrm{end}} = \operatorname{round}(t_{\mathrm{end}}f_a).
$$

The Welch calculation uses samples from $n_{\mathrm{start}}$ up to, but not including, $n_{\mathrm{end}}$. The CWT average uses the same time interval, with the additional wavelet-edge exclusion described above. The interval stays within the recording and maintains at least one STFT window of separation where possible.
