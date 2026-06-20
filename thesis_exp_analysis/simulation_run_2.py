"""
Simulation: Impact of CSI sampling irregularity on breathing-rate estimation.

Models the openwifi sampling pipeline:
  - Tx inter-packet intervals: mean 20.33 ms, std 0.33 ms (kernel scheduling)
  - Rx inter-packet intervals: mean 20.33 ms, std 0.65 ms (Tx + CSMA/CA backoff)
  - CSI logging drops at configurable rate

A ground-truth breathing waveform is generated at 1 kHz, sampled at the
jittered Rx times, drops applied, then fed to the user's pre-processing
pipeline AS IF samples were uniform at the measured mean rate (49.2 Hz),
which is what the real pipeline does.

The metric of interest is the error in the breathing-rate estimate
(in bpm) recovered from the PSD peak, evaluated by Monte Carlo across
breathing rates and drop rates.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import welch
from scipy.signal import periodogram
from scipy.signal.windows import kaiser  # Updated import path

from signal_processing_fun import perform_pre_processing

# ---------------------------------------------------------------------------
# Publication-quality matplotlib config
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

# Colour palette (colour-blind friendly)
COLORS = {
    "truth": "#222222",
    "ideal": "#1f77b4",
    "jittered": "#d62728",
    0.000: "#1f77b4",
    0.005: "#2ca02c",
    0.010: "#ff7f0e",
    0.020: "#d62728",
    0.050: "#9467bd",
}

# ---------------------------------------------------------------------------
# Sampling parameters (from pcap analysis)
# ---------------------------------------------------------------------------
NOMINAL_INTERVAL_MS = 20.0        # configured Tx interval (50 Hz)
TX_MEAN_MS = 20.33
TX_STD_MS = 0.33
RX_MEAN_MS = 20.33
RX_STD_MS = 0.65
DURATION_S = 60.0
EFFECTIVE_FS = 1000.0 / TX_MEAN_MS   # 49.2 Hz - what the pipeline assumes
HIRES_FS = 1000.0                    # ground-truth resolution

# Cardiac & noise parameters for realistic CIR peak variation
HEART_RATE_BPM_DEFAULT = 72.0
HEART_AMPLITUDE = 0.15      # relative to breathing fundamental
DRIFT_AMPLITUDE = 0.25      # slow baseline drift
NOISE_STD = 0.04            # broadband measurement noise


# ---------------------------------------------------------------------------
# Ground-truth CIR peak variation
# ---------------------------------------------------------------------------
def ground_truth_breathing(fs, duration, breathing_bpm,
                           heart_rate_bpm=HEART_RATE_BPM_DEFAULT,
                           heart_amp=HEART_AMPLITUDE,
                           drift_amp=DRIFT_AMPLITUDE,
                           noise_std=NOISE_STD,
                           asymmetry=0.15, seed=0):
    """
    Realistic CIR-peak variation:
      - Breathing fundamental + small 2nd harmonic (inhale/exhale asymmetry)
      - Cardiac component above the breathing band
      - Slow baseline drift below the breathing band
      - Broadband measurement noise

    All non-breathing components should be rejected (or strongly attenuated)
    by the (5/60, 37/60) Hz bandpass filter in the pipeline.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1.0 / fs)
    f_br = breathing_bpm / 60.0
    f_hr = heart_rate_bpm / 60.0

    # Breathing fundamental + asymmetry harmonic
    sig = (np.sin(2 * np.pi * f_br * t)
           + asymmetry * np.sin(4 * np.pi * f_br * t + 0.3))

    # Cardiac component (above breathing band, in filter transition region)
    sig += heart_amp * np.sin(2 * np.pi * f_hr * t + rng.uniform(0, 2 * np.pi))

    # Slow drift (mixture of very-low-frequency sinusoids)
    drift = (np.sin(2 * np.pi * 0.012 * t + rng.uniform(0, 2 * np.pi))
             + 0.5 * np.sin(2 * np.pi * 0.005 * t + rng.uniform(0, 2 * np.pi)))
    sig += drift_amp * drift

    # Broadband measurement noise
    sig += noise_std * rng.standard_normal(len(t))

    return t, sig


# ---------------------------------------------------------------------------
# Rx-only jitter model (no Tx/backoff decomposition needed for the pipeline study)
# ---------------------------------------------------------------------------
def generate_rx_times(duration, seed=0):
    """
    Rx packet times: inter-packet interval ~ shifted exponential
        interval = (mean - std) ms + Exp(scale = std ms)
    → mean = 20.33 ms, std = 0.65 ms, positive skew.

    Only the Rx-side statistics matter for the downstream pipeline; the
    Tx + backoff decomposition is the physical explanation of where σ_Rx
    comes from and is not needed here.
    """
    rng = np.random.default_rng(seed)
    shift_ms = RX_MEAN_MS - RX_STD_MS
    n_est = int(duration * 1000 / RX_MEAN_MS * 1.2)
    intervals_ms = shift_ms + rng.exponential(scale=RX_STD_MS, size=n_est)
    t_rx_s = np.cumsum(intervals_ms) / 1000.0
    return t_rx_s[t_rx_s < duration]


def apply_drops(times, drop_rate, seed=0):
    """Bernoulli drop on each sample."""
    if drop_rate <= 0:
        return times.copy()
    rng = np.random.default_rng(seed)
    keep = rng.random(len(times)) > drop_rate
    return times[keep]


# ---------------------------------------------------------------------------
# User's pre-processing pipeline (unchanged from your code)
# ---------------------------------------------------------------------------
def get_bpm( input_Est, fs_Est):

    # --- Estimated Signal Processing ---
    w = kaiser(len(input_Est), 20)
    fre_axis, Sxx = periodogram(input_Est, fs=fs_Est, window=w, scaling='spectrum')

        # # 3. Plot it
    # plt.semilogy(fre_axis, Sxx)
    # plt.xlabel('Frequency [Hz]')
    # plt.ylabel('PSD [V**2/Hz]')
    # plt.show()

    freq_res = fs_Est/len(input_Est)

    low_breathing_rate_hz = 5/60
    high_breathing_rate_hz = 35/60
    index_low_bpm = int(low_breathing_rate_hz/freq_res)
    index_high_bpm = int(high_breathing_rate_hz/freq_res)

    fre_axis = fre_axis * 60  # Convert Hz to BPM
    spectrumPeak = Sxx / np.max(Sxx)

    Est_idx = np.argmax(spectrumPeak[index_low_bpm:index_high_bpm])
    
    Est_pks = spectrumPeak[index_low_bpm + Est_idx]
    
    Est_bpm = (index_low_bpm) + Est_idx

    freq_cal = (Est_bpm * freq_res) *60

    return Est_pks, freq_cal, fre_axis, spectrumPeak


def estimate_breathing_rate_bpm(samples, duration, sampling_frq):
    """
    PSD via Welch, peak in 5-37 bpm band → estimated rate in bpm.
    Welch with a single segment is equivalent to a windowed periodogram for
    short recordings; we use one segment so frequency resolution = fs/N.
    """
    filtered_cir = perform_pre_processing(samples, duration, sampling_frq)
    
    Est_pks, est_bpm, fre_axis, psd = get_bpm(filtered_cir, sampling_frq)
    return est_bpm, fre_axis, psd, filtered_cir





# ---------------------------------------------------------------------------
# One trial: end-to-end pipeline
# ---------------------------------------------------------------------------
def single_trial(breathing_bpm, drop_rate, seed):
    """Returns estimated bpm and (for plotting) intermediate signals."""
    # 1. Ground truth at 1 kHz
    t_hr, x_hr = ground_truth_breathing(HIRES_FS, DURATION_S,
                                        breathing_bpm, seed=seed)
    # 2. Jittered Rx sample times (direct model)
    t_rx = generate_rx_times(DURATION_S, seed=seed + 1)
    # 3. Drops
    t_kept = apply_drops(t_rx, drop_rate, seed=seed + 3)
    # 4. Sample the high-res signal at the irregular times
    samples = np.interp(t_kept, t_hr, x_hr)
    # 5. Run pipeline AS IF uniform at the effective rate
    bpm_est, f, psd, filt = estimate_breathing_rate_bpm(samples, DURATION_S, len(samples)/DURATION_S)
    return {
        "bpm_est": bpm_est,
        "bpm_true": breathing_bpm,
        "t_hr": t_hr, "x_hr": x_hr,
        "t_kept": t_kept, "samples": samples,
        "filt": filt, "f_psd": f, "psd": psd,
    }


# ---------------------------------------------------------------------------
# Figure 1: time-domain illustration of sampling
# ---------------------------------------------------------------------------
def fig_time_domain(outdir):
    breathing_bpm = 12.0
    t_hr, x_hr = ground_truth_breathing(HIRES_FS, DURATION_S, breathing_bpm, seed=42)
    t_rx = generate_rx_times(DURATION_S, seed=43)
    t_kept = apply_drops(t_rx, drop_rate=0.02, seed=45)

    t_ideal = np.arange(0, DURATION_S, 1.0 / EFFECTIVE_FS)
    x_ideal = np.interp(t_ideal, t_hr, x_hr)
    x_jit = np.interp(t_kept, t_hr, x_hr)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.8))

    # Top: full 60s ground truth
    axes[0].plot(t_hr, x_hr, color=COLORS["truth"], lw=0.8,
                 label="Ground-truth CIR variation (1 kHz)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude (a.u.)")
    axes[0].set_title(f"(a) Ground-truth breathing waveform "
                      f"({breathing_bpm:.0f} bpm)")
    axes[0].set_xlim(0, DURATION_S)
    axes[0].legend(loc="upper right")

    # Bottom: 2-second zoom — samples visible AND breathing curvature visible
    t0, t1 = 22.0, 24.0
    mask_hr = (t_hr >= t0) & (t_hr <= t1)
    mask_ideal = (t_ideal >= t0) & (t_ideal <= t1)
    mask_jit = (t_kept >= t0) & (t_kept <= t1)

    axes[1].plot(t_hr[mask_hr], x_hr[mask_hr],
                 "-", color=COLORS["truth"], lw=0.8, alpha=0.4,
                 label="Ground truth (1 kHz)")
    axes[1].plot(t_ideal[mask_ideal], x_ideal[mask_ideal],
                 "o", color=COLORS["ideal"], ms=5, mfc="none", mew=1.2,
                 label=f"Ideal uniform ({EFFECTIVE_FS:.2f} Hz)")
    axes[1].plot(t_kept[mask_jit], x_jit[mask_jit],
                 "x", color=COLORS["jittered"], ms=6, mew=1.4,
                 label="Jittered + 2% drops")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude (a.u.)")
    axes[1].set_title("(b) Ideal vs. jittered sampling (2 s zoom)")
    axes[1].set_xlim(t0, t1)
    axes[1].legend(loc="lower left", ncol=3, fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig_sim_time_domain.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2: PSD comparison
# ---------------------------------------------------------------------------
def fig_psd_comparison(outdir):
    breathing_bpm = 15.0
    drop_rates = [0.0, 0.005, 0.01, 0.02, 0.05]
    seed = 100
    heart_rate_bpm = HEART_RATE_BPM_DEFAULT

    # Build the ideal-uniform reference and one trial per drop rate
    t_hr, x_hr = ground_truth_breathing(HIRES_FS, DURATION_S,
                                        breathing_bpm, seed=seed)
    t_uniform = np.arange(0, DURATION_S, 1.0 / HIRES_FS)
    x_uniform = np.interp(t_uniform, t_hr, x_hr)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # ---- Panel (a): raw PSD (before pipeline filter) — shows components ----
    f_raw, psd_raw = welch(x_uniform, fs=HIRES_FS,
                           nperseg=len(x_uniform), window="hann",
                           scaling="density")
    axes[0].semilogy(f_raw * 60, psd_raw, color=COLORS["truth"], lw=1.2,
                     label="Raw (unfiltered) PSD")

    # Shade the breathing passband
    axes[0].axvspan(5, 37, color="green", alpha=0.08, label="Filter passband (5–37 bpm)")
    axes[0].axvline(breathing_bpm, color="grey", ls=":", lw=1.0)
    axes[0].annotate(f"Breathing\n{breathing_bpm:.0f} bpm",
                     xy=(breathing_bpm, 1e2), xytext=(breathing_bpm - 8, 5e2),
                     fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[0].axvline(heart_rate_bpm, color="grey", ls=":", lw=1.0)
    axes[0].annotate(f"Cardiac\n{heart_rate_bpm:.0f} bpm",
                     xy=(heart_rate_bpm, 1e0), xytext=(heart_rate_bpm + 5, 1e1),
                     fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[0].set_xlim(0, 150)
    axes[0].set_ylim(1e-6, 1e4)
    axes[0].set_xlabel("Frequency (bpm)")
    axes[0].set_ylabel("PSD (a.u.²/Hz)")
    axes[0].set_title("(a) Raw signal spectrum — components visible")
    axes[0].legend(loc="lower left", fontsize=8)

    # ---- Panel (b): post-filter PSD — what the pipeline sees ----
    bpm_uni, f_uni, psd_uni, _ = estimate_breathing_rate_bpm(x_uniform, DURATION_S, HIRES_FS)
    axes[1].semilogy(f_uni, psd_uni, color=COLORS["truth"], lw=1.5,
                     label=f"Ideal uniform (est. {bpm_uni:.2f} bpm)")

    for dr in drop_rates:
        res = single_trial(breathing_bpm, dr, seed=seed)
        axes[1].semilogy(res["f_psd"], res["psd"],
                         color=COLORS[dr], lw=1.0, alpha=0.85,
                         label=f"Jittered, {dr*100:.1f}% drops "
                               f"(est. {res['bpm_est']:.2f} bpm)")

    axes[1].axvline(breathing_bpm, color="grey", ls=":", lw=1.0,
                    label=f"True rate ({breathing_bpm:.0f} bpm)")
    axes[1].set_xlim(0, 40)
    axes[1].set_ylim(1e-7, 1e2)
    axes[1].set_xlabel("Frequency (bpm)")
    axes[1].set_ylabel("PSD (a.u.²/Hz)")
    axes[1].set_title("(b) Post-filter PSD — pipeline output")
    axes[1].legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig_sim_psd_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path

# ---------------------------------------------------------------------------
# SNR utilities
# ---------------------------------------------------------------------------
# Signal RMS reference: the breathing fundamental has unit amplitude, so
#   signal_power ≈ 0.5  →  SNR_dB = 10·log10(0.5 / noise_std²)
# We deliberately exclude the harmonic, cardiac, and drift components from
# the "signal" power because they lie outside (or are filtered from) the
# band of interest.

SIGNAL_POWER_REF = 0.5   # unit-amplitude sine → power = 0.5


def snr_db_to_noise_std(snr_db):
    """Convert desired SNR (dB) to the noise_std argument."""
    return np.sqrt(SIGNAL_POWER_REF / 10.0 ** (snr_db / 10.0))


def noise_std_to_snr_db(noise_std):
    """Convert a noise_std back to SNR in dB."""
    return 10.0 * np.log10(SIGNAL_POWER_REF / noise_std ** 2)


# SNR sweep definition
SNR_DB_LEVELS = [-5, 0, 5, 10, 15, 20, 30]   # dB

SNR_COLORS = {
    -5:  "#d62728",
    0:   "#ff7f0e",
    5:   "#bcbd22",
    10:  "#2ca02c",
    15:  "#17becf",
    20:  "#1f77b4",
    30:  "#9467bd",
}


# ---------------------------------------------------------------------------
# Figure 3: PSD comparison across SNR levels
# ---------------------------------------------------------------------------
def fig_snr_psd_comparison(outdir, breathing_bpm=15.0, drop_rate=0.02, seed=200):
    """
    Two-panel figure mirroring Figure 2 but sweeping SNR instead of drop rate.

    Panel (a) — raw (unfiltered) PSD for the default noise level, annotated
                with breathing and cardiac components.
    Panel (b) — post-filter PSD for each SNR level (jittered sampling with
                a fixed 2 % drop rate to stay realistic).
    """
    t_hr_ref, x_hr_ref = ground_truth_breathing(
        HIRES_FS, DURATION_S, breathing_bpm,
        noise_std=snr_db_to_noise_std(20),   # clean reference for panel (a)
        seed=seed,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # ---- Panel (a): raw PSD (clean reference signal) --------------------
    f_raw, psd_raw = welch(x_hr_ref, fs=HIRES_FS,
                           nperseg=len(x_hr_ref), window="hann",
                           scaling="density")
    axes[0].semilogy(f_raw * 60, psd_raw, color=COLORS["truth"], lw=1.2,
                     label="Raw PSD (SNR = 20 dB reference)")
    axes[0].axvspan(5, 37, color="green", alpha=0.08,
                    label="Filter passband (5–37 bpm)")
    axes[0].axvline(breathing_bpm, color="grey", ls=":", lw=1.0)
    axes[0].annotate(f"Breathing\n{breathing_bpm:.0f} bpm",
                     xy=(breathing_bpm, 1e2), xytext=(breathing_bpm - 8, 5e2),
                     fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[0].axvline(HEART_RATE_BPM_DEFAULT, color="grey", ls=":", lw=1.0)
    axes[0].annotate(f"Cardiac\n{HEART_RATE_BPM_DEFAULT:.0f} bpm",
                     xy=(HEART_RATE_BPM_DEFAULT, 1e0),
                     xytext=(HEART_RATE_BPM_DEFAULT + 5, 1e1),
                     fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[0].set_xlim(0, 150)
    axes[0].set_ylim(1e-6, 1e4)
    axes[0].set_xlabel("Frequency (bpm)")
    axes[0].set_ylabel("PSD (a.u.²/Hz)")
    axes[0].set_title("(a) Raw signal spectrum — components visible")
    axes[0].legend(loc="lower left", fontsize=8)

    # ---- Panel (b): post-filter PSD per SNR level ----------------------
    for snr_db in SNR_DB_LEVELS:
        noise_std = snr_db_to_noise_std(snr_db)
        t_hr, x_hr = ground_truth_breathing(
            HIRES_FS, DURATION_S, breathing_bpm,
            noise_std=noise_std, seed=seed,
        )
        t_rx = generate_rx_times(DURATION_S, seed=seed + 1)
        t_kept = apply_drops(t_rx, drop_rate=drop_rate, seed=seed + 3)
        samples = np.interp(t_kept, t_hr, x_hr)
        bpm_est, f, psd, _ = estimate_breathing_rate_bpm(
            samples, DURATION_S, len(samples) / DURATION_S
        )
        axes[1].semilogy(
            f, psd,
            color=SNR_COLORS[snr_db], lw=1.0, alpha=0.85,
            label=f"SNR = {snr_db:+d} dB  (est. {bpm_est:.1f} bpm)",
        )

    axes[1].axvline(breathing_bpm, color="grey", ls=":", lw=1.0,
                    label=f"True rate ({breathing_bpm:.0f} bpm)")
    axes[1].set_xlim(0, 40)
    axes[1].set_ylim(1e-7, 1e2)
    axes[1].set_xlabel("Frequency (bpm)")
    axes[1].set_ylabel("PSD (a.u.²/Hz)")
    axes[1].set_title(
        f"(b) Post-filter PSD — varying SNR  ({drop_rate*100:.0f}% drops)")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig_sim_snr_psd_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 4: BPM estimation error vs SNR  (Monte Carlo)
# ---------------------------------------------------------------------------
def fig_snr_bpm_error(outdir,
                      breathing_rates_bpm=(8, 12, 15, 18, 22),
                      drop_rates=(0.0, 0.02, 0.05),
                      n_trials=20,
                      seed_base=300):
    """
    For each (SNR, breathing_rate, drop_rate) combination, run n_trials
    Monte Carlo trials and record the BPM estimation error.

    Layout:
      One row of subplots — one per drop rate.
      Each subplot: mean ± std BPM error vs SNR, one line per breathing rate.
    """
    n_snr = len(SNR_DB_LEVELS)
    n_bpm = len(breathing_rates_bpm)
    n_dr  = len(drop_rates)

    # errors[dr_idx, bpm_idx, snr_idx, trial] = bpm_est − bpm_true
    errors = np.full((n_dr, n_bpm, n_snr, n_trials), np.nan)

    total = n_dr * n_bpm * n_snr * n_trials
    done  = 0
    print(f"   Running {total} Monte Carlo trials …")

    for di, dr in enumerate(drop_rates):
        for bi, bpm_true in enumerate(breathing_rates_bpm):
            for si, snr_db in enumerate(SNR_DB_LEVELS):
                noise_std = snr_db_to_noise_std(snr_db)
                for ti in range(n_trials):
                    seed = seed_base + di * 10000 + bi * 1000 + si * 100 + ti
                    t_hr, x_hr = ground_truth_breathing(
                        HIRES_FS, DURATION_S, bpm_true,
                        noise_std=noise_std, seed=seed,
                    )
                    t_rx   = generate_rx_times(DURATION_S, seed=seed + 1)
                    t_kept = apply_drops(t_rx, drop_rate=dr, seed=seed + 3)
                    samples = np.interp(t_kept, t_hr, x_hr)
                    bpm_est, _, _, _ = estimate_breathing_rate_bpm(
                        samples, DURATION_S, len(samples) / DURATION_S
                    )
                    # errors[di, bi, si, ti] = bpm_est - bpm_true
                    errors[di, bi, si, ti] = 100 * (1 - (np.abs(bpm_true - bpm_est) / bpm_true))
                    done += 1
                    if done % 100 == 0:
                        print(f"     {done}/{total}", end="\r")

    print(f"     {total}/{total} — done.")

    # Colour cycle for breathing rates
    bpm_colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_bpm))

    fig, axes = plt.subplots(
        1, n_dr,
        figsize=(4.5 * n_dr, 4.2),
        sharey=True,
    )
    if n_dr == 1:
        axes = [axes]

    for di, dr in enumerate(drop_rates):
        ax = axes[di]
        for bi, bpm_true in enumerate(breathing_rates_bpm):
            mean_err = np.nanmean(errors[di, bi, :, :], axis=-1)   # (n_snr,)
            std_err  = np.nanstd( errors[di, bi, :, :], axis=-1)

            ax.plot(SNR_DB_LEVELS, mean_err,
                    "o-", color=bpm_colors[bi], lw=1.4,
                    label=f"{bpm_true:.0f} bpm")
            ax.fill_between(SNR_DB_LEVELS,
                            mean_err - std_err,
                            mean_err + std_err,
                            color=bpm_colors[bi], alpha=0.15)

        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xlabel("SNR (dB)")
        if di == 0:
            ax.set_ylabel("BPM error  (est. − true)  [bpm]")
        ax.set_title(f"Drop rate = {dr*100:.1f}%")
        ax.set_xticks(SNR_DB_LEVELS)
        ax.set_xlim(SNR_DB_LEVELS[0] - 1, SNR_DB_LEVELS[-1] + 1)
        ax.legend(title="True rate", fontsize=8, title_fontsize=8,
                  loc="upper right")

    fig.suptitle(
        "BPM estimation error vs. SNR\n"
        "(mean ± 1 SD over Monte Carlo trials, jittered sampling)",
        fontsize=10, y=1.01,
    )
    fig.tight_layout()
    path = os.path.join(outdir, "fig_sim_snr_bpm_error.png")
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 5: BPM error heatmap — SNR × drop rate  (averaged across rates/trials)
# ---------------------------------------------------------------------------
def fig_snr_drop_heatmap(outdir,
                         breathing_rates_bpm=(8, 12, 15, 18, 22),
                         drop_rates=(0.0, 0.005, 0.01, 0.02, 0.05),
                         n_trials=15,
                         seed_base=400):
    """
    RMSE heatmap: rows = SNR levels, columns = drop rates.
    Averaged over all breathing rates and Monte Carlo seeds.
    """
    n_snr = len(SNR_DB_LEVELS)
    n_dr  = len(drop_rates)

    rmse_grid = np.zeros((n_snr, n_dr))
    total = n_snr * n_dr * len(breathing_rates_bpm) * n_trials
    done  = 0
    print(f"   Running {total} Monte Carlo trials for heatmap …")

    for si, snr_db in enumerate(SNR_DB_LEVELS):
        noise_std = snr_db_to_noise_std(snr_db)
        for di, dr in enumerate(drop_rates):
            errs = []
            for bi, bpm_true in enumerate(breathing_rates_bpm):
                for ti in range(n_trials):
                    seed = seed_base + si*10000 + di*1000 + bi*100 + ti
                    t_hr, x_hr = ground_truth_breathing(
                        HIRES_FS, DURATION_S, bpm_true,
                        noise_std=noise_std, seed=seed,
                    )
                    t_rx   = generate_rx_times(DURATION_S, seed=seed + 1)
                    t_kept = apply_drops(t_rx, drop_rate=dr, seed=seed + 3)
                    samples = np.interp(t_kept, t_hr, x_hr)
                    bpm_est, _, _, _ = estimate_breathing_rate_bpm(
                        samples, DURATION_S, len(samples) / DURATION_S
                    )
                    errs.append((bpm_est - bpm_true) ** 2)
                    done += 1
                    if done % 100 == 0:
                        print(f"     {done}/{total}", end="\r")
            rmse_grid[si, di] = np.sqrt(np.mean(errs))

    print(f"     {total}/{total} — done.")

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    im = ax.imshow(rmse_grid, aspect="auto", origin="lower",
                   cmap="RdYlGn_r", vmin=0)

    ax.set_xticks(range(n_dr))
    ax.set_xticklabels([f"{dr*100:.1f}%" for dr in drop_rates])
    ax.set_yticks(range(n_snr))
    ax.set_yticklabels([f"{s:+d}" for s in SNR_DB_LEVELS])
    ax.set_xlabel("Drop rate")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("RMSE of BPM estimate  (bpm)\n"
                 "averaged over breathing rates and Monte Carlo seeds")

    # Annotate cells with RMSE value
    for si in range(n_snr):
        for di in range(n_dr):
            ax.text(di, si, f"{rmse_grid[si, di]:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="black" if rmse_grid[si, di] < 0.6 * rmse_grid.max()
                    else "white")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("RMSE (bpm)")

    fig.tight_layout()
    path = os.path.join(outdir, "fig_sim_snr_drop_heatmap.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    outdir = "./sim_outputs"
    os.makedirs(outdir, exist_ok=True)

    print(f"Effective sampling rate assumed by pipeline: {EFFECTIVE_FS:.3f} Hz")
    print(f"Rx interval model: shifted Exp, mean {RX_MEAN_MS} ms, "
          f"std {RX_STD_MS} ms\n")

    # print("→ Figure 1: time-domain illustration")
    # f1 = fig_time_domain(outdir)
    # print(f"   saved: {f1}")

    # print("→ Figure 2: PSD comparison (drop rate sweep)")
    # f2 = fig_psd_comparison(outdir)
    # print(f"   saved: {f2}")

    # print("→ Figure 3: PSD comparison across SNR levels")
    # f3 = fig_snr_psd_comparison(outdir)
    # print(f"   saved: {f3}")

    # print("→ Figure 4: BPM error vs SNR (Monte Carlo)")
    # f4 = fig_snr_bpm_error(outdir)
    # print(f"   saved: {f4}")

    # print("→ Figure 5: RMSE heatmap — SNR × drop rate")
    # # f5 = fig_snr_drop_heatmap(outdir)
    # print(f"   saved: {f5}")