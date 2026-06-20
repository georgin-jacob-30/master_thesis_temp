"""
Simulation: Impact of CSI sampling irregularity on breathing-rate estimation.
(Fixed version — consistent metrics, all figures enabled, summary table added)

Figures produced
────────────────
  Fig 1 — PSD of the ground-truth signal (annotated components)
  Fig 2 — Post-pipeline PSD: ideal vs jitter + packet drop (SNR = default)
  Fig 3 — Post-pipeline PSD: fixed 2 % drop, sweep SNR levels
  Fig 4 — Monte Carlo BPM accuracy: drop rate × SNR (mean ± 1 SD)
  Fig 5 — NRMSE and Pearson: drop rate × SNR heatmaps
  Summary — Console table of aggregate metrics for the conclusion
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import welch
from scipy.signal import periodogram
from scipy.signal.windows import kaiser  # Updated import path

from signal_processing_fun import perform_pre_processing

# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib publication style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "text.usetex":       True,
    "font.size":         10,
    "axes.labelsize":    11,
    "axes.titlesize":    12,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.linewidth":    0.4,
    "lines.linewidth":   1.4,
    "lines.markersize":  5,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

# ─────────────────────────────────────────────────────────────────────────────
# Colour palettes
# ─────────────────────────────────────────────────────────────────────────────
DROP_COLORS = {
    0.000: "#1f77b4",
    0.005: "#2ca02c",
    0.010: "#ff7f0e",
    0.020: "#d62728",
    0.050: "#9467bd",
}
SNR_DB_LEVELS = [-5, 0, 5, 10, 15, 20, 30]
SNR_COLORS = {
    -5:  "#d62728",
     0:  "#ff7f0e",
     5:  "#bcbd22",
    10:  "#2ca02c",
    15:  "#17becf",
    20:  "#1f77b4",
    30:  "#9467bd",
}

# ─────────────────────────────────────────────────────────────────────────────
# Physical / pipeline constants
# ─────────────────────────────────────────────────────────────────────────────
RX_MEAN_MS   = 20.33
RX_STD_MS    = 0.65
DURATION_S   = 60.0
EFFECTIVE_FS = 1000.0 / RX_MEAN_MS   # ≈ 49.2 Hz
HIRES_FS     = 1000.0

HEART_RATE_BPM_DEFAULT = 72.0
HEART_AMPLITUDE        = 0.15
DRIFT_AMPLITUDE        = 0.25
NOISE_STD_DEFAULT      = 0.04

_SIGNAL_POWER_REF = 0.5


def snr_to_noise_std(snr_db: float) -> float:
    return np.sqrt(_SIGNAL_POWER_REF / 10.0 ** (snr_db / 10.0))


# ─────────────────────────────────────────────────────────────────────────────
# Signal generation
# ─────────────────────────────────────────────────────────────────────────────
def ground_truth_breathing(fs, duration, breathing_bpm,
                           noise_std=NOISE_STD_DEFAULT,
                           heart_rate_bpm=HEART_RATE_BPM_DEFAULT,
                           heart_amp=HEART_AMPLITUDE,
                           drift_amp=DRIFT_AMPLITUDE,
                           asymmetry=0.15, seed=0):
    rng = np.random.default_rng(seed)
    t   = np.arange(0, duration, 1.0 / fs)
    f_br = breathing_bpm / 60.0
    f_hr = heart_rate_bpm / 60.0

    sig = (np.sin(2 * np.pi * f_br * t)
           + asymmetry * np.sin(4 * np.pi * f_br * t + 0.3))
    sig += heart_amp * np.sin(2 * np.pi * f_hr * t + rng.uniform(0, 2*np.pi))
    drift = (np.sin(2 * np.pi * 0.012 * t + rng.uniform(0, 2*np.pi))
             + 0.5 * np.sin(2 * np.pi * 0.005 * t + rng.uniform(0, 2*np.pi)))
    sig += drift_amp * drift
    sig += noise_std * rng.standard_normal(len(t))
    return t, sig


def breathing_only_signal(fs, duration, breathing_bpm, asymmetry=0.15):
    t    = np.arange(0, duration, 1.0 / fs)
    f_br = breathing_bpm / 60.0
    return t, (np.sin(2 * np.pi * f_br * t)
               + asymmetry * np.sin(4 * np.pi * f_br * t + 0.3))


# ─────────────────────────────────────────────────────────────────────────────
# Sampling model
# ─────────────────────────────────────────────────────────────────────────────
def generate_rx_times(duration, seed=0):
    rng = np.random.default_rng(seed)
    shift_ms = RX_MEAN_MS - RX_STD_MS
    n_est    = int(duration * 1000 / RX_MEAN_MS * 1.2)
    ivl_ms   = shift_ms + rng.exponential(scale=RX_STD_MS, size=n_est)
    t_rx     = np.cumsum(ivl_ms) / 1000.0
    return t_rx[t_rx < duration]


def apply_drops(times, drop_rate, seed=0):
    if drop_rate <= 0:
        return times.copy()
    rng  = np.random.default_rng(seed)
    keep = rng.random(len(times)) > drop_rate
    return times[keep]


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────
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

# def perform_pre_processing(channel_variation, sampling_freq):
#     bpflt = signal.firwin(
#         numtaps=21,
#         cutoff=(5/60, 37/60),
#         pass_zero=False,
#         fs=int(sampling_freq),
#         window="hamming",
#     )
#     return signal.filtfilt(bpflt, [1.0], channel_variation)


def estimate_breathing_rate(samples, duration, sampling_frq):
    filt = perform_pre_processing(samples, duration, sampling_frq)
    n    = len(filt)
    f, psd = welch(filt, fs=sampling_frq, nperseg=n, noverlap=0,
                   window="hann", scaling="density")
    band      = (f >= 5/60) & (f <= 37/60)
    peak_f_hz = f[band][np.argmax(psd[band])]
    return peak_f_hz * 60.0, f, psd, filt
    # filtered_cir = perform_pre_processing(samples, duration, sampling_frq)
    
    # Est_pks, est_bpm, fre_axis, psd = get_bpm(filtered_cir, sampling_frq)
    # return est_bpm, fre_axis, psd, filtered_cir



# ─────────────────────────────────────────────────────────────────────────────
# One end-to-end trial
# ─────────────────────────────────────────────────────────────────────────────
def single_trial(breathing_bpm, drop_rate, seed, noise_std=NOISE_STD_DEFAULT):
    t_hr, x_hr = ground_truth_breathing(
        HIRES_FS, DURATION_S, breathing_bpm,
        noise_std=noise_std, seed=seed)
    t_rx    = generate_rx_times(DURATION_S, seed=seed + 1)
    t_kept  = apply_drops(t_rx, drop_rate, seed=seed + 3)
    samples = np.interp(t_kept, t_hr, x_hr)
    bpm_est, f, psd, filt = estimate_breathing_rate(samples, DURATION_S, len(samples) / DURATION_S)
    # print(len(samples) / DURATION_S)
    return {
        "bpm_est": bpm_est, "bpm_true": breathing_bpm,
        "t_hr": t_hr, "x_hr": x_hr,
        "t_kept": t_kept, "samples": samples,
        "filt": filt, "f_psd": f, "psd": psd,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Time-domain recovery metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_recovery_metrics(breathing_bpm, drop_rate, seed,
                             noise_std=NOISE_STD_DEFAULT,
                             edge_trim_s=2.0):
    t_hr = np.arange(0, DURATION_S, 1.0 / HIRES_FS)
    _, breathing_ref = breathing_only_signal(HIRES_FS, DURATION_S, breathing_bpm)

    _, x_full = ground_truth_breathing(
        HIRES_FS, DURATION_S, breathing_bpm,
        noise_std=noise_std, seed=seed)

    t_rx    = generate_rx_times(DURATION_S, seed=seed + 1)
    t_kept  = apply_drops(t_rx, drop_rate, seed=seed + 2)
    samples = np.interp(t_kept, t_hr, x_full)

    recovered = perform_pre_processing(samples, EFFECTIVE_FS)
    truth_at_samples = np.interp(t_kept, t_hr, breathing_ref)

    edge = int(edge_trim_s * EFFECTIVE_FS)
    if len(truth_at_samples) < 2 * edge + 100:
        return np.nan, np.nan

    truth_trim = truth_at_samples[edge:-edge]
    rec_trim   = recovered[edge:-edge]

    pearson_r = np.corrcoef(truth_trim, rec_trim)[0, 1]
    nrmse     = np.sqrt(np.mean((truth_trim - rec_trim) ** 2)) / np.std(truth_trim)
    return pearson_r, nrmse


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 1
# ═════════════════════════════════════════════════════════════════════════════
def fig_ground_truth_psd(outdir, breathing_bpm=15.0, seed=42):
    t_hr, x_hr = ground_truth_breathing(
        HIRES_FS, DURATION_S, breathing_bpm,
        noise_std=NOISE_STD_DEFAULT, seed=seed)

    f_raw, psd_raw = welch(x_hr, fs=HIRES_FS,
                           nperseg=len(x_hr), window="hann",
                           scaling="density")
    f_bpm = f_raw * 60.0

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.semilogy(f_bpm, psd_raw, color="#222222", lw=1.2,
                label="Ground-truth PSD (1 kHz, no sampling)")
    ax.axvspan(5, 37, color="green", alpha=0.10, label=r"Filter passband (5--37 bpm)")

    annots = [
        (breathing_bpm,              1e2,  breathing_bpm - 9, 5e2,
         f"Breathing\nfundamental\n{breathing_bpm:.0f} bpm"),
        (2 * breathing_bpm,          5e0,  2*breathing_bpm + 3, 5e1,
         f"2nd harmonic\n{2*breathing_bpm:.0f} bpm"),
        (HEART_RATE_BPM_DEFAULT,     1e0,  HEART_RATE_BPM_DEFAULT + 6, 1e1,
         f"Cardiac\n{HEART_RATE_BPM_DEFAULT:.0f} bpm"),
        (0.72,                       1e1,  3.5,              1e2,
         "Baseline\ndrift"),
    ]
    for xv, yv, xt, yt, label in annots:
        ax.axvline(xv, color="grey", ls=":", lw=0.8)
        ax.annotate(label,
                    xy=(xv, yv), xytext=(xt, yt), fontsize=8, ha="center",
                    arrowprops=dict(arrowstyle="->", lw=0.6))

    ax.set_xlim(0, 160)
    ax.set_ylim(1e-7, 1e4)
    ax.set_xlabel("Frequency (bpm)")
    ax.set_ylabel(r"PSD (a.u.$^2$/Hz)")
    snr_val = 10*np.log10(_SIGNAL_POWER_REF/NOISE_STD_DEFAULT**2)
    ax.set_title(rf"Ground-truth signal spectrum  "
                 rf"(breathing = {breathing_bpm:.0f} bpm, SNR $\approx$ {snr_val:.0f} dB)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(outdir, "fig1_ground_truth_psd.png")
    fig.savefig(path)
    plt.close(fig)
    return path

# -------------------- Updated
def generate_base_signals(breathing_bpm, seed):
    """Helper to generate the shared baseline signals."""
    t_hr, x_hr = ground_truth_breathing(
        HIRES_FS, DURATION_S, breathing_bpm, seed=seed
    )
    t_uniform = np.arange(0, DURATION_S, 1.0 / EFFECTIVE_FS)
    x_uniform = np.interp(t_uniform, t_hr, x_hr)
    return x_uniform


def fig_pipeline_psd_raw(outdir, breathing_bpm=15.0, seed=100):
    """Generates and saves Figure (a): Raw spectrum components."""
    x_uniform = generate_base_signals(breathing_bpm, seed)
    
    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    f_raw, psd_raw = welch(x_uniform, fs=EFFECTIVE_FS,
                           nperseg=len(x_uniform), window="hann",
                           scaling="density")
    
    ax.semilogy(f_raw * 60, psd_raw, color="#222222", lw=1.2,
                label="Ideal-uniform samples (pre-filter)")
    ax.axvspan(5, 37, color="green", alpha=0.08,
               label=r"Filter passband (5--37 bpm)")
    
    # Breathing annotation
    ax.axvline(breathing_bpm, color="grey", ls=":", lw=0.9)
    ax.annotate(f"Breathing\n{breathing_bpm:.0f} bpm",
                xy=(breathing_bpm, 1e2), xytext=(breathing_bpm - 9, 5e2),
                fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.6))
    
    # Cardiac annotation
    ax.axvline(HEART_RATE_BPM_DEFAULT, color="grey", ls=":", lw=0.9)
    ax.annotate(f"Cardiac\n{HEART_RATE_BPM_DEFAULT:.0f} bpm",
                xy=(HEART_RATE_BPM_DEFAULT, 1e0),
                xytext=(HEART_RATE_BPM_DEFAULT + 5, 1e1),
                fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.6))
    
    ax.set_xlim(0, 150)
    ax.set_ylim(1e-8, 1e4)
    ax.set_xlabel("Frequency (bpm)")
    ax.set_ylabel(r"PSD (a.u.$^2$/Hz)")
    ax.set_title(r"Raw spectrum --- components visible")
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig2a_pipeline_psd_raw.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_pipeline_psd_drop(outdir, breathing_bpm=15, seed=100):
    """Generates and saves Figure (b): Post-filter PSD with varying drop rates."""
    x_uniform = generate_base_signals(breathing_bpm, seed)
    drop_rates = [0.000, 0.005, 0.010, 0.020, 0.050]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    bpm_uni, f_uni, psd_uni, _ = estimate_breathing_rate(x_uniform, DURATION_S,len(x_uniform) / DURATION_S)
    ax.semilogy(f_uni * 60, psd_uni, color="#222222", lw=1.8, zorder=5,
                label=f"Ideal uniform  (est. {bpm_uni:.1f} bpm)")

    for dr in drop_rates:
        res = single_trial(breathing_bpm, dr, seed=seed)
        ax.semilogy(res["f_psd"]*60, res["psd"],
                    color=DROP_COLORS[dr], lw=1.0, alpha=0.85,
                    label=rf"{dr*100:.1f}\% drops  (est. {res['bpm_est']:.1f} bpm)")

    ax.axvline(breathing_bpm, color="grey", ls=":", lw=0.9,
                label=f"True rate ({breathing_bpm:.0f} bpm)")
    
    ax.set_xlim(0, 40)
    ax.set_ylim(1e-8, 1e2)
    ax.set_xlabel("Frequency (bpm)")
    ax.set_ylabel(r"PSD (a.u.$^2$/Hz)")
    ax.set_title(r"Post-filter PSD used by Breathing rate Estimater at varying drop rate")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig2b_pipeline_psd_drop.png")
    fig.savefig(path)
    plt.show()
    plt.close(fig)
    return path




# # ═════════════════════════════════════════════════════════════════════════════
# # FIGURE 2
# # ═════════════════════════════════════════════════════════════════════════════
# def fig_pipeline_psd_drop(outdir, breathing_bpm=15.0, seed=100):
#     drop_rates = [0.000, 0.005, 0.010, 0.020, 0.050]

#     t_hr, x_hr = ground_truth_breathing(
#         HIRES_FS, DURATION_S, breathing_bpm, seed=seed)
#     t_uniform = np.arange(0, DURATION_S, 1.0 / EFFECTIVE_FS)
#     x_uniform = np.interp(t_uniform, t_hr, x_hr)

#     fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

#     f_raw, psd_raw = welch(x_uniform, fs=EFFECTIVE_FS,
#                            nperseg=len(x_uniform), window="hann",
#                            scaling="density")
#     axes[0].semilogy(f_raw * 60, psd_raw, color="#222222", lw=1.2,
#                      label="Ideal-uniform samples (pre-filter)")
#     axes[0].axvspan(5, 37, color="green", alpha=0.08,
#                     label=r"Filter passband (5--37 bpm)")
#     axes[0].axvline(breathing_bpm, color="grey", ls=":", lw=0.9)
#     axes[0].annotate(f"Breathing\n{breathing_bpm:.0f} bpm",
#                      xy=(breathing_bpm, 1e2), xytext=(breathing_bpm - 9, 5e2),
#                      fontsize=8, ha="center",
#                      arrowprops=dict(arrowstyle="->", lw=0.6))
#     axes[0].axvline(HEART_RATE_BPM_DEFAULT, color="grey", ls=":", lw=0.9)
#     axes[0].annotate(f"Cardiac\n{HEART_RATE_BPM_DEFAULT:.0f} bpm",
#                      xy=(HEART_RATE_BPM_DEFAULT, 1e0),
#                      xytext=(HEART_RATE_BPM_DEFAULT + 5, 1e1),
#                      fontsize=8, ha="center",
#                      arrowprops=dict(arrowstyle="->", lw=0.6))
#     axes[0].set_xlim(0, 150)
#     axes[0].set_ylim(1e-8, 1e4)
#     axes[0].set_xlabel("Frequency (bpm)")
#     axes[0].set_ylabel(r"PSD (a.u.$^2$/Hz)")
#     axes[0].set_title(r"(a) Raw spectrum --- components visible")
#     axes[0].legend(loc="lower left", fontsize=8)

#     bpm_uni, f_uni, psd_uni, _ = estimate_breathing_rate(x_uniform, EFFECTIVE_FS)
#     axes[1].semilogy(f_uni * 60, psd_uni, color="#222222", lw=1.8, zorder=5,
#                      label=f"Ideal uniform  (est. {bpm_uni:.1f} bpm)")

#     for dr in drop_rates:
#         res = single_trial(breathing_bpm, dr, seed=seed)
#         axes[1].semilogy(res["f_psd"] * 60, res["psd"],
#                          color=DROP_COLORS[dr], lw=1.0, alpha=0.85,
#                          label=rf"{dr*100:.1f}\% drops  (est. {res['bpm_est']:.1f} bpm)")

#     axes[1].axvline(breathing_bpm, color="grey", ls=":", lw=0.9,
#                     label=f"True rate ({breathing_bpm:.0f} bpm)")
#     axes[1].set_xlim(0, 40)
#     axes[1].set_ylim(1e-8, 1e2)
#     axes[1].set_xlabel("Frequency (bpm)")
#     axes[1].set_ylabel(r"PSD (a.u.$^2$/Hz)")
#     axes[1].set_title(r"(b) Post-filter PSD --- varying drop rate")
#     axes[1].legend(loc="upper right", fontsize=8)

#     fig.tight_layout()
#     path = os.path.join(outdir, "fig2_pipeline_psd_drop.png")
#     fig.savefig(path)
#     plt.close(fig)
#     return path


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 3
# ═════════════════════════════════════════════════════════════════════════════
def fig_pipeline_psd_snr(outdir, breathing_bpm=15.0,
                         drop_rate=0.02, seed=200):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    for snr_db in SNR_DB_LEVELS:
        noise_std = snr_to_noise_std(snr_db)
        res = single_trial(breathing_bpm, drop_rate, seed=seed,
                           noise_std=noise_std)
        ax.semilogy(res["f_psd"] * 60, res["psd"],
                    color=SNR_COLORS[snr_db], lw=1.1, alpha=0.85,
                    label=f"SNR = {snr_db:+d} dB  (est. {res['bpm_est']:.1f} bpm)")

    ax.axvline(breathing_bpm, color="black", ls="--", lw=1.0,
               label=f"True rate ({breathing_bpm:.0f} bpm)")
    ax.set_xlim(0, 40)
    ax.set_ylim(1e-8, 1e2)
    ax.set_xlabel("Frequency (bpm)")
    ax.set_ylabel(r"PSD (a.u.$^2$/Hz)")
    ax.set_title(rf"Post-filter PSD --- varying SNR  "
                 rf"(drop rate = {drop_rate*100:.0f}\%,  breathing = {breathing_bpm:.0f} bpm)")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig3_pipeline_psd_snr.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Monte Carlo BPM error (FIXED: uses signed BPM error consistently)
# ═════════════════════════════════════════════════════════════════════════════
def fig_bpm_error_mc(outdir,
                     breathing_rates_bpm=(8, 12, 15, 18, 22),
                     drop_rates=(0.000, 0.010, 0.020, 0.050),
                     n_trials=25,
                     seed_base=300):
    n_snr = len(SNR_DB_LEVELS)
    n_bpm = len(breathing_rates_bpm)
    n_dr  = len(drop_rates)

    # Store SIGNED BPM error and absolute error
    errors     = np.full((n_dr, n_bpm, n_snr, n_trials), np.nan)
    abs_errors = np.full((n_dr, n_bpm, n_snr, n_trials), np.nan)

    total = n_dr * n_bpm * n_snr * n_trials
    done  = 0
    print(f"   Fig 4: running {total} Monte Carlo trials …")
    for di, dr in enumerate(drop_rates):
        for bi, bpm_true in enumerate(breathing_rates_bpm):
            for si, snr_db in enumerate(SNR_DB_LEVELS):
                noise_std = snr_to_noise_std(snr_db)
                for ti in range(n_trials):
                    seed = seed_base + di*10000 + bi*1000 + si*100 + ti
                    res  = single_trial(bpm_true, dr, seed=seed,
                                        noise_std=noise_std)
                    # FIX: signed BPM error (est - true)
                    errors[di, bi, si, ti]     = res["bpm_est"] - bpm_true
                    abs_errors[di, bi, si, ti] = np.abs(res["bpm_est"] - bpm_true)
                    done += 1
                    if done % 500 == 0:
                        print(f"     {done}/{total}", end="\r")
    print(f"     {total}/{total} — done.")

    bpm_colors = plt.cm.plasma(np.linspace(0.1, 0.85, n_bpm))

    fig, axes = plt.subplots(1, n_dr, figsize=(4.5 * n_dr, 4.2), sharey=True)
    if n_dr == 1:
        axes = [axes]

    for di, dr in enumerate(drop_rates):
        ax = axes[di]
        for bi, bpm_true in enumerate(breathing_rates_bpm):
            mean_e = np.nanmean(errors[di, bi, :, :], axis=-1)
            std_e  = np.nanstd( errors[di, bi, :, :], axis=-1)
            ax.plot(SNR_DB_LEVELS, mean_e,
                    "o-", color=bpm_colors[bi], lw=1.4,
                    label=f"{bpm_true:.0f} bpm")
            ax.fill_between(SNR_DB_LEVELS,
                            mean_e - std_e, mean_e + std_e,
                            color=bpm_colors[bi], alpha=0.15)

        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xlabel("SNR (dB)")
        if di == 0:
            ax.set_ylabel(r"BPM error (est.$-$true, bpm)")
        ax.set_title(rf"Drop rate = {dr*100:.1f}\%")
        ax.set_xticks(SNR_DB_LEVELS)
        ax.tick_params(axis='x', labelrotation=45)
        ax.legend(title="True rate", fontsize=7, title_fontsize=8,
                  loc="upper left")

    fig.suptitle(
        r"Monte Carlo BPM error vs SNR  (mean $\pm$ 1 SD,  jittered + dropped sampling)",
        fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(outdir, "fig4_bpm_error_mc.png")
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # ── Print summary statistics for the conclusion ──────────────────────
    print("\n=== Fig 4: BPM error summary ===")
    print(f"{'Drop %':>7}  {'SNR(dB)':>7}  {'Mean err':>9}  {'SD':>7}  "
          f"{'MAE':>7}  {'Max|err|':>8}  {'<1bpm %':>8}")
    for di, dr in enumerate(drop_rates):
        for si, snr_db in enumerate(SNR_DB_LEVELS):
            errs_flat = errors[di, :, si, :].ravel()
            abs_flat  = abs_errors[di, :, si, :].ravel()
            mean_e    = np.nanmean(errs_flat)
            std_e     = np.nanstd(errs_flat)
            mae       = np.nanmean(abs_flat)
            max_abs   = np.nanmax(abs_flat)
            pct_lt1   = 100 * np.nanmean(abs_flat < 1.0)
            print(f"{dr*100:>6.1f}%  {snr_db:>+5d} dB  {mean_e:>+8.3f}  "
                  f"{std_e:>6.3f}  {mae:>6.3f}  {max_abs:>7.3f}  {pct_lt1:>7.1f}%")

    return path, errors, abs_errors


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — NRMSE and Pearson heatmaps
# ═════════════════════════════════════════════════════════════════════════════
def fig_recovery_metrics(outdir,
                         breathing_rates_bpm=(8, 12, 15, 18, 22),
                         drop_rates=(0.000, 0.005, 0.010, 0.020, 0.050),
                         n_trials=20,
                         seed_base=400):
    n_snr = len(SNR_DB_LEVELS)
    n_dr  = len(drop_rates)

    pearson_grid = np.zeros((n_snr, n_dr))
    nrmse_grid   = np.zeros((n_snr, n_dr))

    total = n_snr * n_dr * len(breathing_rates_bpm) * n_trials
    done  = 0
    print(f"   Fig 5: running {total} recovery-metric trials …")
    for si, snr_db in enumerate(SNR_DB_LEVELS):
        noise_std = snr_to_noise_std(snr_db)
        for di, dr in enumerate(drop_rates):
            p_vals, n_vals = [], []
            for bi, bpm in enumerate(breathing_rates_bpm):
                for ti in range(n_trials):
                    seed = seed_base + si*10000 + di*1000 + bi*100 + ti
                    p, n = compute_recovery_metrics(
                        bpm, dr, seed=seed, noise_std=noise_std)
                    p_vals.append(p)
                    n_vals.append(n)
                    done += 1
                    if done % 500 == 0:
                        print(f"     {done}/{total}", end="\r")
            pearson_grid[si, di] = np.nanmean(p_vals)
            nrmse_grid[si, di]   = np.nanmean(n_vals)
    print(f"     {total}/{total} — done.")

    x_labels = [rf"{dr*100:.1f}\%" for dr in drop_rates]
    y_labels  = [f"{s:+d}" for s in SNR_DB_LEVELS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    im1 = ax1.imshow(pearson_grid, aspect="auto", origin="lower",
                     cmap="RdYlGn", vmin=0.85, vmax=1.0)
    ax1.set_xticks(range(n_dr)); ax1.set_xticklabels(x_labels)
    ax1.set_yticks(range(n_snr)); ax1.set_yticklabels(y_labels)
    ax1.set_xlabel("Drop rate")
    ax1.set_ylabel("SNR (dB)")
    ax1.set_title("(a) Mean Pearson $r$\n(higher = better)")
    for si in range(n_snr):
        for di in range(n_dr):
            v = pearson_grid[si, di]
            ax1.text(di, si, f"{v:.3f}", ha="center", va="center",
                     fontsize=8,
                     color="black" if 0.90 < v < 0.98 else "white")
    fig.colorbar(im1, ax=ax1, shrink=0.85).set_label("Pearson $r$")

    im2 = ax2.imshow(nrmse_grid, aspect="auto", origin="lower",
                     cmap="RdYlGn_r",
                     vmin=nrmse_grid.min() * 0.95,
                     vmax=nrmse_grid.max() * 1.05)
    ax2.set_xticks(range(n_dr)); ax2.set_xticklabels(x_labels)
    ax2.set_yticks(range(n_snr)); ax2.set_yticklabels(y_labels)
    ax2.set_xlabel("Drop rate")
    ax2.set_ylabel("SNR (dB)")
    ax2.set_title("(b) Mean NRMSE\n(lower = better)")
    mid = (nrmse_grid.min() + nrmse_grid.max()) / 2
    for si in range(n_snr):
        for di in range(n_dr):
            v = nrmse_grid[si, di]
            ax2.text(di, si, f"{v:.3f}", ha="center", va="center",
                     fontsize=8,
                     color="black" if v < mid else "white")
    fig.colorbar(im2, ax=ax2, shrink=0.85).set_label("NRMSE")

    fig.suptitle(
        r"Signal recovery metrics --- heatmap over SNR $\times$ drop rate" "\n"
        r"(averaged over breathing rates and Monte Carlo seeds)",
        fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(outdir, "fig5_recovery_metrics.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Recovery metrics summary (averaged over all BPM) ===")
    print(f"{'SNR(dB)':>8}  {'Drop%':>7}  {'Pearson r':>10}  {'NRMSE':>10}")
    for si, snr_db in enumerate(SNR_DB_LEVELS):
        for di, dr in enumerate(drop_rates):
            print(f"{snr_db:>+6d} dB  {dr*100:>6.1f}%  "
                  f"{pearson_grid[si, di]:>10.4f}  "
                  f"{nrmse_grid[si, di]:>10.4f}")

    # Worst-case operating point summary
    print("\n=== Worst-case observed at measured platform conditions ===")
    print(f"  (drop ≤ 2.0%, SNR ≥ 5 dB)")
    mask_snr = [i for i, s in enumerate(SNR_DB_LEVELS) if s >= 5]
    mask_dr  = [i for i, d in enumerate(drop_rates) if d <= 0.020]
    p_sub = pearson_grid[np.ix_(mask_snr, mask_dr)]
    n_sub = nrmse_grid[np.ix_(mask_snr, mask_dr)]
    print(f"  Pearson r : min = {p_sub.min():.4f},  mean = {p_sub.mean():.4f}")
    print(f"  NRMSE     : max = {n_sub.max():.4f},  mean = {n_sub.mean():.4f}")

    return path, pearson_grid, nrmse_grid


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    outdir = "./sim3_outputs"
    os.makedirs(outdir, exist_ok=True)

    print(f"Pipeline assumed fs : {EFFECTIVE_FS:.3f} Hz")
    print(f"Rx jitter model     : shifted Exp  "
          f"(mean {RX_MEAN_MS} ms, std {RX_STD_MS} ms)\n")

    # print("→ Figure 1: ground-truth PSD")
    # f1 = fig_ground_truth_psd(outdir)
    # print(f"   saved: {f1}\n")

    # print("→ Figure 2: post-pipeline PSD — drop rate sweep")
    # f2a = fig_pipeline_psd_raw(outdir)
    # f2b = fig_pipeline_psd_drop(outdir)
    # print(f"   saved: {f2a}\n")
    # print(f"   saved: {f2b}\n")
    # # f2 = fig_pipeline_psd_drop(outdir)
    # print(f"   saved: {f2}\n")

    # print("→ Figure 3: post-pipeline PSD — SNR sweep (2 % drops)")
    # f3 = fig_pipeline_psd_snr(outdir)
    # print(f"   saved: {f3}\n")

    print("→ Figure 4: Monte Carlo BPM error — drop rate × SNR")
    f4, errors, abs_errors = fig_bpm_error_mc(outdir)
    print(f"   saved: {f4}\n")

    # print("→ Figure 5: NRMSE and Pearson heatmaps — SNR × drop rate")
    # f5, pearson_grid, nrmse_grid = fig_recovery_metrics(outdir)
    # print(f"   saved: {f5}\n")

    # print("\nAll figures saved to", outdir)