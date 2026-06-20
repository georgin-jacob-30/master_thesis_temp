"""
Simulation: Impact of CSI sampling irregularity on breathing-rate estimation.

Figures produced
────────────────
  Fig 1 — PSD of the ground-truth signal (annotated components)
  Fig 2 — Post-pipeline PSD: ideal vs jitter + packet drop (SNR = default)
  Fig 3 — Post-pipeline PSD: fixed 2 % drop, sweep SNR levels
  Fig 4 — Monte Carlo BPM error: drop rate × SNR (mean ± 1 SD)
  Fig 5 — NRMSE and Pearson: drop rate × SNR heatmaps
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import welch

# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib publication style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         10,
    "axes.labelsize":    10,
    "axes.titlesize":    11,
    "legend.fontsize":   9,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "figure.dpi":        120,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "lines.linewidth":   1.2,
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
EFFECTIVE_FS = 1000.0 / RX_MEAN_MS   # ≈ 49.2 Hz  (what the pipeline assumes)
HIRES_FS     = 1000.0                 # ground-truth resolution

HEART_RATE_BPM_DEFAULT = 72.0
HEART_AMPLITUDE        = 0.15
DRIFT_AMPLITUDE        = 0.25
NOISE_STD_DEFAULT      = 0.04        # ≈ 22 dB SNR

# SNR reference: unit-amplitude breathing sine → power = 0.5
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
    """
    Realistic CIR-peak variation:
      – Breathing fundamental + 2nd harmonic (inhale/exhale asymmetry)
      – Cardiac component (above breathing band)
      – Slow baseline drift (below breathing band)
      – Broadband measurement noise
    """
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
    """Pure breathing reference (no cardiac / drift / noise)."""
    t    = np.arange(0, duration, 1.0 / fs)
    f_br = breathing_bpm / 60.0
    return t, (np.sin(2 * np.pi * f_br * t)
               + asymmetry * np.sin(4 * np.pi * f_br * t + 0.3))


# ─────────────────────────────────────────────────────────────────────────────
# Sampling model
# ─────────────────────────────────────────────────────────────────────────────
def generate_rx_times(duration, seed=0):
    """Shifted-exponential inter-packet model: mean = 20.33 ms, std = 0.65 ms."""
    rng = np.random.default_rng(seed)
    shift_ms = RX_MEAN_MS - RX_STD_MS
    n_est    = int(duration * 1000 / RX_MEAN_MS * 1.2)
    ivl_ms   = shift_ms + rng.exponential(scale=RX_STD_MS, size=n_est)
    t_rx     = np.cumsum(ivl_ms) / 1000.0
    return t_rx[t_rx < duration]


def apply_drops(times, drop_rate, seed=0):
    """Bernoulli packet drops."""
    if drop_rate <= 0:
        return times.copy()
    rng  = np.random.default_rng(seed)
    keep = rng.random(len(times)) > drop_rate
    return times[keep]


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def perform_pre_processing(channel_variation, sampling_freq):
    """FIR bandpass: 5–37 bpm passband."""
    bpflt = signal.firwin(
        numtaps=21,
        cutoff=(5/60, 37/60),
        pass_zero=False,
        fs=int(sampling_freq),
        window="hamming",
    )
    return signal.filtfilt(bpflt, [1.0], channel_variation)


def estimate_breathing_rate(samples, fs):
    """
    Returns (bpm_est, f_hz, psd, filtered_signal).
    Single-segment Hann-windowed Welch → freq resolution = fs/N.
    """
    filt = perform_pre_processing(samples, fs)
    n    = len(filt)
    f, psd = welch(filt, fs=fs, nperseg=n, noverlap=0,
                   window="hann", scaling="density")
    band      = (f >= 5/60) & (f <= 37/60)
    peak_f_hz = f[band][np.argmax(psd[band])]
    return peak_f_hz * 60.0, f, psd, filt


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
    bpm_est, f, psd, filt = estimate_breathing_rate(samples, EFFECTIVE_FS)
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
    """
    Pearson r and NRMSE between pipeline output and pure breathing reference,
    evaluated at the actual (jittered/dropped) sample instants.

    NRMSE = RMSE / std(reference)   — normalised by reference amplitude
    """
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
# FIGURE 1 — Ground-truth PSD (all components annotated)
# ═════════════════════════════════════════════════════════════════════════════
def fig_ground_truth_psd(outdir, breathing_bpm=15.0, seed=42):
    """
    Raw PSD of the simulated ground-truth CIR signal at 1 kHz.
    Breathing, cardiac, and drift components are annotated.
    """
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

    # Passband shading
    ax.axvspan(5, 37, color="green", alpha=0.10, label="Filter passband (5–37 bpm)")

    # Annotations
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
    ax.set_ylabel("PSD (a.u.²/Hz)")
    ax.set_title(f"Ground-truth signal spectrum  "
                 f"(breathing = {breathing_bpm:.0f} bpm, SNR ≈ {10*np.log10(_SIGNAL_POWER_REF/NOISE_STD_DEFAULT**2):.0f} dB)")
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    path = os.path.join(outdir, "fig1_ground_truth_psd.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Pipeline PSD: ideal vs jitter + various drop rates
# ═════════════════════════════════════════════════════════════════════════════
def fig_pipeline_psd_drop(outdir, breathing_bpm=15.0, seed=100):
    """
    Two-panel figure:
      (a) raw pre-filter PSD of the ideally-sampled signal (shows all components)
      (b) post-filter PSD: ideal-uniform vs jitter + each drop rate
    Fixed SNR = default (≈ 22 dB).
    """
    drop_rates = [0.000, 0.005, 0.010, 0.020, 0.050]

    t_hr, x_hr = ground_truth_breathing(
        HIRES_FS, DURATION_S, breathing_bpm, seed=seed)
    t_uniform = np.arange(0, DURATION_S, 1.0 / EFFECTIVE_FS)
    x_uniform = np.interp(t_uniform, t_hr, x_hr)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # ── (a) raw PSD of ideal uniform samples ─────────────────────────────
    f_raw, psd_raw = welch(x_uniform, fs=EFFECTIVE_FS,
                           nperseg=len(x_uniform), window="hann",
                           scaling="density")
    axes[0].semilogy(f_raw * 60, psd_raw, color="#222222", lw=1.2,
                     label="Ideal-uniform samples (pre-filter)")
    axes[0].axvspan(5, 37, color="green", alpha=0.08,
                    label="Filter passband (5–37 bpm)")
    axes[0].axvline(breathing_bpm, color="grey", ls=":", lw=0.9)
    axes[0].annotate(f"Breathing\n{breathing_bpm:.0f} bpm",
                     xy=(breathing_bpm, 1e2), xytext=(breathing_bpm - 9, 5e2),
                     fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[0].axvline(HEART_RATE_BPM_DEFAULT, color="grey", ls=":", lw=0.9)
    axes[0].annotate(f"Cardiac\n{HEART_RATE_BPM_DEFAULT:.0f} bpm",
                     xy=(HEART_RATE_BPM_DEFAULT, 1e0),
                     xytext=(HEART_RATE_BPM_DEFAULT + 5, 1e1),
                     fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[0].set_xlim(0, 150)
    axes[0].set_ylim(1e-8, 1e4)
    axes[0].set_xlabel("Frequency (bpm)")
    axes[0].set_ylabel("PSD (a.u.²/Hz)")
    axes[0].set_title("(a) Raw spectrum — components visible")
    axes[0].legend(loc="lower left", fontsize=8)

    # ── (b) post-filter PSD per drop rate ────────────────────────────────
    bpm_uni, f_uni, psd_uni, _ = estimate_breathing_rate(x_uniform, EFFECTIVE_FS)
    axes[1].semilogy(f_uni * 60, psd_uni, color="#222222", lw=1.8, zorder=5,
                     label=f"Ideal uniform  (est. {bpm_uni:.1f} bpm)")

    for dr in drop_rates:
        res = single_trial(breathing_bpm, dr, seed=seed)
        axes[1].semilogy(res["f_psd"] * 60, res["psd"],
                         color=DROP_COLORS[dr], lw=1.0, alpha=0.85,
                         label=f"{dr*100:.1f}% drops  (est. {res['bpm_est']:.1f} bpm)")

    axes[1].axvline(breathing_bpm, color="grey", ls=":", lw=0.9,
                    label=f"True rate ({breathing_bpm:.0f} bpm)")
    axes[1].set_xlim(0, 40)
    axes[1].set_ylim(1e-8, 1e2)
    axes[1].set_xlabel("Frequency (bpm)")
    axes[1].set_ylabel("PSD (a.u.²/Hz)")
    axes[1].set_title("(b) Post-filter PSD — varying drop rate")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig2_pipeline_psd_drop.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Pipeline PSD: 2 % drop, sweep SNR
# ═════════════════════════════════════════════════════════════════════════════
def fig_pipeline_psd_snr(outdir, breathing_bpm=15.0,
                         drop_rate=0.02, seed=200):
    """
    Post-filter PSD at fixed 2 % drop rate for each SNR level.
    """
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
    ax.set_ylabel("PSD (a.u.²/Hz)")
    ax.set_title(f"Post-filter PSD — varying SNR  "
                 f"(drop rate = {drop_rate*100:.0f}%,  breathing = {breathing_bpm:.0f} bpm)")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "fig3_pipeline_psd_snr.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Monte Carlo BPM error: drop rate × SNR
# ═════════════════════════════════════════════════════════════════════════════
def fig_bpm_error_mc(outdir,
                     breathing_rates_bpm=(8, 12, 15, 18, 22),
                     drop_rates=(0.000, 0.010, 0.020, 0.050),
                     n_trials=25,
                     seed_base=300):
    """
    Four-panel figure — one subplot per drop rate.
    Each subplot: mean BPM error (± 1 SD shading) vs SNR,
    one line per breathing rate.

    BPM error = bpm_est − bpm_true   (signed, in bpm)
    """
    n_snr = len(SNR_DB_LEVELS)
    n_bpm = len(breathing_rates_bpm)
    n_dr  = len(drop_rates)

    # errors[di, bi, si, ti]
    errors = np.full((n_dr, n_bpm, n_snr, n_trials), np.nan)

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
                    # errors[di, bi, si, ti] = res["bpm_est"] - bpm_true
                    errors[di, bi, si, ti] = 100 * (1 - (np.abs(bpm_true - res["bpm_est"]) / bpm_true))
                    done += 1
                    if done % 200 == 0:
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
            ax.set_ylabel("BPM error  (est. − true, bpm)")
        ax.set_title(f"Drop rate = {dr*100:.1f}%")
        ax.set_xticks(SNR_DB_LEVELS)
        ax.tick_params(axis='x', labelrotation=45)
        ax.legend(title="True rate", fontsize=7, title_fontsize=8,
                  loc="upper left")

    fig.suptitle(
        "Monte Carlo BPM error vs SNR  (mean ± 1 SD,  jittered + dropped sampling)",
        fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(outdir, "fig4_bpm_error_mc.png")
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return path, errors


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — NRMSE and Pearson heatmaps: SNR × drop rate
# ═════════════════════════════════════════════════════════════════════════════
def fig_recovery_metrics(outdir,
                         breathing_rates_bpm=(8, 12, 15, 18, 22),
                         drop_rates=(0.000, 0.005, 0.010, 0.020, 0.050),
                         n_trials=20,
                         seed_base=400):
    """
    Two heatmaps (SNR [rows] × drop rate [cols]):
      Left  — mean Pearson r
      Right — mean NRMSE

    Definition recap
    ────────────────
    Pearson r : correlation between pipeline output and pure breathing
                reference, evaluated at the actual (jittered) sample instants,
                after trimming 2 s filter transients at each end.

    NRMSE     : RMSE(recovered, reference) / std(reference)
                Normalised so values are independent of breathing amplitude.
    """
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
                    if done % 200 == 0:
                        print(f"     {done}/{total}", end="\r")
            pearson_grid[si, di] = np.nanmean(p_vals)
            nrmse_grid[si, di]   = np.nanmean(n_vals)
    print(f"     {total}/{total} — done.")

    x_labels = [f"{dr*100:.1f}%" for dr in drop_rates]
    y_labels  = [f"{s:+d}" for s in SNR_DB_LEVELS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # ── Pearson heatmap ───────────────────────────────────────────────────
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

    # ── NRMSE heatmap ─────────────────────────────────────────────────────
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
        "Signal recovery metrics — heatmap over SNR × drop rate\n"
        "(averaged over breathing rates and Monte Carlo seeds)",
        fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(outdir, "fig5_recovery_metrics.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    # ── Console summary ───────────────────────────────────────────────────
    print("\n=== Recovery metrics summary (averaged over all SNR and bpm) ===")
    print(f"{'Drop rate':>10}  {'Pearson r':>10}  {'NRMSE':>10}")
    for di, dr in enumerate(drop_rates):
        print(f"{dr*100:>9.1f}%  "
              f"{np.mean(pearson_grid[:, di]):>10.4f}  "
              f"{np.mean(nrmse_grid[:, di]):>10.4f}")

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
    # f2 = fig_pipeline_psd_drop(outdir)
    # print(f"   saved: {f2}\n")

    # print("→ Figure 3: post-pipeline PSD — SNR sweep (2 % drops)")
    # f3 = fig_pipeline_psd_snr(outdir)
    # print(f"   saved: {f3}\n")

    print("→ Figure 4: Monte Carlo BPM error — drop rate × SNR")
    drop_rates=[0.020]
    f4, _ = fig_bpm_error_mc(outdir, drop_rates=drop_rates)
    print(f"   saved: {f4}\n")

    # print("→ Figure 5: NRMSE and Pearson heatmaps — SNR × drop rate")
    # f5, _, _ = fig_recovery_metrics(outdir)
    # print(f"   saved: {f5}\n")

    # print("All figures saved to", outdir)