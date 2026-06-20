import scipy.io as sio
import numpy as np
import csv
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def analyze_timestamps(timestamps_ms: np.ndarray, nominal_fs: float, label: str = ""):
    """
    Compute timing statistics from a millisecond timestamp array.
 
    Parameters
    ----------
    timestamps_ms : np.ndarray
        Timestamps in milliseconds, first packet at 0.
    nominal_fs : float
        Nominal (configured) sample rate in Hz.
    label : str, optional
        A short label used in printed output (e.g. "80 Hz capture").
 
    Returns
    -------
    dict with keys:
        intervals_ms, mean_ms, median_ms, std_ms, min_ms, max_ms,
        jitter_ms (= std), effective_fs, bias_ms, bias_pct,
        freq_axis_error_pct, duration_s, n_samples, n_expected,
        n_missing, missing_pct, gaps (list of dicts)
    """
    expected_ms = 1000.0 / nominal_fs
    intervals = np.diff(timestamps_ms)
 
    mean_ms    = float(np.mean(intervals))
    median_ms  = float(np.median(intervals))
    std_ms     = float(np.std(intervals))
    min_ms     = float(np.min(intervals))
    max_ms     = float(np.max(intervals))
    bias_ms    = mean_ms - expected_ms
    bias_pct   = bias_ms / expected_ms * 100
 
    effective_fs       = 1000.0 / mean_ms
    freq_axis_error    = abs(nominal_fs - effective_fs) / nominal_fs * 100
 
    duration_s  = timestamps_ms[-1] / 1000.0
    n_samples   = len(timestamps_ms)
    n_expected  = duration_s * nominal_fs
    n_missing   = n_expected - n_samples
    missing_pct = n_missing / n_expected * 100
 
    # Detect hard gaps: interval > 1.5× expected
    gap_threshold = expected_ms * 1.5
    gap_indices   = np.where(intervals > gap_threshold)[0]
    gaps = []
    for idx in gap_indices:
        dropped = round(intervals[idx] / expected_ms) - 1
        gaps.append({
            "sample_index": int(idx + 1),          # index of the sample after the gap
            "timestamp_ms": float(timestamps_ms[idx + 1]),
            "interval_ms":  float(intervals[idx]),
            "dropped":      int(dropped),
        })
 
    stats = dict(
        intervals_ms        = intervals,
        expected_ms         = expected_ms,
        mean_ms             = mean_ms,
        median_ms           = median_ms,
        std_ms              = std_ms,
        jitter_ms           = std_ms,
        min_ms              = min_ms,
        max_ms              = max_ms,
        bias_ms             = bias_ms,
        bias_pct            = bias_pct,
        effective_fs        = effective_fs,
        freq_axis_error_pct = freq_axis_error,
        duration_s          = duration_s,
        n_samples           = n_samples,
        n_expected          = n_expected,
        n_missing           = n_missing,
        missing_pct         = missing_pct,
        gaps                = gaps,
        nominal_fs          = nominal_fs,
        label               = label,
    )
 
    if label:
        print_timing_stats(stats)
 
    return stats
 
 
def print_timing_stats(stats: dict):
    """Pretty-print the timing statistics returned by analyze_timestamps."""
    lbl = f"  [{stats['label']}]" if stats["label"] else ""
    sep = "─" * 52
    print(f"\n{sep}")
    print(f"  Timing analysis{lbl}")
    print(sep)
    print(f"  Nominal rate        : {stats['nominal_fs']:.1f} Hz")
    print(f"  Effective rate      : {stats['effective_fs']:.2f} Hz")
    print(f"  Expected interval   : {stats['expected_ms']:.3f} ms")
    print(f"  Mean interval       : {stats['mean_ms']:.4f} ms")
    print(f"  Median interval     : {stats['median_ms']:.4f} ms")
    print(f"  Std / jitter        : {stats['std_ms']:.4f} ms")
    print(f"  Min interval        : {stats['min_ms']:.4f} ms")
    print(f"  Max interval        : {stats['max_ms']:.4f} ms")
   #  print(f"  Systematic bias     : {stats['bias_ms']:+.4f} ms  ({stats['bias_pct']:+.2f}%)")
   #  print(f"  FFT freq-axis error : {stats['freq_axis_error_pct']:.2f}%")
    print(f"  Duration            : {stats['duration_s']:.3f} s")
    print(f"  Samples received    : {stats['n_samples']}")
    print(f"  Samples expected    : {stats['n_expected']:.1f}")
    print(f"  Missing (total)     : {stats['n_missing']:.1f}  ({stats['missing_pct']:.2f}%)")
    print(f"  Hard gaps (>1.5×T)  : {len(stats['gaps'])}")
    for g in stats["gaps"]:
        print(f"    @ {g['timestamp_ms']:.1f} ms  interval={g['interval_ms']:.2f} ms  "
              f"dropped≈{g['dropped']}")
    print(sep)
 
 
def snr_loss_db(freq_hz: float, jitter_ms: float) -> float:
    """Return jitter-induced SNR loss in dB at a given frequency."""
    sigma_s = jitter_ms / 1000.0
    arg = 2 * np.pi * freq_hz * sigma_s
    if arg <= 0:
        return 0.0
    return 20 * np.log10(arg)
 
 
def plot_timing_analysis(
    timestamps_ms: np.ndarray,
    nominal_fs: float,
    label: str = "",
    figsize: tuple = (8, 5),
    color: str = "#1f77b4",
    gap_color: str = "#d62728",
    every_nth: int = 5,
    save_prefix: str = "",
) -> tuple:
    """
    Plot four individual timing analysis figures and optionally save each separately:
      (A) Interval histogram with expected & mean lines
      (B) Interval time series with gap markers
      (C) SNR loss vs frequency due to jitter
      (D) Summary stat table

    Parameters
    ----------
    timestamps_ms : np.ndarray
        Timestamps in milliseconds, first sample at 0.
    nominal_fs : float
        Configured sample rate in Hz.
    label : str
        Title label (e.g. "100 Hz capture").
    figsize : tuple
        Matplotlib figure size for each individual plot.
    color : str
        Main accent colour for this dataset.
    gap_color : str
        Colour used to highlight hard gaps.
    every_nth : int
        Plot every N-th interval in the time-series panel to keep it readable.
    save_prefix : str
        File path prefix for saving individual figures (e.g. "my_file").
        Saves as <save_prefix>_A_histogram.png, _B_interval_over_time.png, etc.

    Returns
    -------
    (figs, axes_list, stats) - list of 4 Figures, list of 4 Axes, and stats dict.
    """
    stats = analyze_timestamps(timestamps_ms, nominal_fs, label=label)
    intervals   = stats["intervals_ms"]
    expected_ms = stats["expected_ms"]
    mean_ms     = stats["mean_ms"]
    std_ms      = stats["std_ms"]
    nyquist     = nominal_fs / 2.0

    base_title = f"Timing analysis - {label or f'{nominal_fs:.0f} Hz'}"
    figs = []
    axes_list = []

    # -- (A) Histogram ---------------------------------------------------------
    fig_a, ax_hist = plt.subplots(figsize=figsize, constrained_layout=True)
    fig_a.suptitle(base_title, fontsize=13, fontweight="bold")

    q1, q99 = np.percentile(intervals, 1), np.percentile(intervals, 99)
    margin   = (q99 - q1) * 0.5
    bin_low  = max(0, q1 - margin)
    bin_high = q99 + margin
    bins     = np.linspace(bin_low, bin_high, 50)

    counts, edges, patches = ax_hist.hist(
        intervals, bins=bins, color=color, alpha=0.75, edgecolor="white", linewidth=0.4
    )
    for patch, left in zip(patches, edges[:-1]):
        if left < expected_ms * 0.8 or left > expected_ms * 2.0:
            patch.set_facecolor(gap_color)
            patch.set_alpha(0.6)

    ax_hist.axvline(expected_ms, color=gap_color,   lw=1.8, ls="--", label=f"Expected {expected_ms:.2f} ms")
    ax_hist.axvline(mean_ms,     color="darkorange", lw=1.8, ls="--", label=f"Mean {mean_ms:.2f} ms")
    ax_hist.axvspan(mean_ms - std_ms, mean_ms + std_ms,
                    alpha=0.12, color="darkorange", label=f"+/-1sigma ({std_ms:.3f} ms)")

    ax_hist.set_xlabel("Interval (ms)", fontsize=10)
    ax_hist.set_ylabel("Count", fontsize=10)
    ax_hist.set_title("(A) Interval histogram", fontsize=11)
    ax_hist.legend(fontsize=8, loc="upper right")
    ax_hist.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax_hist.spines[["top","right"]].set_visible(False)

    figs.append(fig_a)
    axes_list.append(ax_hist)
    if save_prefix:
        fig_a.savefig(f"{save_prefix}_A_histogram.png", dpi=150, bbox_inches="tight")

    # -- (B) Time series -------------------------------------------------------
    fig_b, ax_ts = plt.subplots(figsize=figsize, constrained_layout=True)
    fig_b.suptitle(base_title, fontsize=13, fontweight="bold")

    t_axis_s = timestamps_ms[1:] / 1000.0
    sl = slice(0, None, every_nth)
    ax_ts.plot(t_axis_s[sl], intervals[sl],
               color=color, lw=0.7, alpha=0.85, label="Interval")
    ax_ts.axhline(expected_ms, color=gap_color,   lw=1.5, ls="--", label=f"Expected {expected_ms:.2f} ms")
    ax_ts.axhline(mean_ms,     color="darkorange", lw=1.2, ls="--", alpha=0.8, label=f"Mean {mean_ms:.2f} ms")

    gap_threshold = expected_ms * 1.5
    gap_mask      = intervals > gap_threshold
    ax_ts.scatter(
        t_axis_s[gap_mask], intervals[gap_mask],
        color=gap_color, zorder=5, s=50, marker="v",
        label=f"Hard gap (>{gap_threshold:.1f} ms)"
    )

    for g in stats["gaps"]:
        ax_ts.annotate(
            f"  {g['interval_ms']:.1f} ms\n  (-{g['dropped']} sample)",
            xy=(g["timestamp_ms"] / 1000.0, g["interval_ms"]),
            fontsize=7, color=gap_color,
            xytext=(6, 4), textcoords="offset points",
        )

    p95 = np.percentile(intervals, 95)
    ax_ts.set_ylim(bottom=max(0, intervals.min() - 1),
                   top=max(intervals.max() * 1.05, p95 * 1.3))
    ax_ts.set_xlabel("Time (s)", fontsize=10)
    ax_ts.set_ylabel("Interval (ms)", fontsize=10)
    ax_ts.set_title("(B) Interval over time", fontsize=11)
    ax_ts.legend(fontsize=8, loc="upper right")
    ax_ts.grid(alpha=0.25, linewidth=0.5)
    ax_ts.spines[["top","right"]].set_visible(False)

    figs.append(fig_b)
    axes_list.append(ax_ts)
    if save_prefix:
        fig_b.savefig(f"{save_prefix}_B_interval_over_time.png", dpi=150, bbox_inches="tight")

    # -- (C) SNR loss vs frequency ---------------------------------------------
    fig_c, ax_snr = plt.subplots(figsize=figsize, constrained_layout=True)
    fig_c.suptitle(base_title, fontsize=13, fontweight="bold")

    freqs    = np.linspace(0.1, nyquist, 500)
    snr_vals = np.array([snr_loss_db(f, std_ms) for f in freqs])

    ax_snr.plot(freqs, snr_vals, color=color, lw=2)
    ax_snr.axhline(-10, color="darkorange", lw=1.2, ls="--", alpha=0.8, label="-10 dB")
    ax_snr.axhline(-20, color=gap_color,    lw=1.2, ls="--", alpha=0.8, label="-20 dB")
    ax_snr.fill_between(freqs, snr_vals, -10,
                         where=(snr_vals >= -10),
                         color=color, alpha=0.08, label="<10 dB loss (safe)")
    ax_snr.fill_between(freqs, snr_vals, -20,
                         where=(snr_vals < -10) & (snr_vals >= -20),
                         color="darkorange", alpha=0.08, label="10-20 dB (caution)")
    ax_snr.fill_between(freqs, snr_vals, snr_vals.min(),
                         where=(snr_vals < -20),
                         color=gap_color, alpha=0.08, label=">20 dB (severe)")

    ax_snr.set_xlabel("Frequency (Hz)", fontsize=10)
    ax_snr.set_ylabel("SNR loss (dB)", fontsize=10)
    ax_snr.set_title("(C) Jitter-induced SNR loss", fontsize=11)
    ax_snr.legend(fontsize=8, loc="lower left")
    ax_snr.grid(alpha=0.25, linewidth=0.5)
    ax_snr.spines[["top","right"]].set_visible(False)
    ax_snr.set_xlim(0, nyquist)

    figs.append(fig_c)
    axes_list.append(ax_snr)
    if save_prefix:
        fig_c.savefig(f"{save_prefix}_C_snr_loss.png", dpi=150, bbox_inches="tight")

    # -- (D) Summary table -----------------------------------------------------
    fig_d, ax_tbl = plt.subplots(figsize=(7, 6), constrained_layout=True)
    fig_d.suptitle(base_title, fontsize=13, fontweight="bold")

    ax_tbl.axis("off")
    rows = [
        ["Nominal rate",       f"{nominal_fs:.1f} Hz"],
        ["Effective rate",     f"{stats['effective_fs']:.2f} Hz"],
        ["Expected interval",  f"{expected_ms:.3f} ms"],
        ["Mean interval",      f"{mean_ms:.4f} ms"],
        ["Median interval",    f"{stats['median_ms']:.4f} ms"],
        ["Jitter (sigma)",     f"{std_ms:.4f} ms"],
        ["Min interval",       f"{stats['min_ms']:.4f} ms"],
        ["Max interval",       f"{stats['max_ms']:.4f} ms"],
      #   ["Systematic bias",    f"{stats['bias_ms']:+.4f} ms ({stats['bias_pct']:+.2f}%)"],
      #   ["FFT freq-axis error",f"{stats['freq_axis_error_pct']:.2f}%"],
        ["Duration",           f"{stats['duration_s']:.3f} s"],
        ["Samples received",   f"{stats['n_samples']}"],
        ["Missing (total)",    f"{stats['n_missing']:.1f} ({stats['missing_pct']:.2f}%)"],
        ["Hard gaps",          f"{len(stats['gaps'])}"],
    ]
    col_labels = ["Metric", "Value"]
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.55)

    for col in range(2):
        tbl[0, col].set_facecolor("#2c3e50")
        tbl[0, col].set_text_props(color="white", fontweight="bold")

    for row in range(1, len(rows) + 1):
        bg = "#f7f9fc" if row % 2 == 0 else "white"
        for col in range(2):
            tbl[row, col].set_facecolor(bg)
            tbl[row, col].set_edgecolor("#dddddd")

    ax_tbl.set_title("(D) Summary statistics", fontsize=11, pad=12)

    figs.append(fig_d)
    axes_list.append(ax_tbl)
    if save_prefix:
        fig_d.savefig(f"{save_prefix}_D_summary_table.png", dpi=150, bbox_inches="tight")

    return figs, axes_list, stats


csi_file_name = "Measurement_readings/Openwifi/csi_info_25_5_ID(4)_FREQ(50_Hz).mat"
freq = 10
if __name__ == "__main__":
    # Get the channel information from the log file
    csi_logs = sio.loadmat(csi_file_name)
    channel_csi = csi_logs["csi"]       # (1200, 56)
    timestamps = csi_logs["timestamp"].flatten()  # flatten from (1, 1200) to (1200,)

    # ─── REMOVE FIRST FEW SAMPLES HERE ─────────────────────────────────
    skip_samples = 0  # Change this number to skip more or fewer samples
    timestamps = timestamps[skip_samples:]
    channel_csi = channel_csi[skip_samples:, :]
    # ───────────────────────────────────────────────────────────────────

    channel_csi_timesample = channel_csi.T        # (56, 1200)



    print(channel_csi_timesample.shape)

    threshold = 300
    amp_mean = np.mean(np.abs(channel_csi_timesample), axis=0)
    print(amp_mean)

    # Find packets below threshold
    low_mask = amp_mean < threshold
    low_indices = np.where(low_mask)[0]

    threshold = 100
    amp_mean = np.mean(np.abs(channel_csi_timesample), axis=0)
    print(amp_mean)
    mask = amp_mean >= threshold
    # print(mask)
    csi_clean = channel_csi_timesample[:,mask]
    timestamp_clean = timestamps[mask]
    # Print all timestamps in ms
    # Convert timestamps from microseconds to milliseconds
    # Convert timestamps to milliseconds, first packet at 0
    timestamps_ms = (timestamp_clean - timestamp_clean[0]) / 1e3

    with open(f"{csi_file_name}_csv.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "raw timestamp","timestamp_ms"])
        for i, ts in enumerate(timestamps_ms):
            writer.writerow([i, f"{timestamps[i]:.3f}",f"{ts:.3f}"])

    print(f"Saved {len(timestamps_ms)} timestamps to timestamps.csv")

    # figs, axes, stats = plot_timing_analysis(
    #     timestamps_ms,
    #     nominal_fs=freq,
    #     label=f"{csi_file_name} - {freq} Hz",
    #     save_prefix=csi_file_name,
    # )
    # plt.show()


    # print(f"Packets below threshold ({threshold}): {low_mask.sum()} / {len(amp_mean)}")
    # for idx in low_indices:
    #     print(f"  packet idx={idx}  timestamp={timestamps[idx]}  mean_amp={amp_mean[idx]:.2f}")