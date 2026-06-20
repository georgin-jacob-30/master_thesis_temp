"""
Breathing Pattern Estimation - Evaluation Plotting Module

Each function is self-contained and can be called independently.
Pass in the list of report dicts as returned by your evaluation pipeline.

Usage:
    from eval_plots import plot_pearson, plot_nrmse, plot_accuracy, plot_all
    plot_pearson(reports, save_path="pearson.pdf")
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from collections import defaultdict
import matplotlib.ticker as ticker
# =============================================================================
# Global style configuration — publication-ready
# =============================================================================

# STYLE = {
#     "font.family": "serif",
#     "text.usetex": True,
#     "font.size": 10,
#     "axes.labelsize": 11,
#     "axes.titlesize": 12,
#     "xtick.labelsize": 9,
#     "ytick.labelsize": 9,
#     "legend.fontsize": 9,
#     "figure.dpi": 300,
#     "savefig.dpi": 300,
#     "savefig.bbox": "tight",
#     "savefig.pad_inches": 0.05,
#     "axes.linewidth": 0.8,
#     "xtick.major.width": 0.6,
#     "ytick.major.width": 0.6,
#     "grid.linewidth": 0.4,
#     "lines.linewidth": 1.4,
#     "lines.markersize": 5,
# }


# STYLE = {
#     "font.family": "serif",
#     "text.usetex": True,
#     "font.size": 20,
#     "axes.labelsize": 15,
#     "axes.titlesize": 20,
#     "xtick.labelsize":12,
#     "ytick.labelsize": 12,
#     "legend.fontsize": 12,
#     "figure.dpi": 300,
#     "savefig.dpi": 300,
#     "savefig.bbox": "tight",
#     "savefig.pad_inches": 0.05,
#     "axes.linewidth": 0.8,
#     "xtick.major.width": 0.6,
#     "ytick.major.width": 0.6,
#     "grid.linewidth": 0.4,
#     "lines.linewidth": 1.4,
#     "lines.markersize": 5,
# }

STYLE = {
    "font.family": "serif",
    "text.usetex": True,
    
    # Increase the base font sizes drastically
    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    
    # Make ticks and legends large enough to read easily
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 14,
    
    # Saving & Quality
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    
    # Line weights adjusted for crispness at larger text sizes
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "grid.linewidth": 0.5,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,

    "legend.fontsize": 14,       # Makes the legend text larger
}
METHOD_CONFIG = {
    "proj":  {"color": "#2166ac", "marker": "o", "label": "Projection"},
    "mag":   {"color": "#b2182b", "marker": "s", "label": "Magnitude"},
    "phase": {"color": "#1b7837", "marker": "^", "label": "Phase"},
}

METHODS = ["proj", "mag", "phase"]


def _apply_style():
    """Apply publication-ready matplotlib style."""
    matplotlib.rcParams.update(STYLE)

GT_COLOR  = "#2166ac"
EST_COLOR = "#e8a317"

def _extract_mean_per_distance(reports):
    """
    Group reports by distance and compute the mean of all metrics.

    Parameters
    ----------
    reports : list[dict]
        Each dict has 'distance', 'sample_id', and 'results' (the nrmse_data dict).

    Returns
    -------
    dict : {distance: mean_results_dict} with averaged values per distance.
    """
    grouped = defaultdict(list)
    for r in reports:
        res = r["results"]
        # results is a list: first element is the full-rate evaluation,
        # remaining elements (if any) are downsampled test results — skip those.
        if isinstance(res, list):
            res = res[0]
        grouped[r["distance"]].append(res)

    mean_results = {}
    for dist in sorted(grouped.keys()):
        samples = grouped[dist]
        keys = samples[0].keys()
        mean_results[dist] = {
            k: np.mean([s[k] for s in samples]) for k in keys
        }

    return mean_results


def _extract_mean_per_distance_for_method(reports, method, metric_type):
    """
    Extract mean value per distance for a specific method and metric.

    When multiple samples exist at the same distance, their values
    are averaged into a single point.

    Parameters
    ----------
    method : str
        One of 'proj', 'mag', 'phase'.
    metric_type : str
        One of 'pearson', 'nrmse', 'acc_bpm'.

    Returns
    -------
    distances : np.ndarray
    values : np.ndarray
    """
    key = f"{metric_type}_{method}"
    mean = _extract_mean_per_distance(reports)
    distances = np.array(sorted(mean.keys()))
    values = np.array([mean[d][key] for d in distances])
    return distances, values


def _setup_figure(figsize=(4.5, 3.2)):
    """Create a figure with publication-ready settings."""
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlabel(r"\textbf{Distance (cm)}")
    return fig, ax


# =============================================================================
# Individual plot functions
# =============================================================================

def plot_pearson(reports, save_path=None, figsize=(4.5, 3.2)):
    """
    Plot Pearson correlation vs distance for all three methods.
    Values are averaged when multiple samples exist at the same distance.
    """
    fig, ax = _setup_figure(figsize)

    for m in METHODS:
        cfg = METHOD_CONFIG[m]
        dists, vals = _extract_mean_per_distance_for_method(reports, m, "pearson")
        ax.plot(dists, vals,
                color=cfg["color"], marker=cfg["marker"],
                label=cfg["label"], markerfacecolor="white",
                markeredgecolor=cfg["color"], markeredgewidth=2.2)

    ax.set_ylabel(r"\textbf{Pearson Correlation ($r$)}")
    ax.set_title(r"\textbf{Pearson Correlation vs.\ Distance}")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")
    ax.set_ylim(bottom=None, top=1.05)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def plot_nrmse(reports, save_path=None, figsize=(4.5, 3.2)):
    """
    Plot NRMSE vs distance for all three methods.
    Values are averaged when multiple samples exist at the same distance.
    """
    fig, ax = _setup_figure(figsize)

    for m in METHODS:
        cfg = METHOD_CONFIG[m]
        dists, vals = _extract_mean_per_distance_for_method(reports, m, "nrmse")
        ax.plot(dists, vals,
                color=cfg["color"], marker=cfg["marker"],
                label=cfg["label"], markerfacecolor="white",
                markeredgecolor=cfg["color"], markeredgewidth=2.2)

    ax.set_ylabel(r"\textbf{NRMSE}")
    ax.set_title(r"\textbf{NRMSE vs.\ Distance}")
    ax.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="0.7")
    ax.set_ylim(bottom=0)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def plot_accuracy(reports, save_path=None, figsize=(4.5, 3.2)):
    """
    Plot Breathing Accuracy (BPM) vs distance for all three methods.
    Values are averaged when multiple samples exist at the same distance.
    """
    fig, ax = _setup_figure(figsize)

    for m in METHODS:
        cfg = METHOD_CONFIG[m]
        dists, vals = _extract_mean_per_distance_for_method(reports, m, "acc_bpm")
        ax.plot(dists, vals,
                color=cfg["color"], marker=cfg["marker"],
                label=cfg["label"], markerfacecolor="white",
                markeredgecolor=cfg["color"], markeredgewidth=1.2)

    ax.set_ylabel(r"Breathing Accuracy (\%)")
    ax.set_title(r"Breathing Rate Accuracy vs.\ Distance")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def plot_nrmse_bar(reports, save_path=None, figsize=(5.5, 3.2)):
    """
    Grouped bar chart of NRMSE per distance for all methods.
    Values are averaged when multiple samples exist at the same distance.
    """
    fig, ax = _setup_figure(figsize)
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")

    data = {}
    for m in METHODS:
        dists, vals = _extract_mean_per_distance_for_method(reports, m, "nrmse")
        data[m] = (dists, vals)

    distances = data["proj"][0]
    n = len(distances)
    x = np.arange(n)
    width = 0.25

    for i, m in enumerate(METHODS):
        cfg = METHOD_CONFIG[m]
        ax.bar(x + i * width, data[m][1], width,
               color=cfg["color"], alpha=0.85, label=cfg["label"],
               edgecolor="white", linewidth=0.4)

    ax.set_xticks(x + width)
    ax.set_xticklabels([f"{int(d)}" for d in distances], rotation=45, ha="right")
    ax.set_xlabel(r"Distance (cm)")
    ax.set_ylabel(r"NRMSE")
    ax.set_title(r"NRMSE Comparison by Distance")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def plot_pearson_heatmap(reports, save_path=None, figsize=(5, 2.5)):
    """
    Heatmap of Pearson correlation: methods × distances.
    Values are averaged when multiple samples exist at the same distance.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    matrix = []
    for m in METHODS:
        dists, vals = _extract_mean_per_distance_for_method(reports, m, "pearson")
        matrix.append(vals)

    matrix = np.array(matrix)

    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label(r"Pearson $r$", fontsize=9)

    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([METHOD_CONFIG[m]["label"] for m in METHODS])
    ax.set_xticks(range(len(dists)))
    ax.set_xticklabels([f"{int(d)}" for d in dists], rotation=45, ha="right")
    ax.set_xlabel(r"Distance (cm)")
    ax.set_title(r"Pearson Correlation Heatmap")

    # Annotate cells
    for i in range(len(METHODS)):
        for j in range(len(dists)):
            val = matrix[i, j]
            color = "white" if val < 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def plot_nrmse_pdf(reports, save_path=None, figsize=(4.5, 3.2)):
    """
    Plot the probability density of NRMSE for each estimation method
    as a fitted Gaussian curve (like Fig. 7 in the reference paper).

    Each method's NRMSE values across all distances (mean per distance)
    are used to compute mu and sigma, then a normal PDF is drawn.
    The legend shows mu and sigma for each method.
    """
    from scipy.stats import norm

    fig, ax = _setup_figure(figsize)

    for m in METHODS:
        cfg = METHOD_CONFIG[m]
        _, vals = _extract_mean_per_distance_for_method(reports, m, "nrmse")

        mu = np.mean(vals)
        sigma = np.std(vals)

        x = np.linspace(0, max(3.0, mu + 4 * sigma), 500)
        pdf = norm.pdf(x, mu, sigma)

        ax.plot(x, pdf,
                color=cfg["color"], marker=cfg["marker"],
                markevery=len(x) // 6, markersize=6,
                markerfacecolor="white",
                markeredgecolor=cfg["color"], markeredgewidth=1.2,
                label=rf'{cfg["label"]}' + "\n"
                      rf'$\mu = {mu:.2f},\;\sigma = {sigma:.2f}$')

    ax.set_xlabel(r"NRMSE")
    ax.set_ylabel(r"Probability Density")
    ax.set_title(r"Probability Density of NRMSE")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7",
              fontsize=8, handlelength=2.5)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def plot_pearson_pdf(reports, save_path=None, figsize=(4.5, 3.2)):
    """
    Plot the probability density of Pearson correlation for each method
    as a fitted Gaussian curve. Same style as plot_nrmse_pdf.
    """
    from scipy.stats import norm

    fig, ax = _setup_figure(figsize)

    for m in METHODS:
        cfg = METHOD_CONFIG[m]
        _, vals = _extract_mean_per_distance_for_method(reports, m, "pearson")

        mu = np.mean(vals)
        sigma = np.std(vals)

        x = np.linspace(max(-0.5, mu - 4 * sigma), 1.0, 500)
        pdf = norm.pdf(x, mu, sigma)

        ax.plot(x, pdf,
                color=cfg["color"], marker=cfg["marker"],
                markevery=len(x) // 6, markersize=6,
                markerfacecolor="white",
                markeredgecolor=cfg["color"], markeredgewidth=1.2,
                label=rf'{cfg["label"]}' + "\n"
                      rf'$\mu = {mu:.2f},\;\sigma = {sigma:.2f}$')

    ax.set_xlabel(r"Pearson Correlation ($r$)")
    ax.set_ylabel(r"Probability Density")
    ax.set_title(r"Probability Density of Pearson Correlation")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7",
              fontsize=8, handlelength=2.5)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.show()
    return fig, ax


def export_csv(reports, save_path="evaluation_results.csv"):
    """
    Export all evaluation results to a CSV file.

    Columns: distance, sample_id, nrmse_proj, nrmse_mag, nrmse_phase,
             pearson_proj, pearson_mag, pearson_phase,
             acc_bpm_proj, acc_bpm_mag, acc_bpm_phase, sampling_rate

    Parameters
    ----------
    reports : list[dict]
        Each dict has 'distance', 'sample_id', and 'results'.
    save_path : str
        Output CSV file path.
    """
    import csv

    fields = [
        "distance", "sample_id", "sampling_rate",
        "nrmse_proj", "nrmse_mag", "nrmse_phase",
        "pearson_proj", "pearson_mag", "pearson_phase",
        "acc_bpm_proj", "acc_bpm_mag", "acc_bpm_phase",
    ]

    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for r in reports:
            res = r["results"]
            if isinstance(res, list):
                res = res[0]

            row = {
                "distance": r["distance"],
                "sample_id": r["sample_id"],
            }
            row.update({k: res.get(k, "") for k in fields[2:]})
            writer.writerow(row)

    print(f"Saved: {save_path}")


def plot_all(reports, save_dir=None):
    """
    Generate all plots. If save_dir is provided, saves PDFs there.

    Parameters
    ----------
    reports : list[dict]
    save_dir : str or None
        Directory to save plots. Files saved as .pdf for publication.
    """
    import os

    def path(name):
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            return os.path.join(save_dir, name)
        return None

    plot_pearson(reports, save_path=path("pearson_vs_distance.pdf"))
    plot_nrmse(reports, save_path=path("nrmse_vs_distance.pdf"))
    plot_accuracy(reports, save_path=path("accuracy_vs_distance.pdf"))
    plot_nrmse_bar(reports, save_path=path("nrmse_bar_comparison.pdf"))
    plot_pearson_heatmap(reports, save_path=path("pearson_heatmap.pdf"))
    plot_nrmse_pdf(reports, save_path=path("nrmse_pdf.pdf"))
    plot_pearson_pdf(reports, save_path=path("pearson_pdf.pdf"))


# =============================================================================
# Example usage / standalone test
# =============================================================================

if __name__ == "__main__":
    # Example: build reports list from your evaluation pipeline
    # reports = [
    #     {
    #         "distance": 30,
    #         "sample_id": 4,
    #         "results": {
    #             "sampling_rate": 49.18,
    #             "nrmse_proj": 0.3783, "nrmse_mag": 1.3564, "nrmse_phase": 0.2082,
    #             "pearson_proj": 0.9836, "pearson_mag": 0.8456, "pearson_phase": 0.9844,
    #             "acc_bpm_proj": 99.9117, "acc_bpm_mag": 99.9117, "acc_bpm_phase": 99.9117,
    #         }
    #     },
    #     ...
    # ]
    #
    # plot_all(reports, save_dir="figures/")
    # -- or individually --
    # plot_pearson(reports, save_path="pearson.pdf")

    print("Import this module and call plot functions with your reports list.")
    print("Example: plot_all(reports, save_dir='figures/')")

def plot_signal_comparison(panels, save_path=None, ylims=None,
                           figsize=(10, 7), suptitle=None):
    """
    Plot a 2x2 grid comparing GT vs Estimated signals.
 
    Parameters
    ----------
    panels : list of 6-tuples
        Each entry: (time, gt_signal, estimated_signal, nrmse, pearson, title).
        ``title`` is a per-panel heading, e.g. "Observation at 30 cm".
        Must contain exactly 4 entries.
    save_path : str, optional
        File path to save the figure (e.g. 'comparison.pdf').
    ylims : list of tuples, optional
        Per-panel y-axis limits.  If None, matplotlib auto-scales.
    figsize : tuple, optional
        Figure size in inches.
    suptitle : str, optional
        Overall figure title.
    """
    assert len(panels) == 4, "Provide exactly 4 panels."
    _apply_style()
 
    fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()
 
    for idx, (t, gt, est, nrmse, pearson, title) in enumerate(panels):
        ax = axes[idx]
 
        ax.set_title(f"Observation at {title}cm")
 
        ax.plot(t, gt,  color=GT_COLOR,  linewidth=1.4, label="GT")
        ax.plot(t, est, color=EST_COLOR, linewidth=1.4, label="Estimated")
 
        ax.set_xlabel(r"Time (s)")
        ax.set_ylabel(r"Normalized Amplitude")
        ax.set_xlim(t[0], t[-1])
 
        if ylims and idx < len(ylims):
            ax.set_ylim(ylims[idx])
 
        # Annotation block — NRMSE + Pearson
        ax.text(
            0.5, 0.06,
            rf"NRMSE $= {nrmse:.3f}$,\quad $r = {pearson:.3f}$",
            transform=ax.transAxes, fontsize=10,
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="0.7", alpha=0.85),
        )
 
        ax.legend(loc="upper right", frameon=True, fancybox=False,
                  edgecolor="0.7")
        ax.grid(True, alpha=0.3, linestyle="--")
 
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
 
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
 
    plt.show()
    return fig, axes
 
def plot_cir_distribution(amp_cir, timestamps=None, cutoff_threshold=100.0,
                          save_path=None, figsize=(12, 6)):
    """
    Histogram of CIR amplitudes with corrupted/valid split and inset zoom.

    Parameters
    ----------
    amp_cir : np.ndarray
        Array of CIR amplitude values per packet.
    timestamps : np.ndarray, optional
        Packet timestamps; if provided, corrupted packets are printed to stdout.
    cutoff_threshold : float
        Amplitude below which a packet is considered corrupted.
    save_path : str, optional
        File path to save the figure.
    figsize : tuple
        Figure size in inches.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    low_indices : np.ndarray
        Indices of packets below the threshold.
    """
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

    _apply_style()

    low_mask = amp_cir < cutoff_threshold
    low_indices = np.where(low_mask)[0]
    corrupted_packets = amp_cir[low_mask]
    valid_packets = amp_cir[~low_mask]

    if timestamps is not None:
        print("Packets with low amplitude:")
        for idx in low_indices:
            print(f"  packet idx={idx}  timestamp={timestamps[idx]}  "
                  f"cir_amp={amp_cir[idx]:.2f}")

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    bins = np.linspace(0, np.max(amp_cir), 60)

    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"$\\textbf{{{int(x)}}}$"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, pos: f"$\\textbf{{{int(y)}}}$"))

    ax.hist(corrupted_packets, bins=bins, color="tab:red", edgecolor="black",
            alpha=0.8, label=r"\textbf{Corrupted Packets}")
    ax.hist(valid_packets, bins=bins, color="tab:blue", edgecolor="black",
            alpha=0.7, label=r"\textbf{Valid Packets}")

    ax.set_title(r"\textbf{Distribution of CIR Amplitude}")
    ax.set_xlabel(r"\textbf{CIR Amplitude}")
    ax.set_ylabel(r"\textbf{Count}")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.6, 1.0), frameon=True, fancybox=False, edgecolor="0.7")

    # ── inset zoom on corrupted region ──
    ax_inset = inset_axes(ax, width="30%", height="45%", loc="upper left",
                          bbox_to_anchor=(0.08, -0.1, 1, 1),
                          bbox_transform=ax.transAxes)

    zoom_bins = np.linspace(0, cutoff_threshold, 30)
    ax_inset.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"$\\textbf{{{int(x)}}}$"))
    ax_inset.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, pos: f"$\\textbf{{{int(y)}}}$"))
    ax_inset.hist(corrupted_packets, bins=zoom_bins,
                  color="tab:red", edgecolor="black", alpha=0.85)
    ax_inset.set_xlim(0, cutoff_threshold)
    ax_inset.set_title(r"\textbf{Zoom: Corrupted Region}", fontsize=19)
    ax_inset.set_xlabel(r"\textbf{CIR Amplitude}", fontsize=18)
    ax_inset.set_ylabel(r"\textbf{Count}", fontsize=18)
    ax_inset.tick_params(axis='both', which='major', labelsize=20)
    ax_inset.grid(True, linestyle="--", alpha=0.4)

    mark_inset(ax, ax_inset, loc1=1, loc2=3,
               fc="none", ec="grey", linewidth=1.0, linestyle="--")

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    # plt.show()
    return fig, ax, low_indices

def plot_signal_comparison(t_shifted, gt_shifted_mag, mag_est_shifted, nrmse_val_mag, mag_pearson):
    """
    Plots the Ground Truth and Magnitude Estimated signals with bold LaTeX formatting,
    large axis values, and evaluation metrics annotations.
    """
    _apply_style()
    # 1. Initialize the figure and axes
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 2. Force axis values (tick labels) to be bold via LaTeX
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"$\\textbf{{{x:g}}}$"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, pos: f"$\\textbf{{{y:g}}}$"))
    
    # 3. Plot the data with bold legend labels
    ax.plot(t_shifted, gt_shifted_mag, label=r'\textbf{GT}', linewidth=4.5)
    ax.plot(t_shifted, mag_est_shifted, label=r'\textbf{ PCA}', linewidth=4.5)
    
    # 4. Set bold titles and labels using LaTeX
    ax.set_xlabel(r'\textbf{Time (s)}')
    ax.set_ylabel(r'\textbf{Normalized}')
    ax.set_title(r'\textbf{Ground Truth and PCA Estimated Signal}')
    
    # 5. Add NRMSE and Pearson annotations (with slightly larger font)
    # ax.text(0.02, 0.05, f'\\textbf{{NRMSE = {nrmse_val_mag:.4f}}}', 
    #         transform=ax.transAxes,
    #         fontsize=14,
    #         verticalalignment='bottom',
    #         bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.5, edgecolor='0.7'))
            
    # ax.text(0.75, 0.05, f'\\textbf{{Pearson = {mag_pearson:.4f}}}', 
    #         transform=ax.transAxes,
    #         fontsize=14,
    #         verticalalignment='bottom',
    #         bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.5, edgecolor='0.7'))
    
    # 6. Configure the legend with the custom shift adjustment
    # bbox_to_anchor=(0.55, 1.0)
    ax.legend(loc="lower left", frameon=True, fancybox=False, edgecolor="0.7")
    
    # Ensure tight layout so nothing gets cut off in your PDF
    plt.tight_layout()
    plt.show()



def plot_iq_analysis(iq_data, time_signal, duration, save_path=None, titles=None, suptitle="IQ Analysis"):
    """
    Plot constellation, magnitude, phase, and a time-domain signal.
    Optimized with bold LaTeX formatting for high-quality PDF integration.
    """
    _apply_style()
    if titles is None:
        titles = ["Constellation", "Magnitude", "Phase", "PCA Projection"]

    mag = np.abs(iq_data)
    phase = np.angle(iq_data)
    t_iq = np.linspace(0, duration, len(iq_data), endpoint=False)
    t_sig = np.linspace(0, duration, len(time_signal), endpoint=False)

    # 1. Setup the 2x2 subplot matrix
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    
    # Render overall title in bold LaTeX
    fig.suptitle(r"\textbf{" + suptitle + "}", fontsize=18)

    # Reusable lambdas for crisp axis numbers formatting
    # Using :g allows matplotlib to auto-format floats/integers cleanly
    # bold_formatter = ticker.FuncFormatter(lambda val, pos: f"$\\textbf{{{val:g}}}$")

    # --- Top-left: Constellation ---
    ax = axes[0, 0]
    ax.scatter(np.real(iq_data), np.imag(iq_data), s=4, alpha=0.5) # Slight marker size increase for visibility
    ax.set_xlabel(r"In-Phase (I)")
    ax.set_ylabel(r"Quadrature (Q)")
    ax.set_title(r"\textbf{" + titles[0] + "}")
    ax.set_aspect('equal')
    ax.axhline(0, color='grey', linewidth=0.8)
    ax.axvline(0, color='grey', linewidth=0.8)
    ax.grid(True, alpha=0.3)
    # ax.xaxis.set_major_formatter(bold_formatter)
    # ax.yaxis.set_major_formatter(bold_formatter)

    # --- Top-right: Magnitude ---
    ax = axes[0, 1]
    ax.plot(t_iq, mag, linewidth=1.0) # Boosted line width slightly for PDF crispness
    ax.set_xlabel(r"Time (s)")
    ax.set_ylabel(r"Magnitude")
    ax.set_title(r"\textbf{" + titles[1] + "}")
    ax.grid(True, alpha=0.3)
    # ax.xaxis.set_major_formatter(bold_formatter)
    # ax.yaxis.set_major_formatter(bold_formatter)

    # --- Bottom-left: Phase ---
    ax = axes[1, 0]
    ax.plot(t_iq, phase, linewidth=1.0)
    ax.set_xlabel(r"Time (s)")
    ax.set_ylabel(r"Phase (rad)")
    ax.set_title(r"\textbf{" + titles[2] + "}")
    ax.grid(True, alpha=0.3)
    # ax.xaxis.set_major_formatter(bold_formatter)
    # ax.yaxis.set_major_formatter(bold_formatter)

    # --- Bottom-right: Additional Signal ---
    ax = axes[1, 1]
    ax.plot(t_sig, time_signal, linewidth=1.0)
    ax.set_xlabel(r"Time (s)")
    ax.set_ylabel(r"Amplitude")
    
    # Safety feature: Escape LaTeX underscores in string if user passes something like "PCA_Projection"
    escaped_title = titles[3].replace("_", r"\_")
    ax.set_title(r"\textbf{" + escaped_title + "}")
    
    ax.grid(True, alpha=0.3)
    # ax.xaxis.set_major_formatter(bold_formatter)
    # ax.yaxis.set_major_formatter(bold_formatter)

    # Final tight padding sweep so no labels collide with neighboring subplots
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    # plt.show()
    plt.show()


def plot_iq_and_estimation(iq_data, t_shifted, gt_shifted_mag, mag_est_shifted, nrmse_val_mag, mag_pearson, save_path=None):
    """
    Generates a 1x2 side-by-side publication plot:
    Left: IQ Constellation diagram.
    Right: Time-Series comparison between Ground Truth and Magnitude Estimated Signal.
    """
    # 1. Initialize side-by-side subplots (1 row, 2 columns)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Reusable bold formatter for LaTeX axis markings
    # bold_formatter = ticker.FuncFormatter(lambda val, pos: f"$\\textbf{{{val:g}}}$")
    
    # ===================================================================
    # Left Plot: IQ Constellation
    # ===================================================================
    ax_iq = axes[0]
    ax_iq.scatter(np.real(iq_data), np.imag(iq_data), s=3, alpha=0.6, color="#1565C0")
    
    # Formatting left panel
    ax_iq.set_xlabel(r"In-Phase (I)")
    ax_iq.set_ylabel(r"Quadrature (Q)")
    ax_iq.set_title(r"IQ Constellation")
    ax_iq.set_aspect('equal')
    ax_iq.axhline(0, color='grey', linewidth=0.8, linestyle="--", alpha=0.5)
    ax_iq.axvline(0, color='grey', linewidth=0.8, linestyle="--", alpha=0.5)
    ax_iq.grid(True, alpha=0.3, color="#E0E0E0")
    
    # ax_iq.xaxis.set_major_formatter(bold_formatter)
    # ax_iq.yaxis.set_major_formatter(bold_formatter)
# 
    # ===================================================================
    # Right Plot: Time Series Ground Truth & Estimation
    # ===================================================================
    ax_ts = axes[1]
    ax_ts.plot(t_shifted, gt_shifted_mag, label=r'GT', color="#1565C0", linewidth=1.5)
    ax_ts.plot(t_shifted, mag_est_shifted, label=r'ET\_Magnitude', color="#E65100", linewidth=1.5)
    
    # Formatting right panel
    ax_ts.set_xlabel(r'Time (s)')
    ax_ts.set_ylabel(r'Normalized')
    ax_ts.set_title(r'Ground Truth \& Magnitude Estimated Signal')
    ax_ts.grid(True, alpha=0.3, color="#E0E0E0")
    
    # ax_ts.xaxis.set_major_formatter(bold_formatter)
    # ax_ts.yaxis.set_major_formatter(bold_formatter)
    
    # Add metrics annotations inside text blocks matching your script colors
    metrics_text = f"\\textbf{{NRMSE = {nrmse_val_mag:.4f}}}\n\\textbf{{Pearson = {mag_pearson:.4f}}}"
    ax_ts.text(0.03, 0.05, metrics_text, 
               transform=ax_ts.transAxes,
               fontsize=10,
               verticalalignment='bottom',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='#FAFAFA', edgecolor='#BDBDBD', alpha=0.9))
    
    # Position legend safely near top center-right
    ax_ts.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="0.7")

    # ===================================================================
    # Layout and Save Engine
    # ===================================================================
    plt.tight_layout()
    
    if save_path:
        # High quality export matching your standard pcap script configs
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  [saved] {save_path}")
    else:
        plt.show()


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def plot_mag_phase_stacked(t_shifted, gt_shifted_mag, phase_data, 
                            line_time=None, save_path=None):
    """
    Plots a 2x1 stacked (up and down) time-series figure:
    - Top Panel: Magnitude Comparison (GT vs. ET_Mag) with a metrics box.
    - Bottom Panel: Phase Time-Series.
    - line_time: Optional float (seconds) to insert a red dashed vertical reference line across both plots.
    """
    _apply_style()
    # Create 2 rows, 1 column of plots sharing the same X-axis (Time)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Reusable bold formatter for LaTeX axis markings
    # bold_formatter = ticker.FuncFormatter(lambda val, pos: f"$\\textbf{{{val:g}}}$")
    
    # ===================================================================
    # Top Panel: Magnitude
    # ===================================================================
    ax_mag = axes[0]
    ax_mag.plot(t_shifted, gt_shifted_mag, color="#E53935", linewidth=1.2)
    # ax_mag.plot(t_shifted, mag_est_shifted, label=r'\textbf{ET\_Mag}', color="#E65100", linewidth=1.2)
    
    ax_mag.set_ylabel(r'Magnitude')
    # ax_mag.set_xlabel(r'Time (s)')
    ax_mag.set_title(r'magnitude estimated signal')
    ax_mag.grid(True, alpha=0.3, color="#E0E0E0")
    # ax_mag.yaxis.set_major_formatter(bold_formatter)
    
    # Add vertical reference line to Top Panel
    if line_time is not None:
        ax_mag.axvline(x=line_time, color="#2E7D32", linewidth=1.5, linestyle="--", alpha=0.9, zorder=1)
    
    # Metrics Shaded Textbox
    # metrics_text = f"\\textbf{{NRMSE = {nrmse_val_mag:.4f}}}\n\\textbf{{Pearson = {mag_pearson:.4f}}}"
    # ax_mag.text(0.02, 0.05, metrics_text, 
    #            transform=ax_mag.transAxes, fontsize=10, verticalalignment='bottom',
    #            bbox=dict(boxstyle='round,pad=0.5', facecolor='#FAFAFA', edgecolor='#BDBDBD', alpha=0.9))
    
    # ax_mag.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="0.7")

    # ===================================================================
    # Bottom Panel: Phase
    # ===================================================================
    ax_phase = axes[1]
    ax_phase.plot(t_shifted, phase_data, color="#E53935", linewidth=1.2)
    
    ax_phase.set_xlabel(r'Time (s)')
    ax_phase.set_ylabel(r'Phase (rad)')
    ax_phase.set_title(r'Phase estimated signal')
    ax_phase.grid(True, alpha=0.3, color="#E0E0E0")
    
    # ax_phase.xaxis.set_major_formatter(bold_formatter)
    # ax_phase.yaxis.set_major_formatter(bold_formatter)
    
    # Add vertical reference line to Bottom Panel at the exact same location
    if line_time is not None:
        ax_phase.axvline(x=line_time, color="#2E7D32", linewidth=1.5, linestyle="--", alpha=0.9, zorder=1)

    # ===================================================================
    # Finalize Layout & Save/Show
    # ===================================================================
    plt.tight_layout()
    
    plt.show()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  [saved] {save_path}")



def plot_mag_phase_proj_stacked(t_shifted, gt_shifted_mag, phase_data, proj_shit,
                            line_time=None, save_path=None):
    """
    Plots a 2x1 stacked (up and down) time-series figure:
    - Top Panel: Magnitude Comparison (GT vs. ET_Mag) with a metrics box.
    - Bottom Panel: Phase Time-Series.
    - line_time: Optional float (seconds) to insert a red dashed vertical reference line across both plots.
    """
    _apply_style()
    # Create 2 rows, 1 column of plots sharing the same X-axis (Time)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    
    # Reusable bold formatter for LaTeX axis markings
    # bold_formatter = ticker.FuncFormatter(lambda val, pos: f"$\\textbf{{{val:g}}}$")
    
    # ===================================================================
    # Top Panel: Magnitude
    # ===================================================================
    ax_mag = axes[0]
    ax_mag.plot(t_shifted, gt_shifted_mag, color="#E53935", linewidth=1.2)
    # ax_mag.plot(t_shifted, mag_est_shifted, label=r'\textbf{ET\_Mag}', color="#E65100", linewidth=1.2)
    
    ax_mag.set_ylabel(r'Magnitude')
    # ax_mag.set_xlabel(r'Time (s)')
    ax_mag.set_title(r'magnitude estimated signal')
    ax_mag.grid(True, alpha=0.3, color="#E0E0E0")
    # ax_mag.yaxis.set_major_formatter(bold_formatter)
    
    # Add vertical reference line to Top Panel
    if line_time is not None:
        ax_mag.axvline(x=line_time, color="#2E7D32", linewidth=1.5, linestyle="--", alpha=0.9, zorder=1)
    
    # Metrics Shaded Textbox
    # metrics_text = f"\\textbf{{NRMSE = {nrmse_val_mag:.4f}}}\n\\textbf{{Pearson = {mag_pearson:.4f}}}"
    # ax_mag.text(0.02, 0.05, metrics_text, 
    #            transform=ax_mag.transAxes, fontsize=10, verticalalignment='bottom',
    #            bbox=dict(boxstyle='round,pad=0.5', facecolor='#FAFAFA', edgecolor='#BDBDBD', alpha=0.9))
    
    # ax_mag.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="0.7")

    # ===================================================================
    # Bottom Panel: Phase
    # ===================================================================
    ax_phase = axes[1]
    ax_phase.plot(t_shifted, phase_data, color="#E53935", linewidth=1.2)
    
    # ax_phase.set_xlabel(r'Time (s)')
    ax_phase.set_ylabel(r'Phase (rad)')
    ax_phase.set_title(r'Phase estimated signal')
    ax_phase.grid(True, alpha=0.3, color="#E0E0E0")
    
    # ax_phase.xaxis.set_major_formatter(bold_formatter)
    # ax_phase.yaxis.set_major_formatter(bold_formatter)
    
    # Add vertical reference line to Bottom Panel at the exact same location
    if line_time is not None:
        ax_phase.axvline(x=line_time, color="#2E7D32", linewidth=1.5, linestyle="--", alpha=0.9, zorder=1)


    # ===================================================================
    # Bottom Panel: Phase
    # ===================================================================
    ax_phase = axes[2]
    ax_phase.plot(t_shifted, proj_shit, color="#E53935", linewidth=1.2)
    
    ax_phase.set_xlabel(r'Time (s)')
    ax_phase.set_ylabel(r'Projected Value')
    ax_phase.set_title(r'PCA estimated signal')
    ax_phase.grid(True, alpha=0.3, color="#E0E0E0")
    
    # ax_phase.xaxis.set_major_formatter(bold_formatter)
    # ax_phase.yaxis.set_major_formatter(bold_formatter)
    
    # Add vertical reference line to Bottom Panel at the exact same location
    if line_time is not None:
        ax_phase.axvline(x=line_time, color="#2E7D32", linewidth=1.5, linestyle="--", alpha=0.9, zorder=1)

    # ===================================================================
    # Finalize Layout & Save/Show
    # ===================================================================
    plt.tight_layout()
    
    plt.show()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  [saved] {save_path}")