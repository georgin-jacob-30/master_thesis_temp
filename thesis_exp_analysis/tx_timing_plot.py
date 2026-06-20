import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# =============================================================================
# Global style configuration — Replicated exactly from eval_plots.py
# =============================================================================
STYLE = {
    "font.family": "serif",
    "text.usetex": True,       # Uses LaTeX for matching document fonts
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.4,
    "lines.markersize": 5,
}

def plot_tx_intervals_histogram(csv_path="timing.csv", save_path="tx_intervals_histogram.pdf", figsize=(4.5, 3.2)):
    """
    Loads CSI timing data, calculates intervals between successive Tx packets, 
    and plots a styled histogram with a highlighted mean interval.
    """
    # 1. Load and process data
    df = pd.read_csv(csv_path)
    
    # Filter for 'tx' rows and calculate diffs of timestamps
    tx_df = df[df['direction'] == 'tx'].copy()
    tx_df['tx_interval_ms'] = tx_df['timestamp_ms'].diff()
    intervals = tx_df['tx_interval_ms'].dropna()
    
    # Calculate the mean interval
    mean_interval = intervals.mean()
    std_interval = intervals.std()
    
    # 2. Apply the publication style
    matplotlib.rcParams.update(STYLE)
    
    # 3. Setup figure (following your constrained_layout template)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, alpha=0.3, linestyle="--")
    
    # 4. Plot the histogram
    ax.hist(
        intervals, 
        bins=40, 
        color="#2166ac", 
        alpha=0.85, 
        edgecolor="white", 
        linewidth=0.4,
        label="Tx Intervals"
    )
    
    # 5. Highlight the mean value
    # Reuses the '#b2182b' color from your template's METHOD_CONFIG for a consistent aesthetic
    ax.axvline(
        mean_interval, 
        color="#b2182b", 
        linestyle="--", 
        linewidth=1.2, 
        label=rf"Mean: {mean_interval:.2f} ms"
    )
    
    # 6. Highlight the Standard Deviation span with a soft shaded window
    ax.axvspan(
        mean_interval - std_interval, 
        mean_interval + std_interval, 
        color="#b2182b", 
        alpha=0.15, 
        label=rf"Std Dev ($\sigma$): {std_interval:.2f} ms"
    )
    
    # 6. Set labels, titles, and legends
    ax.set_xlabel(r"Tx Interval (ms)")
    ax.set_ylabel(r"Frequency")
    ax.set_title(r"Distribution of Tx Packet Intervals")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")
    
    # 7. Save and clean up
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
        
    plt.show()
    return fig, ax

if __name__ == "__main__":
    # Generates a vector PDF ready for inclusion in your thesis
    plot_tx_intervals_histogram(csv_path="rx_jitter analysis _20_apr_001_50Hz_pcap.csv", save_path="Figures/fig_tx_intervals_histogram.png")