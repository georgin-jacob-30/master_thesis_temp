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

def plot_rx_timing_histogram(csv_path="timing.csv", save_path="rx_timing_histogram.pdf", figsize=(4.5, 3.2)):
    """
    Loads timing.csv data, filters for 'rx' packets, calculates arrival intervals, 
    and plots a styled publication-ready histogram with a highlighted mean indicator line.
    """
    # 1. Load and process data
    df = pd.read_csv(csv_path)
    
    # Filter strictly for 'rx' rows and compute sequential time deltas
    rx_df = df[df['direction'] == 'rx'].copy()
    rx_df['rx_interval_ms'] = rx_df['timestamp_ms'].diff()
    intervals = rx_df['rx_interval_ms'].dropna()
    
    # Calculate overall statistics
    mean_interval = intervals.mean()
    
    # 2. Apply the publication-ready style parameters
    matplotlib.rcParams.update(STYLE)
    
    # 3. Setup figure layout matching your template
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, alpha=0.3, linestyle="--")
    
    # 4. Plot the histogram
    # Color #1b7837 matches the "phase" style configuration in eval_plots.py for Rx differentiation
    ax.hist(
        intervals, 
        bins=40, 
        color="#1b7837", 
        alpha=0.85, 
        edgecolor="white", 
        linewidth=0.4,
        label="Rx Intervals"
    )
    
    # 5. Highlight the true mean value with your theme's red accent (#b2182b)
    ax.axvline(
        mean_interval, 
        color="#b2182b", 
        linestyle="--", 
        linewidth=1.2, 
        label=rf"Mean: {mean_interval:.2f} ms"
    )
    
    # 6. Set labels, titles, and legend properties according to thesis guidelines
    ax.set_xlabel(r"Rx Interval (ms)")
    ax.set_ylabel(r"Frequency")
    ax.set_title(r"Distribution of Rx Packet Intervals")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")
    
    # 7. Save vector graphics for LaTeX integration
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
        
    plt.show()
    return fig, ax

def plot_rx_mac_histogram(csv_path="timing.csv", save_path="rx_mac_histogram.pdf", figsize=(4.5, 3.2)):
    """
    Loads timing.csv data, filters for 'rx' packets, calculates hardware arrival 
    intervals using MAC timestamps, and plots a styled publication-ready histogram.
    """
    # 1. Load and process data
    df = pd.read_csv(csv_path)
    
    # Filter strictly for 'rx' rows
    rx_df = df[df['direction'] == 'rx'].copy()
    
    # Calculate consecutive differences using the MAC layer microsecond clock
    # and convert to milliseconds
    rx_df['mac_interval_ms'] = rx_df['mac_timestamp_us'].diff() / 1000.0
    intervals = rx_df['mac_interval_ms'].dropna()
    
    # Calculate true mean statistic
    mean_interval = intervals.mean()
    std_interval = intervals.std()
    
    # 2. Apply the thesis publication-ready style parameters
    matplotlib.rcParams.update(STYLE)
    
    # 3. Setup figure layout matching your template
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, alpha=0.3, linestyle="--")
    
    # 4. Plot the histogram
    # Color #1b7837 matches the "phase" style configuration in eval_plots.py
    ax.hist(
        intervals, 
        bins=40, 
        color="#1b7837", 
        alpha=0.85, 
        edgecolor="white", 
        linewidth=0.4,
        label="Rx MAC Intervals"
    )
    
    # 5. Highlight the true mean value with your theme's red accent (#b2182b)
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
    
    # 6. Label formatting matching LaTeX thesis criteria
    ax.set_xlabel(r"Rx MAC Interval (ms)")
    ax.set_ylabel(r"Frequency")
    ax.set_title(r"Distribution of Rx Packet MAC Intervals")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")
    
    # 7. Save vector graphics for LaTeX integration
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
        
    plt.show()
    return fig, ax


if __name__ == "__main__":
    
    plot_rx_mac_histogram(csv_path="rx_jitter analysis _20_apr_001_50Hz_pcap.csv", save_path="Figures/fig_rx_timing_histogram.png")
    # Generates a precise vector PDF version ready for your master thesis report
    # plot_rx_timing_histogram(csv_path="timing.csv", save_path="Figures/fig_rx_timing_histogram.png")