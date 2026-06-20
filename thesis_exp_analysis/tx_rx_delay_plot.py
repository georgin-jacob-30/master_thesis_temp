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

def plot_tx_to_rx_delay_histogram(csv_path="timing.csv", save_path="tx_to_rx_delay_histogram.pdf", figsize=(4.5, 3.2)):
    """
    Loads timing.csv, filters for Rx rows to extract the delay from the preceding Tx packet, 
    and plots a styled publication-ready latency histogram.
    """
    # 1. Load data
    df = pd.read_csv(csv_path)
    
    # Filter for 'rx' rows where delta_ms represents (Rx_timestamp - Tx_timestamp)
    rx_delays = df[df['direction'] == 'rx']['delta_ms'].dropna()
    mean_delay = rx_delays.mean()
    
    # 2. Apply the publication-ready style parameters
    matplotlib.rcParams.update(STYLE)
    
    # 3. Setup figure layout matching your template
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, alpha=0.3, linestyle="--")
    
    # 4. Plot the histogram
    # Color #b2182b matches the "mag" style configuration in eval_plots.py
    ax.hist(
        rx_delays, 
        bins=50, 
        color="#b2182b", 
        alpha=0.85, 
        edgecolor="white", 
        linewidth=0.4,
        label="Tx-to-Rx Delay"
    )
    
    # 5. Highlight the mean value with a clear dashed visual line
    ax.axvline(
        mean_delay, 
        color="black", 
        linestyle="--", 
        linewidth=1.2, 
        label=rf"Mean: {mean_delay:.3f} ms"
    )
    
    # 6. Set labels and titles with LaTeX rendering syntax
    ax.set_xlabel(r"Tx-to-Rx Delay (ms)")
    ax.set_ylabel(r"Frequency")
    ax.set_title(r"Distribution of Tx-to-Rx Packet Latency")
    ax.legend(frameon=True, fancybox=False, edgecolor="0.7")
    
    # 7. Save vector graphics for LaTeX integration
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
        
    plt.show()
    return fig, ax

if __name__ == "__main__":
    # Generates a precise vector PDF version ready for your master thesis report
    plot_tx_to_rx_delay_histogram(csv_path="timing.csv", save_path="Figures/fig_tx_to_rx_delay_histogram.png")