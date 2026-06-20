import numpy as np
import matplotlib.pyplot as plt

def plot_constellation(iq_data, title="Constellation Diagram"):
    """
    Plot a constellation diagram from complex IQ data.
    
    Parameters
    ----------
    iq_data : array-like of complex values
        e.g. numpy array of complex64/complex128
    title : str
        Plot title
    """
    i = np.real(iq_data)
    q = np.imag(iq_data)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(i, q, s=2, alpha=0.5)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.axhline(0, color='grey', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_iq_pca(iq_data, pca_info, title="Constellation + PCA"):
    """
    Plot constellation diagram with PCA eigenvectors overlaid.

    Parameters
    ----------
    iq_data : array-like of complex values
    pca_info : dict from pca_iq_projection
    """
    X = pca_info['centered']
    pc1 = pca_info['pc1']
    pc2 = pca_info['pc2']
    ev = pca_info['eigenvalues']

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X[:, 0], X[:, 1], s=2, alpha=0.3)

    scale1 = 2 * np.sqrt(ev[0])
    scale2 = 2 * np.sqrt(ev[1])
    ax.annotate('', xy=pc1 * scale1, xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
    # ax.annotate('', xy=pc2 * scale2, xytext=(0, 0),
                # arrowprops=dict(arrowstyle='->', color='orange', lw=2))

    ax.set_xlabel("I (centered)")
    ax.set_ylabel("Q (centered)")
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.axhline(0, color='grey', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(["IQ", "PC1", "PC2"], loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.show()

def plot_iq_analysis(iq_data, time_signal, duration, titles=None, suptitle="IQ Analysis"):
    """
    Plot constellation, magnitude, phase, and a time-domain signal.

    Parameters
    ----------
    iq_data : array-like of complex values
        Used for constellation, magnitude, and phase plots
    time_signal : array-like
        Additional signal to plot over time
    duration : float
        Total time duration in seconds (shared by mag, phase, and time_signal)
    titles : list of 4 str, optional
        Titles for [constellation, magnitude, phase, time_signal]
    suptitle : str
        Overall figure title
    """
    if titles is None:
        titles = ["Constellation", "Magnitude", "Phase", "PCA Projection"]

    mag = np.abs(iq_data)
    phase = np.angle(iq_data)
    t_iq = np.linspace(0, duration, len(iq_data), endpoint=False)
    t_sig = np.linspace(0, duration, len(time_signal), endpoint=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(suptitle, fontsize=14)

    # Top-left: constellation
    ax = axes[0, 0]
    ax.scatter(np.real(iq_data), np.imag(iq_data), s=2, alpha=0.5)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_title(titles[0])
    ax.set_aspect('equal')
    ax.axhline(0, color='grey', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.5)
    ax.grid(True, alpha=0.3)

    # Top-right: magnitude
    ax = axes[0, 1]
    ax.plot(t_iq, mag, linewidth=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Magnitude")
    ax.set_title(titles[1])
    ax.grid(True, alpha=0.3)

    # Bottom-left: phase
    ax = axes[1, 0]
    ax.plot(t_iq, phase, linewidth=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Phase (rad)")
    ax.set_title(titles[2])
    ax.grid(True, alpha=0.3)

    # Bottom-right: additional signal
    ax = axes[1, 1]
    ax.plot(t_sig, time_signal, linewidth=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(titles[3])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def plot_base_bpm_acc_vs_distance(nrmse_results):
    distances = []
    nrmse_vals = []
    
    for report in nrmse_results:
        distances.append(report["distance"])
        # The first element [0] is always the base frequency (e.g., 50Hz)
        nrmse_vals.append(report["nrmse_results"][0]["acc_bpm"])
        
    # Sort by distance so the line plot connects chronologically
    sorted_pairs = sorted(zip(distances, nrmse_vals))
    distances, nrmse_vals = zip(*sorted_pairs)

    plt.figure(figsize=(8, 5))
    plt.plot(distances, nrmse_vals, marker='o', linestyle='-', linewidth=2, color='tab:blue')
    plt.xlabel('Distance')
    plt.ylabel('Accuracy (With GT BPM)')
    plt.title('Accuracy of Estamation at Different Distances with 50hz sampling')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plot_bpm_acc_vs_sampling_rate(nrmse_results):
    plt.figure(figsize=(10, 6))
    
    for report in nrmse_results:
        dist = report["distance"]
        
        # Extract frequencies and values for this specific distance
        frequencies = [item["sampling_rate"] for item in report["nrmse_results"]]
        nrmse_vals = [item["acc_bpm"] for item in report["nrmse_results"]]
        
        # Sort by frequency so the lines plot cleanly from left to right
        sorted_pairs = sorted(zip(frequencies, nrmse_vals))
        frequencies, acc_bpm = zip(*sorted_pairs)
        
        plt.plot(frequencies, acc_bpm, marker='x', linestyle='--', label=f'Distance: {dist}')
        
    plt.xlabel('Sampling Rate (Hz)')
    plt.ylabel('Breathing Rate Accuracy Value')
    plt.title('Impact of Downsampling Rate on breathing Rate estimation')
    plt.gca().invert_xaxis()  # Optional: mirrors your loop direction (50Hz -> 5Hz)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()


def plot_base_nrmse_vs_distance(nrmse_results):
    distances = []
    nrmse_vals = []
    
    for report in nrmse_results:
        distances.append(report["distance"])
        # The first element [0] is always the base frequency (e.g., 50Hz)
        nrmse_vals.append(report["nrmse_results"][0]["nrmse_value"])
        
    # Sort by distance so the line plot connects chronologically
    sorted_pairs = sorted(zip(distances, nrmse_vals))
    distances, nrmse_vals = zip(*sorted_pairs)

    plt.figure(figsize=(8, 5))
    plt.plot(distances, nrmse_vals, marker='o', linestyle='-', linewidth=2, color='tab:blue')
    plt.xlabel('Distance')
    plt.ylabel('NRMSE (Base Frequency)')
    plt.title('Base Frequency NRMSE across Different Distances')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plot_nrmse_vs_sampling_rate(nrmse_results):
    plt.figure(figsize=(10, 6))
    
    for report in nrmse_results:
        dist = report["distance"]
        
        # Extract frequencies and values for this specific distance
        frequencies = [item["sampling_rate"] for item in report["nrmse_results"]]
        nrmse_vals = [item["nrmse_value"] for item in report["nrmse_results"]]
        
        # Sort by frequency so the lines plot cleanly from left to right
        sorted_pairs = sorted(zip(frequencies, nrmse_vals))
        frequencies, nrmse_vals = zip(*sorted_pairs)
        
        plt.plot(frequencies, nrmse_vals, marker='x', linestyle='--', label=f'Distance: {dist}')
        
    plt.xlabel('Sampling Rate (Hz)')
    plt.ylabel('NRMSE Value')
    plt.title('Impact of Downsampling Rate on NRMSE performance')
    plt.gca().invert_xaxis()  # Optional: mirrors your loop direction (50Hz -> 5Hz)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

def plot_pca_downsampling_analysis(eval_results, freq_step_size=5):
    """
    Plots the impact of downsampling on PCA projection metrics across different distances.
    
    Parameters:
    - eval_results: The list of dictionaries returned by perform_analysis()
    - freq_step_size: The step size used during downsampling (default is 5 Hz)
    """
    # Dictionaries to aggregate metrics: distance -> {sampling_rate -> [list of values]}
    nrmse_data = defaultdict(lambda: defaultdict(list))
    pearson_data = defaultdict(lambda: defaultdict(list))
    accuracy_data = defaultdict(lambda: defaultdict(list))
    
    # Step 1: Parse and reconstruct the true frequencies
    for report in eval_results:
        distance = report["distance"]
        results = report["results"]
        if not results:
            continue
            
        base_freq = results[0]["sampling_rate"]
        
        for i, res in enumerate(results):
            # Correcting the sampling rate logging bug
            if i == 0:
                true_freq = base_freq
            else:
                true_freq = int(base_freq) - (i * freq_step_size)
                
            # Store only the PCA projection metrics
            nrmse_data[distance][true_freq].append(res["nrmse_proj"])
            pearson_data[distance][true_freq].append(res["pearson_proj"])
            accuracy_data[distance][true_freq].append(res["acc_bpm_proj"])
            
    # Step 2: Set up the matplotlib figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    
    metrics_dicts = [nrmse_data, pearson_data, accuracy_data]
    y_labels = ['NRMSE', 'Pearson Correlation', 'Breathing Accuracy (%)']
    titles = [
        'PCA Projection NRMSE vs. Sampling Rate',
        'PCA Projection Pearson Correlation vs. Sampling Rate',
        'PCA Projection Breathing Accuracy vs. Sampling Rate'
    ]
    
    # Sort distances to keep colors and legends consistently ordered
    sorted_distances = sorted(nrmse_data.keys())
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']
    
    # Step 3: Plot each metric
    for idx, ax in enumerate(axes):
        current_metric_dict = metrics_dicts[idx]
        
        for d_idx, dist in enumerate(sorted_distances):
            sampling_rate_dict = current_metric_dict[dist]
            # Sort sampling rates from lowest to highest for chronological line drawing
            sorted_rates = sorted(sampling_rate_dict.keys())
            
            # Compute the mean value for each sampling rate across duplicate distance entries
            mean_values = [np.mean(sampling_rate_dict[sr]) for sr in sorted_rates]
            
            # Assign a distinct marker to each distance line
            marker_style = markers[d_idx % len(markers)]
            ax.plot(
                sorted_rates, 
                mean_values, 
                marker=marker_style, 
                linewidth=2, 
                markersize=6,
                label=f'{dist} cm'
            )
            
        # Standardize aesthetics across subplots
        ax.set_title(titles[idx], fontsize=12, pad=12, fontweight='bold')
        ax.set_xlabel('Sampling Rate ($Hz$)', fontsize=11)
        ax.set_ylabel(y_labels[idx], fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(title='Distance', loc='best', frameon=True, shadow=False)
        
        # Reverse X-axis to visually show degradation from left (High Freq) to right (Low Freq)
        ax.set_xlim(max(sorted_rates) + 5, min(sorted_rates) - 5)

    plt.tight_layout()
    
    # Save the high-resolution visualization directly to disk
    output_filename = 'pca_downsampling_impact_analysis.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"[Success] Plot generated and saved as '{output_filename}'")

# Usage Example:
# results = perform_analysis()
# plot_pca_downsampling_analysis(results, freq_step_size=5)

def plot_packet_drops(timestamps, drop_report, sample_distance, time_unit="ms", figsize=(14, 5)):
    """
    Visualises the timestamp series and annotates every drop event produced by
    locate_packet_drops().

    Parameters
    ----------
    timestamps : array-like
        The original 1D timestamp array passed to locate_packet_drops().
    drop_report : dict
        The dict returned by locate_packet_drops().
    time_unit : str, default "s"
        Label for the horizontal axis (e.g. "s", "ms", "us").
    figsize : tuple, default (14, 5)

    Returns
    -------
    fig, ax  — the Matplotlib figure and axes objects for further customisation.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    ts          = np.asarray(timestamps).flatten()
    drop_events = drop_report["drop_events"]
    nom         = drop_report["nominal_interval"] / 1000

    fig, ax = plt.subplots(figsize=figsize)

    # ── 1. Received packets ──────────────────────────────────────
    ax.scatter(ts, np.zeros_like(ts),
               s=18, color="#2196F3", zorder=3,
               label="Received packet")

    # ── 2. Annotate each drop window ────────────────────────────
    for event in drop_events:
        t0, t1   = event["time_start"], event["time_end"]
        n_drop   = event["packets_dropped"]
        mid      = (t0 + t1) / 2
        gap_w    = t1 - t0

        # Shaded gap region
        ax.axvspan(t0, t1, alpha=0.18, color="#F44336", zorder=1)

        # Inferred missing packet positions (evenly spaced inside gap)
        expected_times = np.linspace(t0 + nom, t1 - nom, n_drop) if n_drop > 0 else []
        if len(expected_times):
            ax.scatter(expected_times, np.zeros(len(expected_times)),
                       s=50, marker="x", color="#F44336",
                       linewidths=1.8, zorder=4,
                       label="Dropped packet (est.)" if event is drop_events[0] else "")

        # Count badge above the gap
        ax.annotate(
            f"−{n_drop}",
            xy=(mid, 0), xytext=(mid, 0.55),
            fontsize=9, fontweight="bold", color="#B71C1C",
            ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-", color="#B71C1C",
                            lw=1.0, linestyle="dashed"),
        )

    # ── 3. Axes & labels ────────────────────────────────────────
    ax.set_xlabel(f"Time ({time_unit})", fontsize=11)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 1.2)
    ax.set_title(
        f"Packet Drop Analysis for Data collected at {sample_distance}cm  |  nominal interval = {nom:.4f} {time_unit}  |  "
        f"{sum(e['packets_dropped'] for e in drop_events)} dropped",
        fontsize=11,
    )

    # ── 4. Legend (de-duplicated) ────────────────────────────────
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(),
              loc="upper right", framealpha=0.85, fontsize=9)

    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    plt.show()

    return fig, ax