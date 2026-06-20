"""
Plotting for the simulated breathing sweep.

Works directly with the structures perform_analysis() returns:

  EVAL_RESULTS : list of
        {"distance": <cm:int>, "results": [ {"sampling_rate":..,
                                             "nrmse_proj":.., "pearson_proj":..,
                                             "acc_bpm_proj":..}, ... ]}
  PLOT_DATA    : list of [t, gt, est, nrmse, pearson, distance_cm]

Only the "proj" method is present in the simulation, but the metric plots
auto-detect whichever methods actually carry data, so the same code keeps
working if you later add "mag"/"phase".
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from collections import defaultdict

# ----------------------------------------------------------------------------- #
#  Style                                                                        #
# ----------------------------------------------------------------------------- #
# usetex=True needs a working LaTeX install; left False here so it runs anywhere.
# Flip it on in your environment if you have LaTeX.
STYLE = {
    "font.family": "serif",
    "text.usetex": False,
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
}

METHOD_CONFIG = {
    "proj":  {"color": "#2166ac", "marker": "o", "label": "Projection"},
    "mag":   {"color": "#b2182b", "marker": "s", "label": "Magnitude"},
    "phase": {"color": "#1b7837", "marker": "^", "label": "Phase"},
}
METHODS = ["proj", "mag", "phase"]


def _apply_style():
    matplotlib.rcParams.update(STYLE)


def _cm_to_m(d_cm):
    return np.asarray(d_cm, dtype=float) / 100.0


# ----------------------------------------------------------------------------- #
#  Extraction (this is the helper your file referenced but never defined)        #
# ----------------------------------------------------------------------------- #
def _extract_mean_per_distance_for_method(reports, method, metric):
    """Return (distances_cm, mean_values) for f'{metric}_{method}'.

    Averages over all result entries at the same distance (e.g. repeated
    samples or downsample steps). Missing keys are skipped, so calling this
    for a method that does not exist simply yields empty arrays.
    """
    key = f"{metric}_{method}"
    bucket = defaultdict(list)
    for rep in reports:
        d = rep["distance"]
        for res in rep.get("results", []):
            v = res.get(key, None)
            if v is not None and np.isfinite(v):
                bucket[d].append(v)
    dists = sorted(bucket)
    vals = [float(np.mean(bucket[d])) for d in dists]
    return np.array(dists, dtype=float), np.array(vals, dtype=float)


def _available_methods(reports, metric):
    return [m for m in METHODS
            if len(_extract_mean_per_distance_for_method(reports, m, metric)[0]) > 0]


# ----------------------------------------------------------------------------- #
#  Metric-vs-distance plots                                                     #
# ----------------------------------------------------------------------------- #
def _metric_vs_distance(reports, metric, ylabel, title,
                        save_path=None, figsize=(5.0, 3.4),
                        ylim=None, x_in_meters=True):
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, alpha=0.3, linestyle="--")

    methods = _available_methods(reports, metric)
    if not methods:
        raise ValueError(f"no data found for metric '{metric}'")

    for m in methods:
        cfg = METHOD_CONFIG[m]
        d_cm, vals = _extract_mean_per_distance_for_method(reports, m, metric)
        x = _cm_to_m(d_cm) if x_in_meters else d_cm
        ax.plot(x, vals, color=cfg["color"], marker=cfg["marker"],
                label=cfg["label"], markerfacecolor="white",
                markeredgecolor=cfg["color"], markeredgewidth=1.2)

    ax.set_xlabel("Distance (m)" if x_in_meters else "Distance (cm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if len(methods) > 1:
        ax.legend(frameon=True, fancybox=False, edgecolor="0.7")

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    return fig, ax


def plot_pearson_sim(reports, save_path=None, **kw):
    return _metric_vs_distance(reports, "pearson",
                               r"Pearson correlation $r$",
                               "Pearson vs. distance",
                               save_path=save_path, ylim=(None, 1.05), **kw)


def plot_nrmse_sim(reports, save_path=None, **kw):
    return _metric_vs_distance(reports, "nrmse",
                               "NRMSE", "NRMSE vs. distance",
                               save_path=save_path, ylim=(0, None), **kw)


def plot_accuracy_sim(reports, save_path=None, **kw):
    return _metric_vs_distance(reports, "acc_bpm",
                               "Breathing accuracy (%)",
                               "Breathing-rate accuracy vs. distance",
                               save_path=save_path, **kw)


# ----------------------------------------------------------------------------- #
#  Waveform deformation grid: GT vs reconstruction at every distance            #
# ----------------------------------------------------------------------------- #
def plot_waveform_grid(plot_data, save_path=None, ncols=3, x_in_meters=True):
    """One panel per distance: ground truth vs PCA reconstruction.

    plot_data entries: [t, gt, est, nrmse, pearson, distance_cm]
    This is the figure that shows the *deformation* growing with distance.
    """
    _apply_style()
    data = sorted(plot_data, key=lambda e: e[5])
    n = len(data)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.3 * nrows),
                             constrained_layout=True, squeeze=False)

    for k, entry in enumerate(data):
        t, gt, est, nrmse, pear, dist_cm = entry
        ax = axes[k // ncols][k % ncols]
        n_pts = min(len(t), len(gt), len(est))
        ax.plot(t[:n_pts], gt[:n_pts],  color="0.25", lw=1.6, label="Ground truth")
        ax.plot(t[:n_pts], est[:n_pts], color="#2166ac", lw=1.6,
                alpha=0.9, label="Reconstruction")
        dlabel = f"{dist_cm/100:.1f} m" if x_in_meters else f"{int(dist_cm)} cm"
        ax.set_title(f"{dlabel}   (r={pear:.2f}, NRMSE={nrmse:.2f})", fontsize=11)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Norm. amp.")
        ax.grid(True, alpha=0.25, linestyle="--")

    # hide unused panels
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")

    axes[0][0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Breathing reconstruction vs. ground truth across distance",
                 fontsize=14)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    return fig, axes


# ----------------------------------------------------------------------------- #
#  Optional: IQ arcs (needs the complex CIR per distance)                       #
# ----------------------------------------------------------------------------- #
def plot_iq_arcs(cir_by_distance, save_path=None, ncols=3, x_in_meters=True):
    """cir_by_distance: list of (distance_cm, complex_array).

    Shows the breathing arc in the IQ plane shrinking toward the noise ball
    as distance grows — the geometric reason PCA eventually fails.
    """
    _apply_style()
    data = sorted(cir_by_distance, key=lambda e: e[0])
    n = len(data)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows),
                             constrained_layout=True, squeeze=False)
    for k, (dist_cm, cir) in enumerate(data):
        ax = axes[k // ncols][k % ncols]
        ax.plot(np.real(cir), np.imag(cir), ".", ms=2, alpha=0.4, color="#2166ac")
        ax.set_aspect("equal", adjustable="datalim")
        dlabel = f"{dist_cm/100:.1f} m" if x_in_meters else f"{int(dist_cm)} cm"
        ax.set_title(dlabel, fontsize=11)
        ax.set_xlabel("I"); ax.set_ylabel("Q")
        ax.grid(True, alpha=0.25, linestyle="--")
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle("IQ breathing arc vs. distance", fontsize=14)
    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    return fig, axes


# ----------------------------------------------------------------------------- #
#  Self-test with MOCK data in the exact pipeline structure                     #
# ----------------------------------------------------------------------------- #
if __name__ == "__main__":
    import os
    os.makedirs("Figures", exist_ok=True)
    rng = np.random.default_rng(0)

    fs, dur, fb = 50.0, 60.0, 0.25
    t = np.arange(int(fs * dur)) / fs
    gt = np.sin(2 * np.pi * fb * t)
    gt = (gt - gt.mean()) / gt.std()

    reports, plot_data, cir_list = [], [], []
    for d_cm in np.arange(50, 501, 50, dtype=int):
        # quality degrades with distance (mimics the real sweep)
        snr = 50.0 / (d_cm / 50.0) ** 2
        est = gt + rng.normal(0, 1.0 / np.sqrt(snr), len(gt))
        est = (est - est.mean()) / est.std()
        pear = float(np.corrcoef(gt, est)[0, 1])
        nrmse = float(np.sqrt(np.mean((gt - est) ** 2)) / (gt.max() - gt.min()))
        acc = max(0.0, 100.0 * pear)

        reports.append({"distance": int(d_cm),
                        "results": [{"sampling_rate": fs,
                                     "nrmse_proj": nrmse,
                                     "pearson_proj": pear,
                                     "acc_bpm_proj": acc}]})
        plot_data.append([t, gt, est, nrmse, pear, int(d_cm)])

        arc_r = 1.0 / (d_cm / 50.0)
        ph = arc_r * 0.3 * np.sin(2 * np.pi * fb * t)
        cir = 1.0 * np.exp(1j * 0.0) + arc_r * np.exp(1j * (0.7 + ph)) \
            + (1.0 / np.sqrt(snr)) * (rng.standard_normal(len(t)) +
                                      1j * rng.standard_normal(len(t))) * 0.2
        cir_list.append((int(d_cm), cir))

    plot_pearson_sim(reports, save_path="Figures/sim_pearson.png")
    plot_nrmse_sim(reports,   save_path="Figures/sim_nrmse.png")
    plot_accuracy_sim(reports, save_path="Figures/sim_accuracy.png")
    plot_waveform_grid(plot_data, save_path="Figures/sim_waveforms.png")
    plot_iq_arcs(cir_list, save_path="Figures/sim_iq_arcs.png")
    print("OK - all plotting functions ran against mock data.")