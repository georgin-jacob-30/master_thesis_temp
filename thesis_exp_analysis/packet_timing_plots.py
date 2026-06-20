#!/usr/bin/env python3
"""
plot_packet_timing.py
---------------------
Generate timing analysis plots from the CSV output of extract_tx_by_mac.py.

Produces 7 plots, all saved automatically as PNG files:

  1. tx_inter_delay.png          — TX inter-packet delay over time
  2. tx_inter_delay_hist.png     — Histogram of TX inter-packet delays
  3. tx_rx_delay.png             — TX → RX delay over time
  4. tx_rx_delay_hist.png        — Histogram of TX → RX delays
  5. rx_tsft_deviation.png       — RX MAC timestamp deviation over time
  6. rx_tsft_deviation_hist.png  — Histogram of RX TSFT deviations
  7. timing_overview.png         — Combined 3×2 overview

All filenames are prefixed with the CSV stem, e.g.:
    my_capture_tx_inter_delay.png

Usage:
    python plot_packet_timing.py <csv_file>
    python plot_packet_timing.py <csv_file> --tx-unit us
    python plot_packet_timing.py <csv_file> --rx-dev-unit ms

Requirements:
    pip install matplotlib
"""

import argparse
import csv
import os
import sys

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend — always save to file
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    print("[!] matplotlib is required.  Install with:  pip install matplotlib",
          file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

COLORS = {
    "tx_line":    "#1565C0",
    "tx_fill":    "#42A5F5",
    "txrx_line":  "#E65100",
    "txrx_fill":  "#FFA726",
    "rxd_line":   "#2E7D32",
    "rxd_fill":   "#66BB6A",
    "zero":       "#E53935",
    "stats_bg":   "#FAFAFA",
    "stats_edge": "#BDBDBD",
    "stats_text": "#37474F",
    "grid":       "#E0E0E0",
    "hist_edge":  "#FFFFFF",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def safe_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def safe_int(v):
    try:
        return int(v)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def sorted_by_epoch(rows, direction=None):
    out = []
    for r in rows:
        if direction and r.get("direction") != direction:
            continue
        ts = safe_float(r.get("timestamp_epoch_s"))
        mac = safe_int(r.get("mac_timestamp_us"))
        if ts is not None:
            out.append({"epoch": ts, "mac_ts": mac, "dir": r.get("direction")})
    out.sort(key=lambda x: x["epoch"])
    return out


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------

def compute_tx_inter_delays(tx):
    """Returns (relative_time_s[], delay_ms[])."""
    if len(tx) < 2:
        return [], []
    t0 = tx[0]["epoch"]
    ts = [(tx[i]["epoch"] - t0) for i in range(1, len(tx))]
    ds = [(tx[i]["epoch"] - tx[i-1]["epoch"]) * 1000.0 for i in range(1, len(tx))]
    return ts, ds


def compute_tx_rx_delays(all_pkts):
    """For each TX, find next RX → delay in ms.  Returns (rel_time[], delay_ms[])."""
    if not all_pkts:
        return [], []
    t0 = all_pkts[0]["epoch"]
    ts, ds = [], []
    n = len(all_pkts)
    for i in range(n):
        if all_pkts[i]["dir"] != "tx":
            continue
        for j in range(i + 1, n):
            if all_pkts[j]["dir"] == "rx":
                dt = (all_pkts[j]["epoch"] - all_pkts[i]["epoch"]) * 1000.0
                ts.append(all_pkts[i]["epoch"] - t0)
                ds.append(dt)
                break
    return ts, ds


def compute_rx_tsft_deviation(rx):
    """
    Deviation of RX TSFT inter-arrival from the median.
    Returns (rel_time[], deviation_us[], median_us).
    """
    valid = [p for p in rx if p["mac_ts"] is not None and p["mac_ts"] > 0]
    if len(valid) < 3:
        return [], [], 0.0

    t0 = valid[0]["epoch"]
    deltas = []
    for i in range(1, len(valid)):
        d = valid[i]["mac_ts"] - valid[i-1]["mac_ts"]
        deltas.append((valid[i]["epoch"] - t0, d))

    vals = sorted(d for _, d in deltas)
    mid = len(vals) // 2
    median = (vals[mid-1] + vals[mid]) / 2.0 if len(vals) % 2 == 0 else vals[mid]

    ts = [t for t, _ in deltas]
    devs = [d - median for _, d in deltas]
    return ts, devs, median


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def percentile(sorted_vals, p):
    idx = int(len(sorted_vals) * p / 100.0)
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


def stats_block(values, unit):
    """Return a multi-line stats string for annotation."""
    if not values:
        return "No data"
    sv = sorted(values)
    n = len(sv)
    mn, mx = sv[0], sv[-1]
    avg = sum(sv) / n
    std = (sum((v - avg) ** 2 for v in sv) / n) ** 0.5
    p50, p95, p99 = percentile(sv, 50), percentile(sv, 95), percentile(sv, 99)
    return (f"n={n:,}   min={mn:.3f}   max={mx:.3f}\n"
            f"mean={avg:.3f}   σ={std:.3f} {unit}\n"
            f"P50={p50:.3f}   P95={p95:.3f}   P99={p99:.3f}")


def print_stats(label, values, unit):
    if not values:
        print(f"  {label}: no data")
        return
    sv = sorted(values)
    n = len(sv)
    avg = sum(sv) / n
    std = (sum((v - avg) ** 2 for v in sv) / n) ** 0.5
    p50, p95, p99 = percentile(sv, 50), percentile(sv, 95), percentile(sv, 99)
    print(f"  {label} (n={n:,}):")
    print(f"    Min  : {sv[0]:.3f} {unit}")
    print(f"    Max  : {sv[-1]:.3f} {unit}")
    print(f"    Mean : {avg:.3f} {unit}")
    print(f"    Std  : {std:.3f} {unit}")
    print(f"    P50  : {p50:.3f} {unit}")
    print(f"    P95  : {p95:.3f} {unit}")
    print(f"    P99  : {p99:.3f} {unit}")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def add_stats_box(ax, text):
    ax.text(0.01, 0.97, text, transform=ax.transAxes,
            fontsize=7.5, verticalalignment="top", fontfamily="monospace",
            color=COLORS["stats_text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=COLORS["stats_bg"],
                      edgecolor=COLORS["stats_edge"], alpha=0.92))


def style_ax(ax, xlabel, ylabel, title=None):
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.3, color=COLORS["grid"], which="major")
    ax.grid(True, alpha=0.12, color=COLORS["grid"], which="minor")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(labelsize=8)


def plot_timeseries(ax, times, values, color_line, color_fill, ylabel, title, unit):
    if not times:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=12, color="#999")
        style_ax(ax, "Time (s)", ylabel, title)
        return
    ax.plot(times, values, linewidth=0.4, alpha=0.5, color=color_line, zorder=2)
    ax.scatter(times, values, s=1.5, color=color_line, alpha=0.7, zorder=3)
    add_stats_box(ax, stats_block(values, unit))
    style_ax(ax, "Time since first packet (s)", ylabel, title)


def plot_histogram(ax, values, color_fill, color_line, xlabel, title, unit, bins=80):
    if not values:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=12, color="#999")
        style_ax(ax, xlabel, "Count", title)
        return
    ax.hist(values, bins=bins, color=color_fill, edgecolor=COLORS["hist_edge"],
            linewidth=0.3, alpha=0.85, zorder=2)
    # Mean and median lines
    avg = sum(values) / len(values)
    sv = sorted(values)
    med = sv[len(sv) // 2]
    ax.axvline(avg, color=color_line, linewidth=1.2, linestyle="--",
               alpha=0.9, label=f"mean={avg:.3f}", zorder=3)
    ax.axvline(med, color="#E53935", linewidth=1.2, linestyle=":",
               alpha=0.9, label=f"median={med:.3f}", zorder=3)
    ax.legend(fontsize=7.5, loc="upper right")
    add_stats_box(ax, stats_block(values, unit))
    style_ax(ax, xlabel, "Count", title)


def save_fig(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def plot_all(csv_path: str, tx_unit: str, rx_dev_unit: str):
    rows = load_csv(csv_path)
    if not rows:
        print("[!] CSV is empty.", file=sys.stderr)
        sys.exit(1)

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    out_dir = os.path.dirname(csv_path) or "."

    print(f"[*] Loaded {len(rows)} rows from {csv_path}")

    tx   = sorted_by_epoch(rows, "tx")
    rx   = sorted_by_epoch(rows, "rx")
    fail = sorted_by_epoch(rows, "tx_fail")
    all_ = sorted_by_epoch(rows)

    print(f"[*] TX={len(tx)}  RX={len(rx)}  TX_FAIL={len(fail)}")

    # --- Compute ---
    t1, d1 = compute_tx_inter_delays(tx)
    t2, d2 = compute_tx_rx_delays(all_)
    result3 = compute_rx_tsft_deviation(rx)
    t3, d3, med3 = (result3 if len(result3) == 3 else ([], [], 0.0))

    # --- Unit conversion ---
    u1 = {"ms": "ms", "us": "µs", "s": "s"}[tx_unit]
    if tx_unit == "us":
        d1 = [v * 1000 for v in d1]
        d2 = [v * 1000 for v in d2]
    elif tx_unit == "s":
        d1 = [v / 1000 for v in d1]
        d2 = [v / 1000 for v in d2]

    u3 = {"us": "µs", "ms": "ms", "ns": "ns"}[rx_dev_unit]
    if rx_dev_unit == "ms":
        d3 = [v / 1000 for v in d3]
    elif rx_dev_unit == "ns":
        d3 = [v * 1000 for v in d3]

    print(f"\n[*] Generating plots (prefix: {stem}_)...\n")

    # ===================================================================
    # 1. TX inter-packet delay — time series
    # ===================================================================
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    plot_timeseries(ax, t1, d1, COLORS["tx_line"], COLORS["tx_fill"],
                    f"Delay ({u1})",
                    "TX Inter-Packet Delay (pcap epoch)", u1)
    save_fig(fig, os.path.join(out_dir, f"{stem}_tx_inter_delay.png"))

    # ===================================================================
    # 2. TX inter-packet delay — histogram
    # ===================================================================
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    plot_histogram(ax, d1, COLORS["tx_fill"], COLORS["tx_line"],
                   f"Delay ({u1})",
                   "TX Inter-Packet Delay — Distribution", u1)
    save_fig(fig, os.path.join(out_dir, f"{stem}_tx_inter_delay_hist.png"))

    # ===================================================================
    # 3. TX → RX delay — time series
    # ===================================================================
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    plot_timeseries(ax, t2, d2, COLORS["txrx_line"], COLORS["txrx_fill"],
                    f"Delay ({u1})",
                    "TX → RX Delay (pcap epoch)", u1)
    save_fig(fig, os.path.join(out_dir, f"{stem}_tx_rx_delay.png"))

    # ===================================================================
    # 4. TX → RX delay — histogram
    # ===================================================================
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    plot_histogram(ax, d2, COLORS["txrx_fill"], COLORS["txrx_line"],
                   f"Delay ({u1})",
                   "TX → RX Delay — Distribution", u1)
    save_fig(fig, os.path.join(out_dir, f"{stem}_tx_rx_delay_hist.png"))

    # ===================================================================
    # 5. RX TSFT deviation — time series
    # ===================================================================
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    if t3:
        plot_timeseries(ax, t3, d3, COLORS["rxd_line"], COLORS["rxd_fill"],
                        f"Deviation ({u3})",
                        f"RX TSFT Deviation from Median (median={med3:.1f} µs)", u3)
        ax.axhline(0, color=COLORS["zero"], linewidth=0.8, linestyle="--",
                   alpha=0.6, zorder=1)
    else:
        ax.text(0.5, 0.5, "No RX packets with valid TSFT",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=12, color="#999")
        style_ax(ax, "Time (s)", f"Deviation ({u3})",
                 "RX TSFT Deviation")
    save_fig(fig, os.path.join(out_dir, f"{stem}_rx_tsft_deviation.png"))

    # ===================================================================
    # 6. RX TSFT deviation — histogram
    # ===================================================================
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    plot_histogram(ax, d3, COLORS["rxd_fill"], COLORS["rxd_line"],
                   f"Deviation ({u3})",
                   "RX TSFT Deviation — Distribution", u3)
    if d3:
        ax.axvline(0, color=COLORS["zero"], linewidth=0.8, linestyle="-",
                   alpha=0.5, label="zero", zorder=1)
    save_fig(fig, os.path.join(out_dir, f"{stem}_rx_tsft_deviation_hist.png"))

    # ===================================================================
    # 7. Combined overview (3×2)
    # ===================================================================
    fig, axes = plt.subplots(3, 2, figsize=(16, 13), constrained_layout=True)
    fig.suptitle(f"Packet Timing Analysis — {os.path.basename(csv_path)}",
                 fontsize=14, fontweight="bold")

    # Row 1: TX inter-packet
    plot_timeseries(axes[0, 0], t1, d1, COLORS["tx_line"], COLORS["tx_fill"],
                    f"Delay ({u1})", "TX Inter-Packet Delay", u1)
    plot_histogram(axes[0, 1], d1, COLORS["tx_fill"], COLORS["tx_line"],
                   f"Delay ({u1})", "Distribution", u1, bins=60)

    # Row 2: TX → RX
    plot_timeseries(axes[1, 0], t2, d2, COLORS["txrx_line"], COLORS["txrx_fill"],
                    f"Delay ({u1})", "TX → RX Delay", u1)
    plot_histogram(axes[1, 1], d2, COLORS["txrx_fill"], COLORS["txrx_line"],
                   f"Delay ({u1})", "Distribution", u1, bins=60)

    # Row 3: RX TSFT deviation
    if t3:
        plot_timeseries(axes[2, 0], t3, d3, COLORS["rxd_line"], COLORS["rxd_fill"],
                        f"Dev ({u3})",
                        f"RX TSFT Deviation (med={med3:.1f} µs)", u3)
        axes[2, 0].axhline(0, color=COLORS["zero"], linewidth=0.8,
                           linestyle="--", alpha=0.6, zorder=1)
    else:
        axes[2, 0].text(0.5, 0.5, "No TSFT data", transform=axes[2, 0].transAxes,
                        ha="center", va="center", fontsize=12, color="#999")
        style_ax(axes[2, 0], "", "", "RX TSFT Deviation")

    plot_histogram(axes[2, 1], d3, COLORS["rxd_fill"], COLORS["rxd_line"],
                   f"Dev ({u3})", "Distribution", u3, bins=60)
    if d3:
        axes[2, 1].axvline(0, color=COLORS["zero"], linewidth=0.8,
                           linestyle="-", alpha=0.5, zorder=1)

    save_fig(fig, os.path.join(out_dir, f"{stem}_timing_overview.png"))

    # ===================================================================
    # Print summary
    # ===================================================================
    print()
    print("=" * 70)
    print("  TIMING SUMMARY")
    print("=" * 70)
    print_stats("TX Inter-Packet Delay", d1, u1)
    print()
    print_stats("TX → RX Delay", d2, u1)
    print()
    print_stats("RX TSFT Deviation", d3, u3)
    if t3:
        print(f"    Median inter-arrival: {med3:.1f} µs")
    print("=" * 70)

    print(f"\n[+] All plots saved to: {out_dir}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot timing analysis from extract_tx_by_mac.py CSV output.\n\n"
            "Generates 7 PNG files automatically:\n"
            "  <stem>_tx_inter_delay.png\n"
            "  <stem>_tx_inter_delay_hist.png\n"
            "  <stem>_tx_rx_delay.png\n"
            "  <stem>_tx_rx_delay_hist.png\n"
            "  <stem>_rx_tsft_deviation.png\n"
            "  <stem>_rx_tsft_deviation_hist.png\n"
            "  <stem>_timing_overview.png"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("csv_file", help="CSV from extract_tx_by_mac.py")
    parser.add_argument("--tx-unit", choices=["ms", "us", "s"], default="ms",
                        help="Unit for TX / TX→RX delays (default: ms)")
    parser.add_argument("--rx-dev-unit", choices=["us", "ms", "ns"], default="us",
                        help="Unit for RX TSFT deviation (default: µs)")

    args = parser.parse_args()
    if not os.path.isfile(args.csv_file):
        print(f"[!] Not found: {args.csv_file}", file=sys.stderr)
        sys.exit(1)

    plot_all(args.csv_file, args.tx_unit, args.rx_dev_unit)


if __name__ == "__main__":
    main()