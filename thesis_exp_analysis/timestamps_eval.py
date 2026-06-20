import numpy as np

def normalize_timestamps(timestamps):
    # relative time in microseconds (handles large values safely)
    # timestamps - this is in the shape (1, N) - All the values in one row.
    # Then the first timestamp is treated as 0th second and then all other are reduced. These are in microseconds.
    t_rel_us = (timestamps - timestamps[0])

    # convert to seconds
    t_rel_s = t_rel_us * 1e-6

    # The last element to give the total time duration.
    final_time = t_rel_s[-1]

    # Sampling rate obtained as total number of samples/duration.
    sampling_rate = len(t_rel_s)/final_time
    # print(f"Final time = {final_time}, samzpling rate = {sampling_rate}")

    return final_time, sampling_rate


def calculate_packet_drops_from_timestamps(timestamps, expected_interval=None, tolerance_factor=1.5):
    """
    Analyzes a 1D array of packet timestamps to estimate the number of dropped packets
    based on transmission time intervals. Suitable for periodic streaming links (e.g., 50Hz).

    Parameters
    ----------
    timestamps : array-like
        A 1D numpy array or list of sequential timestamps.
    expected_interval : float, optional
        The nominal periodic transmission interval (in the same units as timestamps).
        If None, it is automatically inferred using a robust median estimator.
    tolerance_factor : float, default 1.5
        The multiplier used to define a gap. Any interval larger than 
        (tolerance_factor * expected_interval) is considered a packet drop window.

    Returns
    -------
    dict
        A summary report containing total logged packets, estimated dropped packets,
        total expected packets, and the drop rate percentage.
    """
    # Ensure input is a flat numpy array
    ts = np.asarray(timestamps).flatten()
    
    if len(ts) < 2:
        raise ValueError("At least two timestamps are required to calculate intervals.")
        
    # 1. Compute consecutive time intervals
    intervals = np.diff(ts)
    
    # 2. Determine baseline period
    if expected_interval is None:
        # The median is highly robust against drop gaps and jitter outliers
        nominal_interval = np.median(intervals)
    else:
        nominal_interval = float(expected_interval)
        
    # 3. Identify drop windows and calculate missed packets
    # Expected transmission slots per gap = round(gap / nominal_interval)
    # Missed packets in that specific gap  = slots - 1
    slots_per_gap = np.round(intervals / nominal_interval)
    drops_per_gap = slots_per_gap - 1
    
    # Only sum up valid positive drop counts where intervals exceeded the tolerance boundary
    drop_mask = (intervals > (tolerance_factor * nominal_interval)) & (drops_per_gap > 0)
    total_dropped = int(np.sum(drops_per_gap[drop_mask]))
    
    # 4. Compute metrics
    total_recorded = len(ts)
    total_expected = total_recorded + total_dropped
    drop_rate_pct = (total_dropped / total_expected) * 100 if total_expected > 0 else 0.0
    
    # 5. Compile thesis-ready report summary
    report = {
        "nominal_interval": round(nominal_interval, 4),
        "total_packets_recorded": total_recorded,
        "total_packets_dropped": total_dropped,
        "total_expected_packets": total_expected,
        "packet_drop_rate_percentage": round(drop_rate_pct, 3)
    }
    
    # Display a clear, formatted console summary
    print("=" * 50)
    print("       RAW TIMESTAMP PACKET DROP ANALYSIS       ")
    print("=" * 50)
    print(f"Inferred Nominal Interval : {nominal_interval:.3f} (units)")
    print(f"Total Packets Logged      : {total_recorded}")
    print(f"Estimated Packets Dropped : {total_dropped}")
    print(f"Total Expected Packets    : {total_expected}")
    print(f"Calculated Packet Loss    : {drop_rate_pct:.3f}%")
    print("=" * 50)
    
    return report

def locate_packet_drops(timestamps, expected_interval=None, tolerance_factor=1.5):
    """
    Identifies the exact locations in a timestamp series where packet drops occurred,
    and how many packets were dropped at each gap.

    Parameters
    ----------
    timestamps : array-like
        A 1D numpy array or list of sequential timestamps.
    expected_interval : float, optional
        The nominal periodic transmission interval. If None, inferred via median.
    tolerance_factor : float, default 1.5
        Multiplier to define a drop window: gap > (tolerance_factor * nominal_interval).

    Returns
    -------
    dict
        Contains the nominal interval, and a list of drop events, each with:
        - 'gap_index'       : index in the intervals array where the drop occurred
        - 'time_start'      : timestamp just before the gap (last received packet)
        - 'time_end'        : timestamp just after the gap (next received packet)
        - 'gap_duration'    : measured duration of the gap
        - 'packets_dropped' : estimated number of missing packets in this gap
    """
    ts = np.asarray(timestamps).flatten()

    if len(ts) < 2:
        raise ValueError("At least two timestamps are required.")

    intervals = np.diff(ts)

    nominal_interval = np.median(intervals) if expected_interval is None else float(expected_interval)

    slots_per_gap  = np.round(intervals / nominal_interval)
    drops_per_gap  = slots_per_gap - 1
    drop_mask      = (intervals > (tolerance_factor * nominal_interval)) & (drops_per_gap > 0)
    drop_indices   = np.where(drop_mask)[0]

    drop_events = []
    for idx in drop_indices:
        drop_events.append({
            "gap_index"       : int(idx),
            "time_start"      : float(ts[idx]),        # last packet before the gap
            "time_end"        : float(ts[idx + 1]),    # first packet after the gap
            "gap_duration"    : round(float(intervals[idx]), 6),
            "packets_dropped" : int(drops_per_gap[idx]),
        })

    # ── Console summary ──────────────────────────────────────────
    total_dropped = sum(e["packets_dropped"] for e in drop_events)
    print("=" * 60)
    print("          PACKET DROP LOCATION REPORT")
    print("=" * 60)
    print(f"  Nominal interval : {nominal_interval:.4f} (units)")
    print(f"  Drop events found: {len(drop_events)}")
    print(f"  Total drops      : {total_dropped}")
    print("-" * 60)
    print(f"  {'#':<4}  {'Gap idx':<10}  {'Time start':<14}  {'Time end':<14}  {'Gap dur':<12}  {'Dropped'}")
    print("-" * 60)
    for i, e in enumerate(drop_events, 1):
        print(
            f"  {i:<4}  {e['gap_index']:<10}  "
            f"{e['time_start']:<14.4f}  {e['time_end']:<14.4f}  "
            f"{e['gap_duration']:<12.4f}  {e['packets_dropped']}"
        )
    print("=" * 60)

    return {
        "nominal_interval" : round(nominal_interval, 6),
        "drop_events"      : drop_events,
    }