import pandas as pd
import numpy as np

# Load your pcap extraction sheet
df = pd.read_csv("Jitter analysis in the packet arrival.csv")

# Filter out the software transmission requests
tx_packets = df[df['direction'] == 'tx'].copy()
# Calculate intervals between successive software tx triggers
tx_packets['sw_interval_ms'] = tx_packets['timestamp_epoch_s'].diff() * 1000.0

# Calculate the actual over-the-air/hardware delay for matched packets
# (Time from driver 'tx' to successful hardware execution)
df['hw_delay_ms'] = df['timestamp_epoch_s'].diff() * 1000.0
hw_delays = df[df['direction'] == 'rx']['hw_delay_ms']

print(f"--- Software Trigger Jitter (Target: 20ms) ---")
print(f"Mean SW Interval: {tx_packets['sw_interval_ms'].mean():.3f} ms")
print(f"Std Dev (SW Jitter): {tx_packets['sw_interval_ms'].std():.3f} ms")

print(f"\n--- Wi-Fi Medium / Backoff Jitter ---")
print(f"Mean Air/Backoff Delay: {hw_delays.mean():.3f} ms")
print(f"Std Dev (Wi-Fi Jitter): {hw_delays.std():.3f} ms")