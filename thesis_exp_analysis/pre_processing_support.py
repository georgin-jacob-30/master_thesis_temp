import numpy as np
import pandas as pd

def remove_outliers(channel_csi_log, timestamps):
    AMP_THRESHOLD = 100
    amp_mean = np.mean(np.abs(channel_csi_log), axis=0)
        
    # print(amp_mean)
    mask = amp_mean >= AMP_THRESHOLD
    # print(mask)
    csi_clean = channel_csi_log[:,mask]
    ts_clean = timestamps[mask]

    return csi_clean, ts_clean

def cir_remove_outliers(cir_data, timestamps):
    amplitude = np.abs(cir_data)
    threshold = 100

    mask = amplitude >= threshold
    iocir_clean = cir_data[mask]
    ts_clean = timestamps[mask]

    return iocir_clean, ts_clean

def export_packets_to_csv(cir_data, timestamps, output_filename="packet_data.csv", filter_outliers=False):
    """
    Creates a CSV with the absolute amplitude and corresponding timestamp for each packet.
    Optional: Set filter_outliers=True to only save packets with amplitude >= 310.
    """
    # 1. Calculate absolute amplitude
    amplitude = np.abs(cir_data)
    
    # 2. Setup the mask (if you want to filter for high outliers)
    if filter_outliers:
        threshold = 310
        mask = amplitude >= threshold
        final_amplitude = amplitude[mask]
        final_timestamps = timestamps[mask]
    else:
        # Keep all data
        final_amplitude = amplitude
        final_timestamps = timestamps

    # 3. Create DataFrame and export to CSV
    df = pd.DataFrame({
        'Timestamp_Microseconds': final_timestamps,
        'Amplitude': final_amplitude
    })
    
    df.to_csv(output_filename, index=False)
    print(f"Successfully saved {len(df)} rows to {output_filename}")
    
    return df