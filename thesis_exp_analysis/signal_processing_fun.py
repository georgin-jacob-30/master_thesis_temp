import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from scipy.signal.windows import kaiser  # Updated import path
from scipy.signal import medfilt

def pca_iq_projection(iocir, direction):
    """
    Project complex IQ signal onto dominant motion axis via PCA.
    """
    # Center the data (MATLAB's pca does this by default)
    # X_centered = X - X.mean(axis=0)
    mean_value = iocir.mean()
    new_set = iocir-mean_value

    X = np.column_stack([np.real(new_set.flatten()), np.imag(new_set.flatten())])

    # Eigen decomposition of covariance matrix
    cov_matrix = np.cov(X, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # eigh returns eigenvalues in ascending order, so the last one is the largest
    pc1 = eigenvectors[:, -1]
    pc2 = eigenvectors[:, -2]

    if direction == 1:
        h_pca_proj = X @ -pc1
    else:
        h_pca_proj = X @ pc1

    pca_info = {
        'mean': mean_value,
        'centered': X,
        'pc1': pc1,
        'pc2': pc2,
        'eigenvalues': eigenvalues[::-1],  # descending order
    }

    return h_pca_proj, pca_info

def perform_CIR_get_peak_overtime(channel_csi_timesample):
    CIR = np.fft.fftshift(
        np.fft.ifft(channel_csi_timesample, axis=0),
        axes=0
    )

    # check for the peak in the first CIR sample
    CIR_index = 0
    CIR_sample_1 = CIR[:, CIR_index]
    # print(CIR_sample_1)
    peak_index = np.argmax(np.abs(CIR_sample_1))
    peak_value = CIR_sample_1[peak_index]
    # print(peak_index, peak_value)

    channel_range = CIR[peak_index, :]

    return channel_range

def perform_pre_processing(channel_variation, duration, sampling_freq):
    """
    This function will accept the amplitude value of the CIR peak over time.
    This has to be further pre-processed to obtain the breathing.
    """

    # Band pass Filtering - This to remove the high freq values from the sampled information.
    # It will give the samples with frequencies in the expected region.
    # Respiration rate in Hz (5 bpm to 37 bpm)
    freq_range = (5/60, 37/60)
    filter_order = 21  

    # --- Design FIR bandpass for fs_rf ---
    bpflt_coeffs_rf = signal.firwin(
        numtaps=filter_order,
        cutoff=freq_range,
        pass_zero=False,
        fs=int(sampling_freq),
        window='hamming'
    )

    output_filt = signal.filtfilt(bpflt_coeffs_rf, [1.0], channel_variation)

    return output_filt 

def get_bpm( input_Est, fs_Est, plot_switch=False):

    # --- Estimated Signal Processing ---
    w = kaiser(len(input_Est), 20)
    fre_axis, Sxx = periodogram(input_Est, fs=fs_Est, window=w, scaling='spectrum')

    # print(len(input_Est))

    # print(len(fre_axis))

    freq_res = fs_Est/len(input_Est)

    # print(f"Frequency resolution = {freq_res}")

    low_breathing_rate_hz = 5/60
    high_breathing_rate_hz = 35/60
    index_low_bpm = int(low_breathing_rate_hz/freq_res)
    index_high_bpm = int(high_breathing_rate_hz/freq_res)
    # print(f"index_low_bpm= {index_low_bpm}")
    # print(f"index_high_bpm= {index_high_bpm}")


    

    # # 3. Plot it
    # plt.semilogy(fre_axis, Sxx)
    # plt.xlabel('Frequency [Hz]')
    # plt.ylabel('PSD [V**2/Hz]')
    # plt.show()


    fre_axis = fre_axis * 60  # Convert Hz to BPM
    spectrumPeak = Sxx / np.max(Sxx)
    # --- Peak Detection (Search within indices 5 to 35) ---
    # Python uses 0-based indexing. MATLAB 5:35 is Python 5:36 (exclusive)
    # We use argmax to find the index of the peak

    # Est_idx = np.argmax(spectrumPeak[5:36])
    # Est_pks = spectrumPeak[5 + Est_idx]
    # Est_bpm = 5 + Est_idx
    
    Est_idx = np.argmax(spectrumPeak[index_low_bpm:index_high_bpm])
    # print(f"Length of spectrum Checked = {len(spectrumPeak[index_low_bpm:index_high_bpm])}")
    
    Est_pks = spectrumPeak[index_low_bpm + Est_idx]
    # print(f"Est_pks= {Est_pks}")
    
    Est_bpm = (index_low_bpm) + Est_idx
    # print(f"Est_bpm= {Est_bpm}")

    freq_cal = (Est_bpm * freq_res) *60
    # print(f"freq_cal= {freq_cal}")



    # --- Plotting ---
    if plot_switch:
        plt.figure(figsize=(8, 6))
        plt.plot(fre_axis, spectrumPeak, 'b', label='Estimated', linewidth=2)
        
        plt.xlabel('BPM', fontsize=18, fontname='Times New Roman')
        plt.ylabel('PSD', fontsize=18, fontname='Times New Roman')
        plt.xlim([5, 35])
        plt.legend()
        # plt.axvline((Est_bpm * freq_res), color='red', linestyle='dashed', linewidth=1.5, label=f"Breathing rate 0 ({freq_cal:.2f} bpm)")
        plt.text(0.02, 0.95, f'BPM = {freq_cal:.4f}', 
            transform=plt.gca().transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.grid(False)
        
        # Formatting axes to match MATLAB's style
        ax = plt.gca()
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.tick_params(labelsize=14)
        plt.show()

    return Est_pks, freq_cal


def hampel_filter(x: np.ndarray, window_size: int = 20, n_sigma: float = 3.0):
    """
    Apply the Hampel filter to a 1-D signal.
 
    Parameters
    ----------
    x           : 1-D numpy array — input signal (real-valued)
    window_size : int — one-sided half-window length in samples
                  (total window = 2*window_size + 1)
    n_sigma     : float — outlier threshold in multiples of the
                  scaled MAD (default 3.0, equivalent to 3-sigma)
 
    Returns
    -------
    x_clean     : 1-D numpy array — signal with outliers replaced by
                  the local median
    outlier_idx : 1-D numpy array — indices where outliers were found
 
    Notes
    -----
    The constant k = 1.4826 scales MAD to be consistent with the
    standard deviation of a Gaussian distribution.
    """
    k = 1.4826          # MAD → sigma consistency constant
    x_clean = x.copy()
    outlier_idx = []
 
    for i in range(len(x)):
        i_min = max(0, i - window_size)
        i_max = min(len(x) - 1, i + window_size)
 
        window = x[i_min : i_max + 1]
        med = np.median(window)
        mad = k * np.median(np.abs(window - med))
 
        if np.abs(x[i] - med) > n_sigma * mad:
            x_clean[i] = med          # replace outlier with local median
            outlier_idx.append(i)
 
    return x_clean, np.array(outlier_idx)

def auto_clean_complex_impulses(cir_data, duration, threshold_sigma=5.0):
    """
    Automatically detects and cleans single-point impulse noise (spikes) 
    in complex CIR data based on statistical deviation from a median-filtered baseline.
    
    Parameters:
    -----------
    cir_data : np.ndarray
        A 1D array of complex numbers representing the CIR data.
    duration : float
        The total duration of the data collection in seconds.
    threshold_sigma : float, optional
        The sensitivity threshold (number of standard deviations). Default is 5.0.
        
    Returns:
    --------
    np.ndarray
        The automatically cleaned complex CIR array.
    """
    cleaned_cir = np.array(cir_data, dtype=complex)
    n_samples = len(cleaned_cir)
    
    # Calculate time vector if needed for logging/analysis
    time_vector = np.linspace(0, duration, n_samples)
    
    # 1. Establish a smooth baseline using a 3-point median filter on real and imag components
    # This acts as a robust reference that is unaffected by single-point spikes
    baseline_real = medfilt(cleaned_cir.real, kernel_size=3)
    baseline_imag = medfilt(cleaned_cir.imag, kernel_size=3)
    
    # 2. Calculate the residuals (deviation from the baseline)
    residual_real = cleaned_cir.real - baseline_real
    residual_imag = cleaned_cir.imag - baseline_imag
    
    # Compute standard deviation of the residuals to find normal noise level
    std_real = np.std(residual_real)
    std_imag = np.std(residual_imag)
    
    # 3. Detect anomalies exceeding the sigma threshold
    outliers_real = np.abs(residual_real) > (threshold_sigma * std_real)
    outliers_imag = np.abs(residual_imag) > (threshold_sigma * std_imag)
    
    # Combine outlier masks
    all_outliers = outliers_real | outliers_imag
    
    # Exclude boundary points from automatic interpolation to prevent indexing errors
    all_outliers[0] = False
    all_outliers[-1] = False
    
    outlier_indices = np.where(all_outliers)[0]
    
    # 4. Interpolate over detected anomalies
    for idx in outlier_indices:
        print(f"--> Auto-detected artifact at Index: {idx} (~{time_vector[idx]:.3f}s)")
        cleaned_cir[idx] = (cleaned_cir[idx - 1] + cleaned_cir[idx + 1]) / 2
        
    print(f"Auto-cleaning complete. Total anomalies fixed: {len(outlier_indices)}")
    return cleaned_cir