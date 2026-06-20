import numpy as np
from scipy.stats import pearsonr
from scipy.signal import hilbert
from scipy.signal import resample_poly
from scipy.interpolate import interp1d
from fractions import Fraction

def evaluate_alignment(gt, et, fs):

    # 1. Pearson correlation — measures shape/phase match, ignores amplitude
    r, p = pearsonr(gt, et)

    # 2. Envelope correlation — do the breath depths track together?
    env_gt = np.abs(hilbert(gt))
    env_et = np.abs(hilbert(et))
    env_r, _ = pearsonr(env_gt, env_et)

    # 3. Normalised cross-correlation peak — measures time lag
    cc = np.correlate(gt / gt.std(), et / et.std(), mode='full') / len(gt)
    lag_samples = cc.argmax() - (len(gt) - 1)
    lag_ms = lag_samples / fs * 1000

    # 4. NRMSE after amplitude matching (std-matched, not min-max)
    et_scaled = et / et.std() * gt.std()
    nrmse_scaled = np.sqrt(np.mean((gt - et_scaled) ** 2)) / (gt.max() - gt.min())

    # print(f"Pearson r          : {r:.4f}  (1.0 = perfect shape match)")
    # print(f"Envelope corr      : {env_r:.4f}  (1.0 = breath depths track perfectly)")
    # print(f"Time lag           : {lag_ms:.1f} ms  (0 = perfectly synchronised)")
    # print(f"NRMSE (std-scaled) : {nrmse_scaled:.4f}  (amplitude-corrected)")

    return r, env_r, lag_ms, nrmse_scaled


def normalize_signal(data):
    """
    Normalizes a signal to a [0, 1] range, then centers it around its mean.
    
    Parameters:
    -----------
    data : array-like
        The input signal (list or NumPy array).
        
    Returns:
    --------
    np.ndarray
        The normalized and mean-centered signal.
    """
    signal = np.asarray(data, dtype=float)
    
    # Prevent Division by Zero if the signal is completely flat (constant value)
    if np.max(signal) == np.min(signal):
        return signal - np.mean(signal)
    
    # 1. Min-Max Normalization
    signal = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
    
    # 2. Mean Centering
    signal = signal - np.mean(signal)
    
    return signal

def perform_normalization(data):
    # Subtract the mean and then divide with the max value.
    data_mean = data.mean()

    mean_zero_data = data - data_mean

    max_value = max(mean_zero_data)

    norm_data = mean_zero_data / max_value
    return norm_data

    # max_value = max(data)
    # norm_data = data / max_value
    
    # data_mean = norm_data.mean()

    # mean_zero_data = norm_data - data_mean

    # return mean_zero_data
    # def perform_normalization(data):
    # return (data - data.mean()) / data.std()



def perform_resampling_2(gt_data, et_data, time):
    # Anti-aliased downsample of GT from 100 Hz to 50 Hz
    gt_50 = resample_poly(gt_data, up=1, down=2)
    
    # Trim to common length
    n = min(len(gt_50), len(et_data))
    gt_common = gt_50[:n]
    et_common = et_data[:n]
    
    # Time axis at ET's effective rate
    fs_et = len(et_data) / time  # actual effective rate (~49 Hz)
    t_common = np.arange(n) / fs_et

    t_gt = np.linspace(0, time, len(gt_data), endpoint=False)
    t_et = np.linspace(0, time, len(et_data), endpoint=False)

    # --- Option B: Downsample GT to 50Hz instead ---
    gt_interp = interp1d(t_common, gt_common, kind='cubic', fill_value='extrapolate')
    gt_resampled = gt_interp(t_et)  # GT is now at 50Hz, time-aligned to ET
    
    return gt_resampled, et_common, t_et, fs_et

def perform_resampling(gt_data, time, et_data):
    # --- Your data ---
    # gt_data: sampled at 100Hz
    # et_data: sampled at 50Hz

    t_gt = np.linspace(0, time, len(gt_data), endpoint=False)
    t_et = np.linspace(0, time, len(et_data), endpoint=False)

    # --- Option B: Downsample GT to 50Hz instead ---
    gt_interp = interp1d(t_gt, gt_data, kind='cubic', fill_value='extrapolate')
    gt_resampled = gt_interp(t_et)  # GT is now at 50Hz, time-aligned to ET
    
    # --- Use the common time axis for comparison ---
    # Use Option A (ET upsampled to GT)
    t_common = t_et
    gt_common = gt_resampled
    et_common = et_data

    return gt_common, et_common, t_et

def compute_crosscorr(gt: np.ndarray, est: np.ndarray, max_lag: int = None):
    """
    Normalized cross-correlation.
    Returns lags (samples), xcorr values, and the peak lag (samples).
    """
    n = len(gt)
    if max_lag is None:
        max_lag = min(n // 2, 500)

    gt0  = gt  - gt.mean()
    est0 = est - est.mean()

    full   = np.correlate(gt0, est0, mode="full")
    center = len(full) // 2
    lags   = np.arange(-max_lag, max_lag + 1)
    xcorr  = full[center - max_lag : center + max_lag + 1]

    norm = np.sqrt((gt0 ** 2).mean() * (est0 ** 2).mean()) * n
    if norm > 0:
        xcorr = xcorr / norm

    peak_lag = int(lags[np.argmax(xcorr)])
    return lags, xcorr, peak_lag

def apply_lag_correction(gt: np.ndarray, est: np.ndarray, peak_lag: int):
    """
    Shift signals by peak_lag samples so they are time-aligned, then
    trim both to the overlapping region.

    Convention (matches np.correlate 'full' mode):
      peak_lag > 0  →  est is ahead of gt  →  drop first |lag| samples of est
      peak_lag < 0  →  est is behind gt    →  drop first |lag| samples of gt
    """
    if peak_lag == 0:
        return gt.copy(), est.copy()

    if peak_lag > 0:
        gt_out  = gt[peak_lag:]
        est_out = est[:len(gt_out)]
    else:
        lag     = abs(peak_lag)
        est_out = est[lag:]
        gt_out  = gt[:len(est_out)]

    n = min(len(gt_out), len(est_out))
    return gt_out[:n], est_out[:n]

def compute_nrmse(gt: np.ndarray, est: np.ndarray) -> float:
    """Eq. 25 of Xiong et al. 2025: ||est - gt||_2 / ||gt||_2"""
    denom = np.linalg.norm(gt)
    return float(np.linalg.norm(est - gt) / denom) if denom > 0 else np.inf

def downsample_to(signal, fs_source, fs_target):
    """Properly downsample signal from fs_source to fs_target."""
    frac = Fraction(fs_target / fs_source).limit_denominator(1000)
    return resample_poly(signal, up=frac.numerator, down=frac.denominator)
