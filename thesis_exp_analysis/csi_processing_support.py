import numpy as np
from scipy.interpolate import interp1d

def indexing_csi_info(channel_csi_timesample, valid_csi_56):
    """
    The csi information stored in the file is of the indexes:
    [-28, -27,  ... -1, 1, .. , 27, 28]

    If we are using 802.11n all these are valid. But in the case of 802.11g -28, -27, 27, 28 are not valid.
    The type of packet has to identified from "valid_csi_56"

    valid_csi_56 0 true : 802.11n packet.

    This function is focused on converting this to 64 subcarrier indexs as required for the ifft function
    [0, 1,2, 31, -32, -31, ...., -1]
    """
    
    CSI_POSITIVE_START_INDEX = 28
    CSI_POSITIVE_END_INDEX = 54
    CSI_NEGATIVE_START_INDEX = 2
    CSI_NEGATIVE_END_INDEX = 28

    FFT_CSI_POSITIVE_START_INDEX = 1
    FFT_CSI_POSITIVE_END_INDEX = 27
    FFT_CSI_NEGATIVE_START_INDEX = 38
    FFT_CSI_NEGATIVE_END_INDEX = 64

    # Access only valid information from the csi, set the indices properly according to the flag.
    if valid_csi_56:
        CSI_POSITIVE_END_INDEX = 56
        CSI_NEGATIVE_START_INDEX = 0
        FFT_CSI_POSITIVE_END_INDEX = 29
        FFT_CSI_NEGATIVE_START_INDEX = 36

    # Get the number of packets (columns)
    num_packets = channel_csi_timesample.shape[1]
    
    # 1. Create an empty 64-row matrix (filled with zeros)
    # Using complex128 as CSI is usually complex (I + jQ)
    csi_ifft_matrix = np.zeros((64, num_packets), dtype=complex)

    # 2. Extract the groups from the input
    neg_subcarriers = channel_csi_timesample[CSI_NEGATIVE_START_INDEX:CSI_NEGATIVE_END_INDEX, :]  # Indices -28 to -1
    pos_subcarriers = channel_csi_timesample[CSI_POSITIVE_START_INDEX:CSI_POSITIVE_END_INDEX, :]  # Indices 1 to 28



    # 3. Map to FFT order: [0, 1...31, -32...-1]
    # Positive subcarriers go to rows 1 through 28
    csi_ifft_matrix[FFT_CSI_POSITIVE_START_INDEX:FFT_CSI_POSITIVE_END_INDEX, :] = pos_subcarriers
    # Negative subcarriers go to the end of the array (rows 36 to 63)
    # This corresponds to indices -28 to -1
    csi_ifft_matrix[FFT_CSI_NEGATIVE_START_INDEX:FFT_CSI_NEGATIVE_END_INDEX, :] = neg_subcarriers
    
    return csi_ifft_matrix

def prepare_csi_for_cir(csi_fft_matrix, valid_csi_56):
    """
    Correctly patches the DC subcarrier and zero-pads the guard bands
    to prepare a (64, N) CSI matrix for a clean IFFT (CIR extraction).
    """
    # 1. Shift to linear frequency order: [-32, -31, ..., 0, ..., 31]
    linear_matrix = np.fft.fftshift(csi_fft_matrix, axes=0)
    
    # Define standard grid spacing
    x_all = np.arange(-32, 32)
    
    # Identify which indices actually contain valid measured data
    if valid_csi_56:
        # 802.11n/ac style 56-subcarrier configuration (e.g., HT20)
        data_indices = np.concatenate([np.arange(-28, 0), np.arange(1, 29)])
        active_min, active_max = -28, 28
    else:
        # 802.11a/g style 52-subcarrier configuration (Legacy Non-HT)
        data_indices = np.concatenate([np.arange(-26, 0), np.arange(1, 27)])
        active_min, active_max = -26, 26

    # Initialize a clean matrix full of zeros (This automatically handles the Guard Bands!)
    corrected_linear_matrix = np.zeros_like(linear_matrix)
    
    # 2. Process each packet (column)
    for i in range(linear_matrix.shape[1]):
        # Extract the valid measured CSI values
        y_known = linear_matrix[np.isin(x_all, data_indices), i]
        
        # Patch ONLY the DC gap (index 0) using its immediate neighbors
        # We separate real and imaginary parts to ensure clean calculation
        f_re = interp1d(data_indices, y_known.real, kind='linear')
        f_im = interp1d(data_indices, y_known.imag, kind='linear')
        
        # Reconstruct the entire ACTIVE band (e.g., [-26 to 26] or [-28 to 28])
        # This fills in the DC gap at 0 seamlessly
        active_range = np.arange(active_min, active_max + 1)
        active_signal = f_re(active_range) + 1j * f_im(active_range)
        
        # Map the active band back into our zeroed 64-point grid
        # Guard bands outside this range remain perfectly zeroed.
        grid_mask = np.isin(x_all, active_range)
        corrected_linear_matrix[grid_mask, i] = active_signal

    # 3. Shift back to standard FFT order [0, 1, ..., 63] before IFFT
    final_csi = np.fft.ifftshift(corrected_linear_matrix, axes=0)
    
    return final_csi

def interpolate_csi(csi_fft_matrix, valid_csi_56):
    """
    Interpolates a (64, N) CSI matrix in linear frequency order.
    """
    # 1. Shift to linear order: [-32, -31, ..., 0, ..., 31]
    linear_matrix = np.fft.fftshift(csi_fft_matrix, axes=0)
    
    # Create the x-axis (subcarrier indices)
    x_all = np.arange(-32, 32)
    
    # Identify which indices actually have data (non-zero)
    if valid_csi_56:
        data_indices = np.concatenate([np.arange(-28, 0), np.arange(1, 29)])
    else:
        data_indices = np.concatenate([np.arange(-26, 0), np.arange(1, 27)])
    
    # 2. Interpolate each packet (column)
    interpolated_matrix = np.zeros_like(linear_matrix)
    
    for i in range(linear_matrix.shape[1]):
        y_known = linear_matrix[np.isin(x_all, data_indices), i]
        
        # Use a spline or linear interpolation
        # 'kind' can be 'linear', 'quadratic', or 'cubic'
        # Approach - 1
        f = interp1d(data_indices, y_known, kind='linear', fill_value="extrapolate")
        # Fill the entire range [-28, 28] or even [-32, 31]
        interpolated_matrix[:, i] = f(x_all)
        
    # 3. Shift back to FFT order [0, 1, ... -1]
    final_csi = np.fft.ifftshift(interpolated_matrix, axes=0)
    
    return final_csi
