import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from scipy.signal.windows import kaiser  # Updated import path
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

from eval_plots import plot_pearson, plot_nrmse, plot_accuracy, plot_nrmse_pdf, plot_pearson_pdf, export_csv, plot_signal_comparison, plot_cir_distribution, plot_signal_comparison, plot_iq_analysis, plot_iq_and_estimation, plot_mag_phase_stacked, plot_mag_phase_proj_stacked
from plot_supports import plot_pca_downsampling_analysis, plot_packet_drops
from sample_details import ANALYSE_SAMPLE, FILE_LIST
from pre_processing_support import cir_remove_outliers, export_packets_to_csv
from csi_processing_support import indexing_csi_info, prepare_csi_for_cir, interpolate_csi
from signal_processing_fun import pca_iq_projection, perform_CIR_get_peak_overtime, perform_pre_processing, get_bpm, hampel_filter, auto_clean_complex_impulses
from timestamps_eval import calculate_packet_drops_from_timestamps, normalize_timestamps, locate_packet_drops
from evaluation_support_funs import evaluate_alignment, perform_normalization, perform_resampling, compute_crosscorr, apply_lag_correction, compute_nrmse, downsample_to, normalize_signal

COMPARE_ENABLED = True

PLOT_SAMPLING_1 = True
PLOT_SAMPLING = False
SAMPLE_COUNT = 1 
PACKET_DROP_ANALYSIS = False
PLOT_BPM = False
PLOT_IQ_SAMPLE = False
DOWN_SAMPLING_TEST_ENABLED = False
DOWN_SAMPLE_TEST_STEP = 5


MEASUREMENTS_ROOT_FOLDER = "Measurement_readings"
MOCAP_MEASUREMENT_DIRECTORY = f"{MEASUREMENTS_ROOT_FOLDER}/Mocap"
OPENWIFI_MEASUREMENT_DIRECTORY = f"{MEASUREMENTS_ROOT_FOLDER}/Openwifi"


def get_openwifi_samples(openwifi_file, direction, distance):
    openwifi_log = sio.loadmat(openwifi_file)

    # Extract the CSI and corresponding timestamps from the openwifi log file
    timestamps = openwifi_log["timestamp"].flatten()
    channel_csi = openwifi_log["csi"] # Currently its in the shape (1200, 56), each row providing the csi
    channel_csi_T = channel_csi.T 

    # clean_csi, clean_timestamp = remove_outliers(channel_csi_T, timestamps)

    # non_interpolated_csi_64 = indexing_csi_info(clean_csi, False)
    non_interpolated_csi_64 = indexing_csi_info(channel_csi_T, False)
    # interpolated_csi_64 = interpolate_csi(non_interpolated_csi_64, False)
    interpolated_csi_64 = prepare_csi_for_cir(non_interpolated_csi_64, False)
    
    iocir = perform_CIR_get_peak_overtime(interpolated_csi_64)

    clean_cir, clean_timestamp = cir_remove_outliers(iocir, timestamps)
    # export_packets_to_csv(clean_cir, clean_timestamp)
    # hampel_clean_cir, _ = hampel_filter(clean_cir)
    # impulse_clean_cir = auto_clean_complex_impulses(clean_cir, )

    if PACKET_DROP_ANALYSIS:
        # calculate_packet_drops_from_timestamps(clean_timestamp)
        drop_report = locate_packet_drops(clean_timestamp)
        plot_packet_drops(clean_timestamp, drop_report, distance)

    final_ts, sampling_frq = normalize_timestamps(clean_timestamp)
    # impulse_clean_cir = auto_clean_complex_impulses(clean_cir, final_ts)

    # filtered_cir = perform_pre_processing(clean_cir, final_ts, sampling_frq)
    filtered_cir = perform_pre_processing(clean_cir, final_ts, sampling_frq)



    # data_shifted = filtered_cir * -1j
    data_for_projection = filtered_cir

    h_pca_proj, pca_info = pca_iq_projection(data_for_projection, direction) 
    # h_pca_proj_2 = perform_pre_processing(h_pca_proj, final_ts, sampling_frq)
    # h_pca_proj_bnr, pca_info_bnr = pca_iq_Bnr_based_projection(data_for_projection, sampling_frq, direction)
    
    # plot_iq_pca(None, pca_info, "IQ Constellation and PCA Extracted")

    # plot_constellation(data_for_projection, "Raw IQ Samples")
    if PLOT_IQ_SAMPLE:
        # plot_iq_analysis(data_for_projection, h_pca_proj, final_ts, save_path="./Figures/iq_analysis.png", suptitle=f"Waveform Analysis of Sample at {distance}cm")
        t_sig = np.linspace(0, final_ts, len(np.abs(filtered_cir)), endpoint=False)
        # plot_mag_phase_stacked(t_sig, np.abs(filtered_cir), np.unwrap(np.angle(filtered_cir)), 18, save_path=f"Figures/fig_mag_phase_complimentary.png")
        plot_mag_phase_proj_stacked(t_sig, np.abs(filtered_cir), -np.unwrap(np.angle(filtered_cir)), h_pca_proj, 38, save_path=f"Figures/fig_mag_phase_proj_body_change.png")
    # plot_iq_analysis(data_for_projection, h_pca_proj_2, final_ts)

    # return  h_pca_proj, final_ts, sampling_frq
    # return  np.abs(filtered_cir), final_ts, sampling_frq
    return (h_pca_proj, np.abs(filtered_cir), np.unwrap(np.angle(filtered_cir)), data_for_projection),final_ts, sampling_frq

def evaluate_with_ground_truth(openwifi_samples, gt_sample, sample_freq, duration, phase_direction, mag_direction):

    pca_projected_et = openwifi_samples[0]
    mag_et = openwifi_samples[1]
    phase_et = openwifi_samples[2]
    
    comapre_gt, compare_proj_et, compare_ts = perform_resampling(gt_sample, duration, pca_projected_et)

    if phase_direction == 0:
        phase_et = -phase_et

    if mag_direction == 0:
        mag_et = -mag_et

    # 5. Cross-correlation (always computed on pre-shift signals)
    lags, xcorr, peak_lag_proj = compute_crosscorr(comapre_gt, compare_proj_et)
    peak_lag_ms = (peak_lag_proj / 50) * 1000.0

    lags, xcorr, peak_lag_mag = compute_crosscorr(comapre_gt, mag_et)
    peak_lag_ms = (peak_lag_proj / 50) * 1000.0

    lags, xcorr, peak_lag_phase = compute_crosscorr(comapre_gt, phase_et)
    peak_lag_ms = (peak_lag_proj / 50) * 1000.0
    # 6. Lag correction — shift then re-normalize to keep z-score valid
    if peak_lag_proj != 0:
        gt_shifted_proj, proj_est_shifted = apply_lag_correction(comapre_gt, compare_proj_et, peak_lag_proj)
    else:
        gt_shifted_proj = comapre_gt
        proj_est_shifted = compare_proj_et

    if peak_lag_mag != 0:
        gt_shifted_mag, mag_est_shifted = apply_lag_correction(comapre_gt, mag_et, peak_lag_mag)
    else:
        gt_shifted_mag = comapre_gt
        mag_est_shifted = compare_proj_et

    if peak_lag_phase != 0:
        gt_shifted_phase, phase_est_shifted = apply_lag_correction(comapre_gt, phase_et, peak_lag_phase)
    else:
        gt_shifted_phase = comapre_gt
        phase_est_shifted = phase_et

        # gt_shifted, mag_est_shifted = apply_lag_correction(comapre_gt, mag_et, peak_lag)
    #     gt_shifted, phase_est_shifted = apply_lag_correction(comapre_gt, phase_et, peak_lag)
    #     t_shifted = np.arange(len(gt_shifted)) / sample_freq
    # else:
    #     gt_shifted = comapre_gt
    #     proj_est_shifted = compare_proj_et
    #     mag_est_shifted = mag_et
    #     phase_est_shifted = phase_et
    #     t_shifted = compare_ts

    # if phase_direction == 0:
    #     phase_est_shifted = -phase_est_shifted

    # if mag_direction == 0:
    #     mag_est_shifted = -mag_est_shifted

    n = min(len(gt_shifted_mag), len(gt_shifted_phase), len(gt_shifted_proj), len(proj_est_shifted), len(mag_est_shifted), len(phase_est_shifted))
    gt_shifted_mag = gt_shifted_mag[:n]
    gt_shifted_phase = gt_shifted_phase[:n]
    gt_shifted_proj = gt_shifted_proj[:n]
    proj_est_shifted = proj_est_shifted[:n]
    mag_est_shifted = mag_est_shifted[:n]
    phase_est_shifted = phase_est_shifted[:n]
    t_shifted = np.arange(len(gt_shifted_mag)) / sample_freq

        
    Est_pks, GT_BPM = get_bpm(gt_sample, 100, PLOT_BPM)

    #Estimating breathing from various method:
    Est_pks, proj_Est_bpm = get_bpm(proj_est_shifted, sample_freq, PLOT_BPM)
    Est_pks, mag_Est_bpm = get_bpm(mag_est_shifted, sample_freq, PLOT_BPM)
    Est_pks, phase_Est_bpm = get_bpm(phase_est_shifted, sample_freq, PLOT_BPM)

    #calcuclating the acc in each method:
    acc_bpm_proj = 100 * (1 - (np.abs(GT_BPM - proj_Est_bpm) / GT_BPM))
    acc_bpm_mag = 100 * (1 - (np.abs(GT_BPM - mag_Est_bpm) / GT_BPM))
    acc_bpm_phase = 100 * (1 - (np.abs(GT_BPM - phase_Est_bpm) / GT_BPM))
    
    #calculating the NRMSE in each case:
    nrmse_val_proj = compute_nrmse(gt_shifted_proj, proj_est_shifted)
    nrmse_val_mag = compute_nrmse(gt_shifted_mag, mag_est_shifted)
    nrmse_val_phase = compute_nrmse(gt_shifted_phase, phase_est_shifted)

    #calculating the pearson correlation in each case:
    # print("Alignement check: Proj")
    proj_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_shifted_proj, proj_est_shifted, sample_freq)
    # print("Alignement check: Mag")
    mag_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_shifted_mag, mag_est_shifted, sample_freq)
    # print("Alignement check: Phase")
    phase_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_shifted_phase, phase_est_shifted, sample_freq)
    

    #if enabled plot the estimated waveform with the Ground truth
    if PLOT_SAMPLING_1:
        # plot_mag_phase_stacked(t_shifted, mag_est_shifted, phase_est_shifted, 18, save_path=f"Figures/fig_mag_phase_complimentary.png")
        plot_signal_comparison(t_shifted, gt_shifted_proj, proj_est_shifted, nrmse_val_proj, proj_pearson)
        # plot_signal_comparison(t_shifted, gt_shifted_mag, mag_est_shifted, nrmse_val_mag, mag_pearson)
        # plot_signal_comparison(t_shifted, gt_shifted_phase, phase_est_shifted, nrmse_val_phase, phase_pearson)

        # plt.plot(t_shifted, gt_shifted_mag, label='GT')
        # # plt.plot(t_shifted, proj_est_shifted, label='ET_Proj')
        # plt.plot(t_shifted, mag_est_shifted, label='ET_Mag')
        # # plt.plot(t_shifted, phase_est_shifted, label='ET_phase')
        # plt.xlabel('Time (s)')  # Now clearly in seconds
        # plt.ylabel('Normalized')  
        # plt.legend()
        # plt.title(f"Ground Truth and Magnitude Estimated Signal")
        
        # # Add NRMSE annotation to the plot
        # plt.text(0.02, 0.05, f'NRMSE = {nrmse_val_mag:.4f}', 
        #         transform=plt.gca().transAxes,
        #         verticalalignment='bottom',
        #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        # plt.text(0.8, 0.05, f'Pearson = {mag_pearson:.4f}', 
        #         transform=plt.gca().transAxes,
        #         verticalalignment='bottom',
        #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        # plt.show()

        # plt.plot(t_shifted, gt_shifted_proj, label='GT')
        # plt.plot(t_shifted, proj_est_shifted, label='ET_Proj')
        # plt.xlabel('Time (s)')  # Now clearly in seconds
        # plt.ylabel('Normalized')  
        # plt.legend()
        # plt.title(f"Ground Truth and PCA Projection Estimated Signal")
        
        # # Add NRMSE annotation to the plot
        # plt.text(0.02, 0.05, f'NRMSE = {nrmse_val_proj:.4f}', 
        #         transform=plt.gca().transAxes,
        #         verticalalignment='bottom',
        #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        # plt.text(0.8, 0.05, f'Pearson = {proj_pearson:.4f}', 
        #         transform=plt.gca().transAxes,
        #         verticalalignment='bottom',
        #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        # plt.show()

        # plt.plot(t_shifted, gt_shifted_phase, label='GT')        
        # plt.plot(t_shifted, phase_est_shifted, label='ET_phase')
        # plt.xlabel('Time (s)')  # Now clearly in seconds
        # plt.ylabel('Normalized')  
        # plt.legend()
        # plt.title(f"Ground Truth and Phase Estimated Signal")
        
        # # Add NRMSE annotation to the plot
        # plt.text(0.02, 0.05, f'NRMSE = {nrmse_val_phase:.4f}', 
        #         transform=plt.gca().transAxes,
        #         verticalalignment='bottom',
        #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        # plt.text(0.8, 0.05, f'Pearson = {phase_pearson:.4f}', 
        #         transform=plt.gca().transAxes,
        #         verticalalignment='bottom',
        #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        # plt.show()

    # print(f"Breathing Rate GT = {GT_BPM:0.3f}, ET={Est_bpm:0.3f}, Accuracy = {acc_bpm:0.3f}, sampling_freq = {sample_freq:0.3f}")
    # print(f"Normalized Mean = {nrmse_val_proj:0.3f}, sampling_freq = {sample_freq:0.3f}")
    
    nrmse_data = {
        "sampling_rate":sample_freq,
        
        # NRMSE calculations
        "nrmse_proj":nrmse_val_proj,
        "nrmse_mag":nrmse_val_mag,
        "nrmse_phase":nrmse_val_phase,

        # Pearson correlation    
        "pearson_proj":proj_pearson,
        "pearson_mag":mag_pearson,
        "pearson_phase":phase_pearson,
        
        # Accuracy bpm
        "acc_bpm_proj":acc_bpm_proj,
        "acc_bpm_mag":acc_bpm_mag,
        "acc_bpm_phase":acc_bpm_phase
    }

    print_result(nrmse_data)
    # [t_shifted, gt_shifted_proj, proj_est_shifted, nrmse_val_proj, proj_pearson]
    [t_shifted, gt_shifted_phase, phase_est_shifted, nrmse_val_phase, phase_pearson]
    return  nrmse_data, [t_shifted, gt_shifted_mag, mag_est_shifted, nrmse_val_mag, mag_pearson]

def downsample_evaluation(samples, sample_freq, duration, freq_step_size, phase_direction, mag_direction):

    downsample_evaluation_report = []
    
    pca_projected_et = samples[0]
    mag_et = samples[1]
    phase_et = samples[2]
    gt = samples[3]
    comapre_gt, compare_proj_et, compare_ts = perform_resampling(gt, duration, pca_projected_et)
    mag_et, compare_proj_et, compare_ts = perform_resampling(mag_et, duration, pca_projected_et)
    phase_et, compare_proj_et, compare_ts = perform_resampling(phase_et, duration, pca_projected_et)

    # 5. Cross-correlation (always computed on pre-shift signals)
    lags, xcorr, peak_lag = compute_crosscorr(comapre_gt, compare_proj_et)
    peak_lag_ms = (peak_lag / 50) * 1000.0

    # 6. Lag correction — shift then re-normalize to keep z-score valid
    if peak_lag != 0:
        gt_shifted, proj_est_shifted = apply_lag_correction(comapre_gt, compare_proj_et, peak_lag)
        gt_shifted, mag_est_shifted = apply_lag_correction(comapre_gt, mag_et, peak_lag)
        gt_shifted, phase_est_shifted = apply_lag_correction(comapre_gt, phase_et, peak_lag)
        t_shifted = np.arange(len(gt_shifted)) / sample_freq
    else:
        gt_shifted = comapre_gt
        proj_est_shifted = compare_proj_et
        mag_est_shifted = mag_et
        phase_est_shifted = phase_et
        t_shifted = compare_ts

    # print(f"Len gt - {len(gt_shifted)}, len PCA - {len(proj_est_shifted)}Len mag - {len(mag_est_shifted)}, Len phase - {len(phase_est_shifted)}")
    if phase_direction == 0:
        phase_est_shifted = -phase_est_shifted

    if mag_direction == 0:
        mag_est_shifted = -mag_est_shifted

    Est_pks, GT_BPM = get_bpm(gt, 100, PLOT_BPM)
    # print(f"Freq_GT = {GT_BPM}")
    
    base_freq = int(sample_freq)
    test_freq = base_freq - freq_step_size

    while test_freq > 4: 
        # print(f"evaluating freq - {test_freq}")      
        gt_ds = downsample_to(gt_shifted, sample_freq, test_freq)
        pca_et_ds = downsample_to(proj_est_shifted, sample_freq, test_freq)
        mag_et_ds = downsample_to(mag_est_shifted, sample_freq, test_freq)
        phase_et_ds = downsample_to(phase_est_shifted, sample_freq, test_freq)
        t_ds = np.arange(len(mag_et_ds)) / test_freq

        Est_pks, proj_Est_bpm = get_bpm(pca_et_ds, test_freq, PLOT_BPM)
        # print(f"Freq_proj = {proj_Est_bpm}")
        Est_pks, mag_Est_bpm = get_bpm(mag_et_ds, test_freq, PLOT_BPM)
        Est_pks, phase_Est_bpm = get_bpm(phase_et_ds, test_freq, PLOT_BPM)
             
        #calcuclating the acc in each method:
        acc_bpm_proj = 100 * (1 - (np.abs(GT_BPM - proj_Est_bpm) / GT_BPM))
        # print(f"acc = {acc_bpm_proj}")
        acc_bpm_mag = 100 * (1 - (np.abs(GT_BPM - mag_Est_bpm) / GT_BPM))
        acc_bpm_phase = 100 * (1 - (np.abs(GT_BPM - phase_Est_bpm) / GT_BPM))
        
        #calculating the NRMSE in each case:
        nrmse_val_proj = compute_nrmse(gt_ds, pca_et_ds)
        nrmse_val_mag = compute_nrmse(gt_ds, mag_et_ds)
        nrmse_val_phase = compute_nrmse(gt_ds, phase_et_ds)

        #calculating the pearson correlation in each case:
        # print("Alignement check: Proj")
        proj_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_ds, pca_et_ds, test_freq)
        # print("Alignement check: Mag")
        mag_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_ds, mag_et_ds, test_freq)
        # print("Alignement check: Phase")
        phase_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_ds, phase_et_ds, test_freq)
        

        # print(f"Breathing Rate GT = {GT_BPM:0.3f}, ET={Est_bpm:0.3f}, Accuracy = {acc_bpm:0.3f}, sampling_freq = {test_freq:0.3f}")
        # print(f"Normalized Mean = {nrmse_val:0.3f}, sampling_freq = {test_freq:0.3f}")
        
        nrmse_data = {
            "sampling_rate":test_freq,
            
            # NRMSE calculations
            "nrmse_proj":nrmse_val_proj,
            "nrmse_mag":nrmse_val_mag,
            "nrmse_phase":nrmse_val_phase,

            # Pearson correlation    
            "pearson_proj":proj_pearson,
            "pearson_mag":mag_pearson,
            "pearson_phase":phase_pearson,
            
            # Accuracy bpm
            "acc_bpm_proj":acc_bpm_proj,
            "acc_bpm_mag":acc_bpm_mag,
            "acc_bpm_phase":acc_bpm_phase
        }

        downsample_evaluation_report.append(nrmse_data)
        
        if PLOT_SAMPLING:
            plt.plot(t_shifted, gt_shifted, label='GT')
            plt.plot(t_shifted, proj_est_shifted, label='ET_Proj')
            plt.plot(t_shifted, mag_est_shifted, label='ET_Mag')
            plt.plot(t_shifted, phase_est_shifted, label='ET_phase')
            plt.xlabel('Time (s)')  # Now clearly in seconds
            plt.ylabel('Normalized Magnitude')  
            plt.legend()
            plt.title(f"Ground Truth and Estimated Signal (Sampling Freq = {test_freq})")
            
            # Add NRMSE annotation to the plot
            plt.text(0.02, 0.05, f'NRMSE = {nrmse_val_proj:.4f}', 
                    transform=plt.gca().transAxes,
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            plt.text(0.1, 0.05, f'Pearson = {proj_pearson:.4f}', 
                    transform=plt.gca().transAxes,
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            plt.show()
        
        
        test_freq = test_freq - freq_step_size
        # test_freq = 0
    
    return downsample_evaluation_report



def print_result(report):
    print("-------------------------------------------")
    print("Evaluation: Proj")
    print(f"NRMSE             : {report["nrmse_proj"]:.4f}")
    print(f"Pearson           : {report["pearson_proj"]:.4f}")
    print(f"Breathing Acc     : {report["acc_bpm_proj"]:.4f}")
    print("-------------------------------------------")
    print("Evaluation: Mag")
    print(f"NRMSE             : {report["nrmse_mag"]:.4f}")
    print(f"Pearson           : {report["pearson_mag"]:.4f}")
    print(f"Breathing Acc     : {report["acc_bpm_mag"]:.4f}")
    print("-------------------------------------------")
    print("Evaluation: Phase")
    print(f"NRMSE             : {report["nrmse_phase"]:.4f}")
    print(f"Pearson           : {report["pearson_phase"]:.4f}")
    print(f"Breathing Acc     : {report["acc_bpm_phase"]:.4f}")


def perform_analysis():
    EVAL_RESULTS = []
    PLOT_DATA = []
    for comapre_sample in FILE_LIST:
        
        if comapre_sample["mocap"] not in ANALYSE_SAMPLE:
            continue

        eval_result_of_sample = []
        
        # print(f"Mocap Sample = {comapre_sample["mocap"]}, Openwifi Sample = {comapre_sample["openwifi"]}")
        print("=================================================================================")
        print(f"Performance Evaluation : Distance of the subject - {comapre_sample["distance"]}cm")
        print(f"Distance of the subject - {comapre_sample["distance"]}cm")
        print(f"Sample ID - {comapre_sample["mocap"]}")
        # Load Motion Data
        mocap_capture_id = comapre_sample["mocap"]
        mat_m = sio.loadmat(f"{MOCAP_MEASUREMENT_DIRECTORY}/{mocap_capture_id}.mat", squeeze_me=True, struct_as_record=False)
        y_motion =abs(mat_m[f'qtm_{mocap_capture_id}'].Trajectories.Labeled.Data[1])

        openwifi_file = f"{OPENWIFI_MEASUREMENT_DIRECTORY}/{comapre_sample["openwifi"]}"
        openwifi_samples, sample_duration, sample_freq = get_openwifi_samples(openwifi_file, comapre_sample["projection_direction"], comapre_sample["distance"])
        print(f"Sample Duration = {sample_duration:.2f}s")
        print(f"Sample Freq = {sample_freq:.2f}Hz")
        
        pca_projected_et = openwifi_samples[0]
        mag_et = openwifi_samples[1]
        phase_et = openwifi_samples[2]
        
        if COMPARE_ENABLED:
            # y_norm = perform_normalization(y_motion)
            filtered_y_norm = perform_pre_processing(y_motion, sample_duration, 100)      
            # y_norm = perform_normalization(filtered_y_norm)
            # proj_norm = perform_normalization(pca_projected_et)
            # mag_et_norm = perform_normalization(mag_et)
            # phase_et_norm = perform_normalization(phase_et)

            y_norm = normalize_signal(filtered_y_norm)
            proj_norm = normalize_signal(pca_projected_et)
            mag_et_norm = normalize_signal(mag_et)
            phase_et_norm = normalize_signal(phase_et)

            # results = evaluate_with_ground_truth((proj_norm, mag_et_norm, phase_et_norm), filtered_y_norm, sample_freq, sample_duration, comapre_sample["phase_direction"], comapre_sample["mag_direction"])
            results, data_for_plot = evaluate_with_ground_truth((proj_norm, mag_et_norm, phase_et_norm), y_norm, sample_freq, sample_duration, comapre_sample["phase_direction"], comapre_sample["mag_direction"])
            eval_result_of_sample.append(results)

            if DOWN_SAMPLING_TEST_ENABLED:
                downsample_result = downsample_evaluation((proj_norm, mag_et_norm, phase_et_norm, y_norm), sample_freq, sample_duration, DOWN_SAMPLE_TEST_STEP, comapre_sample["phase_direction"], comapre_sample["mag_direction"])
                for result in downsample_result:
                    eval_result_of_sample.append(result)

            report = {
                "distance": comapre_sample["distance"],
                "sample_id": comapre_sample["mocap"],
                "results": eval_result_of_sample
            }
            EVAL_RESULTS.append(report)
            data_for_plot.append(comapre_sample["distance"])
            PLOT_DATA.append(data_for_plot)

            if PLOT_SAMPLING_1:
                t_shifted = data_for_plot[0]
                gt_sh = data_for_plot[1] 
                mag_est = data_for_plot[2]
                nrmse_val = data_for_plot[3]
                pearson = data_for_plot[4]
                # plot_iq_and_estimation(openwifi_samples[3], t_shifted, gt_sh, mag_est, nrmse_val, pearson)
    
    return EVAL_RESULTS, PLOT_DATA

def raw_csi_analysis():
    sample_count = 1
    for analyse_sample in FILE_LIST:
        if analyse_sample["mocap"] not in ANALYSE_SAMPLE:
            continue
        openwifi_file = f"{OPENWIFI_MEASUREMENT_DIRECTORY}/{analyse_sample["openwifi"]}"
    # openwifi_file = f"{OPENWIFI_MEASUREMENT_DIRECTORY}/csi_info_20_apr_001_50Hz.mat"
    # openwifi_samples, sample_duration, sample_freq = get_openwifi_samples(openwifi_file, comapre_sample["projection_direction"])
    # print(f"Sample Duration = {sample_duration:.2f}s")

    # openwifi_file = analyse_sample["openwifi"]
        openwifi_log = sio.loadmat(openwifi_file)
        
        # Extract the CSI and corresponding timestamps from the openwifi log file
        timestamps = openwifi_log["timestamp"].flatten()
        channel_csi = openwifi_log["csi"] # Currently its in the shape (1200, 56), each row providing the csi
        channel_csi_T = channel_csi.T 

        non_interpolated_csi_64 = indexing_csi_info(channel_csi_T, False)
        # interpolated_csi_64 = interpolate_csi(non_interpolated_csi_64, False)
        interpolated_csi_64 = prepare_csi_for_cir(non_interpolated_csi_64, False)

        iocir = perform_CIR_get_peak_overtime(interpolated_csi_64)

        amp_mean = np.mean(np.abs(channel_csi_T), axis=0)
        # print(amp_mean[0])
        # print(amp_mean[0])

        amp_cir = np.abs(iocir)

        plot_cir_distribution(amp_cir, save_path=f"Figures/fig_cir_distribution_sample_{sample_count}.png")

    
    # # 1. DEFINE YOUR THRESHOLD (Based on your plots, 200 is completely safe!)
    # CUTOFF_THRESHOLD = 100.0
    
    # # Separate the values for plotting custom colors
    # corrupted_packets = amp_cir[amp_cir < CUTOFF_THRESHOLD]
    # valid_packets = amp_cir[amp_cir >= CUTOFF_THRESHOLD]

    # # Find packets below threshold
    # low_mask = amp_cir < CUTOFF_THRESHOLD
    # low_indices = np.where(low_mask)[0]
    # # low_indices = amp_cir >= CUTOFF_THRESHOLD
    # print("Packets with low amlpitude:")
    # for idx in low_indices:
    #     print(f"  packet idx={idx}  timestamp={timestamps[idx]}  cir_amp={amp_cir[idx]:.2f}")
    # # 2. Setup the Plot
    # fig, ax = plt.subplots(figsize=(12, 6))

    # # Define custom matching bin ranges so the bars look clean
    # bins = np.linspace(0, np.max(amp_cir), 60)

    # # Plot the corrupted packets in bright red
    # ax.hist(corrupted_packets, bins=bins, color='tab:red',  edgecolor='black',
    #         alpha=0.8, label='Corrupted Packets')

    # # Plot the healthy packets in your original blue
    # ax.hist(valid_packets, bins=bins, color='tab:blue', edgecolor='black',
    #         alpha=0.7, label='Valid Packets')

    # # 3. Styling and Labels
    # ax.set_title(f"Distribution of CIR amplitude",
    #             fontsize=14, fontweight='bold')
    # ax.set_xlabel("CSI Mean Amplitude", fontsize=12)
    # ax.set_ylabel("Count / Frequency",  fontsize=12)
    # ax.grid(True, linestyle='--', alpha=0.5)
    # ax.legend(loc='upper center', fontsize=11, framealpha=0.9)

    # # 4. Inset zoom into the corrupted region only ─────────────────────────────────
    # ax_inset = inset_axes(ax,
    #                     width='30%', height='45%',
    #                     loc='upper left',
    #                     bbox_to_anchor=(0.05, 0.0, 1, 1),
    #                     bbox_transform=ax.transAxes)

    # zoom_bins = np.linspace(0, CUTOFF_THRESHOLD, 30)

    # ax_inset.hist(corrupted_packets, bins=zoom_bins,
    #             color='tab:red', edgecolor='black', alpha=0.85)

    # ax_inset.set_xlim(0, CUTOFF_THRESHOLD)
    # ax_inset.set_title('Zoom: Corrupted Region', fontsize=9, fontweight='bold')
    # ax_inset.set_xlabel('CSI Amplitude', fontsize=8)
    # ax_inset.set_ylabel('Count',         fontsize=8)
    # ax_inset.tick_params(labelsize=8)
    # ax_inset.grid(True, linestyle='--', alpha=0.4)

    # # Connect inset to the corrupted region on the main plot
    # mark_inset(ax, ax_inset,
    #         loc1=1, loc2=3,
    #         fc='none', ec='grey',
    #         linewidth=1.0, linestyle='--')

    # plt.tight_layout()
    # # plt.savefig(f'Figures/fig_cir_distribution_sample_{sample_count}.png', dpi=150, bbox_inches='tight')
    # plt.show()

        sample_count = sample_count + 1


if __name__ == "__main__":
    raw_csi_analysis()
    # results, plot_data = perform_analysis()

    # plot_signal_comparison(plot_data, save_path="./Figures/fidility_over_dist_21_tap.png")

    # plot_pearson(results, save_path="./Figures/pearson_correlation_vs_distance_best_proj_values_new_lag_corr_new_norm.png")
    # plot_nrmse(results, save_path="./Figures/nrmse_vs_distance_best_proj_values_new_lag_corr_new_norm.png")
    # plot_accuracy(results, save_path="./Figures/bpm_acc_vs_distance_best_proj_values_new_lag_corr_new_norm.png")
    # plot_nrmse_pdf(results, save_path="./Figures/probability_density_NRMSE_best_proj_values_new_lag_corr_new_norm.png")
    # plot_pearson_pdf(results, save_path="./Figures/probability_density_pearson_best_proj_values_new_lag_corr_new_norm.png")
    # export_csv(results, save_path="evaluation_results.csv")
    
    # Obtain the NRMSE of each distance with base sampling rate calculated
    # plot_base_nrmse_vs_distance(results)
    # plot_nrmse_vs_sampling_rate(results)

    # The bpm estimation plots
    # plot_base_bpm_acc_vs_distance(results)
    # plot_bpm_acc_vs_sampling_rate(results)

    # plot_pca_downsampling_analysis(results, DOWN_SAMPLE_TEST_STEP)