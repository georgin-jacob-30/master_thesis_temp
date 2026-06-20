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


from breath_simulator import build_sweep
from breath_sim_plotter import (plot_pearson_sim, plot_nrmse_sim, plot_accuracy_sim,
                       plot_waveform_grid)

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

def evaluate_with_ground_truth(pca_projected_et, gt_sample, sample_freq, duration):
  
    comapre_gt, compare_proj_et, compare_ts = perform_resampling(gt_sample, duration, pca_projected_et)

    if np.corrcoef(comapre_gt, compare_proj_et)[0, 1] < 0:   # resolve PCA sign ambiguity
        compare_proj_et = -compare_proj_et
    
    # 5. Cross-correlation (always computed on pre-shift signals)
    lags, xcorr, peak_lag_proj = compute_crosscorr(comapre_gt, compare_proj_et)
    peak_lag_ms = (peak_lag_proj / 50) * 1000.0

    # 6. Lag correction — shift then re-normalize to keep z-score valid
    if peak_lag_proj != 0:
        gt_shifted_proj, proj_est_shifted = apply_lag_correction(comapre_gt, compare_proj_et, peak_lag_proj)
    else:
        gt_shifted_proj = comapre_gt
        proj_est_shifted = compare_proj_et


    n = min( len(gt_shifted_proj), len(proj_est_shifted))
    gt_shifted_proj = gt_shifted_proj[:n]
    proj_est_shifted = proj_est_shifted[:n]
    t_shifted = np.arange(len(gt_shifted_proj)) / sample_freq

        
    Est_pks, GT_BPM = get_bpm(gt_sample, 100, PLOT_BPM)

    #Estimating breathing from various method:
    Est_pks, proj_Est_bpm = get_bpm(proj_est_shifted, sample_freq, PLOT_BPM)

    #calcuclating the acc in each method:
    acc_bpm_proj = 100 * (1 - (np.abs(GT_BPM - proj_Est_bpm) / GT_BPM))
    
    #calculating the NRMSE in each case:
    nrmse_val_proj = compute_nrmse(gt_shifted_proj, proj_est_shifted)

    #calculating the pearson correlation in each case:
    # print("Alignement check: Proj")
    proj_pearson, env_r, lag_ms, nrmse_scaled = evaluate_alignment(gt_shifted_proj, proj_est_shifted, sample_freq)

    #if enabled plot the estimated waveform with the Ground truth
    # if PLOT_SAMPLING_1:
        # plot_signal_comparison(t_shifted, gt_shifted_proj, proj_est_shifted, nrmse_val_proj, proj_pearson)

    nrmse_data = {
        "sampling_rate":sample_freq,
        
        # NRMSE calculations
        "nrmse_proj":nrmse_val_proj,

        # Pearson correlation    
        "pearson_proj":proj_pearson,

        # Accuracy bpm
        "acc_bpm_proj":acc_bpm_proj,
    }

    # print_result(nrmse_data)
    # [t_shifted, gt_shifted_proj, proj_est_shifted, nrmse_val_proj, proj_pearson]
    # [t_shifted, gt_shifted_phase, phase_est_shifted, nrmse_val_phase, phase_pearson]
    return  nrmse_data, [t_shifted, gt_shifted_proj, proj_est_shifted, nrmse_val_proj, proj_pearson]


def perform_analysis(Sweep_test_data):
    EVAL_RESULTS = []
    PLOT_DATA = []
    for sweep_test_sample in Sweep_test_data:
        eval_result_of_sample = []
        
        # print(f"Mocap Sample = {comapre_sample["mocap"]}, Openwifi Sample = {comapre_sample["openwifi"]}")
        print("=================================================================================")
        print(f"Performance Evaluation : Distance of the subject - {sweep_test_sample["distance"]}cm")

        # Load Motion Data
        y_motion = sweep_test_sample["y_motion"]
        clean_cir = sweep_test_sample["clean_cir"]
        final_ts = sweep_test_sample["final_ts"]
        sampling_frq = sweep_test_sample["sampling_frq"]

        filtered_cir = perform_pre_processing(clean_cir, final_ts, sampling_frq)
        data_for_projection = filtered_cir

        h_pca_proj, pca_info = pca_iq_projection(data_for_projection, 0) 
        # if PLOT_IQ_SAMPLE:
        #     # plot_iq_analysis(data_for_projection, h_pca_proj, final_ts, save_path="./Figures/iq_analysis.png", suptitle=f"Waveform Analysis of Sample at {distance}cm")
        #     t_sig = np.linspace(0, final_ts, len(np.abs(filtered_cir)), endpoint=False)
        #     # plot_mag_phase_stacked(t_sig, np.abs(filtered_cir), np.unwrap(np.angle(filtered_cir)), 18, save_path=f"Figures/fig_mag_phase_complimentary.png")
        #     plot_mag_phase_proj_stacked(t_sig, np.abs(filtered_cir), -np.unwrap(np.angle(filtered_cir)), h_pca_proj, 38, save_path=f"Figures/fig_mag_phase_proj_body_change.png")
        #     # plot_iq_analysis(data_for_projection, h_pca_proj_2, final_ts)

        if COMPARE_ENABLED:
            filtered_y_norm = perform_pre_processing(y_motion, final_ts, 100)      
            y_norm = normalize_signal(filtered_y_norm)
            proj_norm = normalize_signal(h_pca_proj)

            # results = evaluate_with_ground_truth((proj_norm, mag_et_norm, phase_et_norm), filtered_y_norm, sample_freq, sample_duration, comapre_sample["phase_direction"], comapre_sample["mag_direction"])
            results, data_for_plot = evaluate_with_ground_truth(proj_norm, y_norm, sampling_frq, final_ts)
            eval_result_of_sample.append(results)

            report = {
                "distance": sweep_test_sample["distance"],
                # "sample_id": comapre_sample["mocap"],
                "results": eval_result_of_sample
            }
            EVAL_RESULTS.append(report)
            data_for_plot.append(sweep_test_sample["distance"])
            PLOT_DATA.append(data_for_plot)

            if PLOT_SAMPLING_1:
                t_shifted = data_for_plot[0]
                gt_sh = data_for_plot[1] 
                mag_est = data_for_plot[2]
                nrmse_val = data_for_plot[3]
                pearson = data_for_plot[4]
                # plot_iq_and_estimation(data_for_projection, t_shifted, gt_sh, mag_est, nrmse_val, pearson)
    
    return EVAL_RESULTS, PLOT_DATA


if __name__ == "__main__":
    dists = np.arange(0.5, 10.01, 0.1)
    sweep = build_sweep(dists)
    results, plot_data = perform_analysis(sweep)

    plot_pearson_sim(results,  save_path="./breath_sim_fig/pearson_vs_distance_sim.png")
    plot_nrmse_sim(results,    save_path="./breath_sim_fig/nrmse_vs_distance_sim.png")
    plot_accuracy_sim(results, save_path="./breath_sim_fig/accuracy_vs_distance_sim.png")
    # plot_waveform_grid(plot_data, save_path="./breath_sim_fig/waveforms_vs_distance_sim.png")