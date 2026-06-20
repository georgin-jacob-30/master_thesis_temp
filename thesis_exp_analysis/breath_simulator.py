"""
Simulated WiFi two-path breathing signal generator
===================================================

Produces the two arrays your existing pipeline needs, per subject distance:

    clean_cir   complex CIR-tap time series  @ FS_CSI  (feeds perform_pre_processing -> pca_iq_projection)
    y_motion    real chest displacement (mm) @ FS_MOCAP (feeds perform_pre_processing(..., 100))

Physics
-------
Tx and Rx are fixed (direct separation Ds), so the LoS phasor is constant.
The subject sits at distance Dd from the link; the chest reflection is a ROUND TRIP
(Tx -> chest -> Rx), i.e. the Friis path-loss equation applied to both legs:

    a_los  = C / Ds              (one-way Friis, fixed)
    a_nlos = rho * (C / Dd)**2   (two-way / radar form, sweeps with distance)
    C      = sqrt(Pt*Gt*Gr) * lambda / (4*pi)

Breathing x(t) = A*sin(2*pi*f_b*t) modulates the reflected path. Its effect on
amplitude is negligible (mm vs metres) but on phase it is the signal:

    phase swing = (4*pi/lambda) * A     (round-trip factor)

At 2.4 GHz, lambda = 12.5 cm, so a 3 mm breath -> ~0.30 rad peak. Roughly half
the sensitivity of 5 GHz: the IQ arc is smaller, so PCA reaches its noise-floor
breakdown at a shorter distance. That is physical, not a bug.

clean_cir[k] = a_los*exp(j*phi_s)
             + a_nlos*exp(j*(phi_d - (4*pi/lambda)*x(t_k)))
             + nu[k],   nu ~ CN(0, sigma^2)

The noise floor sigma is FIXED across the sweep, so distance alone drives SNR.
Both signals carry the SAME x(t) (same f_b, same start phase) -> they stay
alignable through your resampling / lag-correction.
"""

import numpy as np

# --------------------------------------------------------------------------- #
#  Physical / system constants                                                #
# --------------------------------------------------------------------------- #
C_LIGHT   = 3e8
F_CARRIER = 2.4e9                       # 2.4 GHz
LAMBDA    = C_LIGHT / F_CARRIER         # ~0.125 m

# Tx power + antenna gains (folded into the Friis constant; only ratios matter
# because your pipeline normalises, but kept explicit so the equation is literal)
PT_DBM = 20.0
GT_DB  = 3.0
GR_DB  = 3.0

# Geometry
DS = .05                                # LoS Tx<->Rx separation, fixed [m]

# Reflection strength of the chest (radar cross-section + reflectivity, lumped)
REFLECT_AMP = 0.30                      # rho, linear amplitude reflection coeff (~ -10 dB)

# Breathing
BREATH_BPM      = 15.0
F_BREATH        = BREATH_BPM / 60.0     # Hz  (0.25 Hz)
BREATH_AMP_MM   = 20.0
BREATH_AMP_M    = BREATH_AMP_MM / 1000.0
CHEST_OFFSET_MM = 1000.0                # DC chest position so a downstream abs() is harmless

# Sampling
FS_CSI   = 50.0                         # CSI / clean_cir rate  [Hz]
FS_MOCAP = 100.0                        # mocap ground-truth rate [Hz]
DURATION = 60.0                         # seconds

# Pathloss model for the reflected path
PATHLOSS_MODE = "reflection_twoway"     # "reflection_twoway" (~1/Dd^2) or "oneway" (~1/Dd)

# Noise: fixed floor placed so PCA breaks down near BREAKDOWN_REF_M
BREAKDOWN_REF_M = 3.0                    # distance where breathing SNR ~ 1
NOISE_K         = 0.7                    # tune: <1 pushes breakdown farther, >1 nearer

# v1 keeps the CIR clean (AWGN only). Flip on later to exercise your cleaning stages.
ADD_IMPAIRMENTS = False                  # per-sample CFO/SFO phase jitter, outliers, drops

RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- #
#  Friis path loss                                                            #
# --------------------------------------------------------------------------- #
def fspl_amplitude(d):
    """Linear receive amplitude for a one-way free-space path of length d.

    Friis: Pr/Pt = Gt*Gr*(lambda/(4*pi*d))^2  ->  amplitude ~ sqrt(Pr).
    Tx power and gains are folded in; absolute scale is arbitrary (pipeline
    normalises), but the 1/d dependence is the real Friis law.
    """
    pl_db    = 20.0 * np.log10(4.0 * np.pi * d / LAMBDA)      # free-space path loss [dB]
    rx_pw_db = PT_DBM + GT_DB + GR_DB - pl_db                  # received power [dB, relative]
    return 10.0 ** (rx_pw_db / 20.0)                          # amplitude


def reflected_amplitude(Dd):
    """Amplitude of the chest-reflected component at subject distance Dd."""
    if PATHLOSS_MODE == "reflection_twoway":
        # Friis applied to both legs (out to the chest and back) -> ~1/Dd^2
        # return REFLECT_AMP * fspl_amplitude(Dd) ** 2 / fspl_amplitude(1.0)
        return fspl_amplitude(Dd) * (REFLECT_AMP * fspl_amplitude(Dd)) / fspl_amplitude(1.0)
    elif PATHLOSS_MODE == "oneway":
        return REFLECT_AMP * fspl_amplitude(Dd)
    raise ValueError(f"unknown PATHLOSS_MODE: {PATHLOSS_MODE}")


def phase_factor():
    """displacement -> phase conversion. Round trip for the reflection model."""
    return (4.0 * np.pi / LAMBDA) if PATHLOSS_MODE == "reflection_twoway" \
        else (2.0 * np.pi / LAMBDA)


# --------------------------------------------------------------------------- #
#  Fixed noise floor                                                          #
# --------------------------------------------------------------------------- #
def noise_sigma():
    """Per-component (I and Q) std of complex AWGN, fixed across the sweep.

    Anchored so the breathing arc length ~ noise spread at BREAKDOWN_REF_M.
    Arc length ~ a_nlos * phase_swing_peak.
    """
    a_nlos_ref = reflected_amplitude(BREAKDOWN_REF_M)
    arc_peak   = a_nlos_ref * phase_factor() * BREATH_AMP_M
    return NOISE_K * arc_peak


# --------------------------------------------------------------------------- #
#  Sample generator                                                           #
# --------------------------------------------------------------------------- #
def generate_sample(Dd, sigma=None, seed=None):
    """Generate one (clean_cir, y_motion, final_ts, sampling_frq) for distance Dd [m]."""
    rng = RNG if seed is None else np.random.default_rng(seed)
    if sigma is None:
        sigma = noise_sigma()

    # ---- ground-truth chest motion @ FS_MOCAP (mm, with DC offset) ----
    n_mocap  = int(round(DURATION * FS_MOCAP))
    t_mocap  = np.arange(n_mocap) / FS_MOCAP
    y_motion = CHEST_OFFSET_MM + BREATH_AMP_MM * np.sin(2.0 * np.pi * F_BREATH * t_mocap)

    # ---- complex CIR tap @ FS_CSI ----
    n_csi = int(round(DURATION * FS_CSI))
    t_csi = np.arange(n_csi) / FS_CSI
    x     = BREATH_AMP_M * np.sin(2.0 * np.pi * F_BREATH * t_csi)   # same x(t), in metres

    # static phases: LoS from Ds (fixed), reflection from Dd (rotates the arc over the sweep)
    phi_s = -2.0 * np.pi * DS / LAMBDA
    phi_d = -2.0 * np.pi * Dd / LAMBDA

    a_los  = fspl_amplitude(DS)
    a_nlos = reflected_amplitude(Dd)

    los   = a_los  * np.exp(1j * phi_s)
    nlos  = a_nlos * np.exp(1j * (phi_d - phase_factor() * x))
    noise = sigma * (rng.standard_normal(n_csi) + 1j * rng.standard_normal(n_csi))

    clean_cir = los + nlos + noise

    if ADD_IMPAIRMENTS:
        clean_cir = _apply_impairments(clean_cir, a_los, rng)

    return clean_cir, y_motion, DURATION, FS_CSI


def _apply_impairments(cir, ref_amp, rng):
    """Optional realism so cir_remove_outliers / hampel / packet-drop stages have work."""
    n = len(cir)
    # slow CFO/SFO residual: random-walk common phase
    cir = cir * np.exp(1j * np.cumsum(rng.normal(0, 0.01, n)))
    # sparse outlier taps
    idx = rng.choice(n, size=max(1, n // 200), replace=False)
    cir[idx] += ref_amp * (rng.standard_normal(len(idx)) + 1j * rng.standard_normal(len(idx)))
    # a few dropped packets (held value -> your dedup/interp should catch these)
    drop = rng.choice(n, size=max(1, n // 300), replace=False)
    cir[drop] = cir[np.maximum(drop - 1, 0)]
    return cir


def build_sweep(distances_m):
    """Return a FILE_LIST-style list of dicts, one per distance, ready for your loop."""
    sigma = noise_sigma()                      # one fixed floor for the whole sweep
    sigma = 2.24e-5   
    sweep = []
    for i, Dd in enumerate(distances_m):
        cir, y, dur, fs = generate_sample(Dd, sigma=sigma, seed=1000 + i)
        sweep.append({
            "distance":  int(round(Dd * 100)),  # cm, matching your prints
            "Dd_m":      Dd,
            "clean_cir": cir,                    # -> perform_pre_processing(clean_cir, dur, fs)
            "y_motion":  y,                      # -> perform_pre_processing(y_motion, dur, 100)
            "final_ts":  dur,
            "sampling_frq": fs,
            # SNR bookkeeping so you can sanity-check the sweep:
            "a_los":     fspl_amplitude(DS),
            "a_nlos":    reflected_amplitude(Dd),
            "arc_peak":  reflected_amplitude(Dd) * phase_factor() * BREATH_AMP_M,
            "sigma":     sigma,
        })
    return sweep


# --------------------------------------------------------------------------- #
#  Quick self-check                                                           #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    dists = np.arange(0.5, 5.01, 0.5)
    sweep = build_sweep(dists)

    print(f"carrier        : {F_CARRIER/1e9:.1f} GHz  (lambda = {LAMBDA*100:.1f} cm)")
    print(f"phase swing    : {phase_factor()*BREATH_AMP_M:.3f} rad peak "
          f"({BREATH_AMP_MM:.0f} mm breath)")
    print(f"fixed sigma    : {sweep[0]['sigma']:.4e}")
    print(f"Ds (LoS)       : {DS:.1f} m   a_los = {sweep[0]['a_los']:.4e}")
    print("-" * 62)
    print(f"{'Dd[m]':>6} {'a_nlos':>12} {'arc_peak':>12} {'arc/sigma':>12}")
    for s in sweep:
        print(f"{s['Dd_m']:6.2f} {s['a_nlos']:12.4e} {s['arc_peak']:12.4e} "
              f"{s['arc_peak']/s['sigma']:12.3f}")
    print("-" * 62)
    print("arc/sigma >> 1 : clean recovery ;  ~1 or below : PCA breakdown region")