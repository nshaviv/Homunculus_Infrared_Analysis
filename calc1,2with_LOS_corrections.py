import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# ==========================================
# Constants (Smith 2003, 2006)
# ==========================================
M_sun = 1.989e33
pc = 3.086e18
D_cm = 2300 * pc 
age_yr = 160.0 # time of movement
age_sec = age_yr * 365.25 * 24 * 3600

gas_to_dust = 100.0
kappa_18 = 1.000e+03  #[cm^2/g]
delta_v_limb = 50.0 # v in limbs 

# func that converts v to R
def get_kinematic_radius_arcsec(v_km_s):
    v_cm_s = v_km_s * 1e5
    R_physical_cm = v_cm_s * age_sec
    r_rad = R_physical_cm / D_cm
    r_arcsec = r_rad * (180.0 * 3600.0 / np.pi)
    return r_arcsec

# ==========================================
# Load Velocity Data
# ==========================================
df_v = pd.read_csv('v_vs_theta.csv')
df_v.columns = df_v.columns.str.strip()
interp_v = interp1d(df_v['theta'], df_v['v'], kind='linear', fill_value='extrapolate')

# ==========================================
# Main Calculation Model (NO LOS/Limb Correction)
# ==========================================
def calc_total_mass_smith_model(tau_obs, theta_deg, r_arcsec):
    
    # 1. convertion and calc of tau for normalized flux
    tau = tau_obs
    
    # 2. col density and mass per sterdian from the star(m0)
    sigma_dust_g_cm2 = tau / kappa_18
    sigma_total_g_cm2 = sigma_dust_g_cm2 * gas_to_dust
    
    r_rad = r_arcsec * (np.pi / (180.0 * 3600.0))
    R_physical_cm = r_rad * D_cm
    
    # Raw m0 without the delta R / L correction
    m0_g_sr = sigma_total_g_cm2 * (R_physical_cm**2)

    # 3. shape from CSV
    df = pd.read_csv('Mass-per-SolidAngle.csv')
    df.columns = df.columns.str.strip()
    theta_csv = df['theta'].values
    dM_csv = df['dMdOmega'].values
    
    interp_csv = interp1d(theta_csv, dM_csv, kind='linear')
    anchor_val = interp_csv(theta_deg)
    f_mu = dM_csv / anchor_val 
    
    # 4. sin integtarion
    theta_rad = np.radians(theta_csv)
    mu = np.sin(theta_rad)
    
    sort_idx = np.argsort(mu)
    mu_sorted = mu[sort_idx]
    f_mu_sorted = f_mu[sort_idx]
    
    integral_val = np.trapezoid(y=f_mu_sorted, x=mu_sorted)
    
    # 5. final mass
    mass_one_lobe_g = 2 * np.pi * m0_g_sr * integral_val
    mass_total_msun = (2 * mass_one_lobe_g) / M_sun
    
    return mass_total_msun, tau, m0_g_sr / M_sun

# ==========================================
# Run Execution
# ==========================================

print("=== Region 2 (Polar - Uncorrected) ===")
tau_2 = 0.10       
theta_2 = 80.0         

# kinematic calc for area 2
v_2_kms = float(interp_v(theta_2))
r_dist_2 = get_kinematic_radius_arcsec(v_2_kms)

print(f"  -> Extracted Velocity: {v_2_kms:.1f} km/s")
print(f"  -> Calculated Radius: {r_dist_2:.2f}''")

mass_2, tau_2_obs, m0_2 = calc_total_mass_smith_model(tau_2, theta_2, r_dist_2)

print(f"Inferred Tau: {tau_2_obs:.3f}")
print(f"Local m0 (Uncorrected): {m0_2:.4f} M_sun/sr")
print(f"Total Nebula Mass (Anchored on Reg 2): {mass_2:.2f} M_sun\n")


print("=== Region 1 (Face-On - Uncorrected) ===")
tau_1 = 0.3
theta_1 = 60.0         

# kinematic calc area 1
v_1_kms = float(interp_v(theta_1))
r_dist_1 = get_kinematic_radius_arcsec(v_1_kms)

print(f"  -> Extracted Velocity: {v_1_kms:.1f} km/s")
print(f"  -> Calculated Radius: {r_dist_1:.2f}''")

mass_1, tau_1_obs, m0_1 = calc_total_mass_smith_model(tau_1, theta_1, r_dist_1)

print(f"Inferred Tau: {tau_1_obs:.3f}")
print(f"Local m0 (Uncorrected): {m0_1:.4f} M_sun/sr")
print(f"Total Nebula Mass (Anchored on Reg 1): {mass_1:.2f} M_sun")


# ==========================================
# LOS Correction Added from Figure 2 Model
# ==========================================
# The calculations and notes above are unchanged.
#
# PURPOSE
# -------
# Calculate the per-area correction that maps the ORIGINAL C_LOS=1 mass
# estimator onto the all-crossing Figure 2 LOS model.  Compare two columns
# expressed per 1 M_sun of total nebular mass:
#
#   (1) K_radial,anchor: the radial column at the representative latitude used
#       by the original estimator.  This is calculated directly from the
#       normalized Doppler-derived Mass-per-SolidAngle.csv distribution.
#
#   (2) K_LOS,area: the area-mean column after projecting the shell toward the
#       observer.  It includes every shell crossing in a pixel.  Therefore the
#       front and back sides seen through Area 2 are both included.
#
# The correction is their ratio:
#
#     C_LOS,area = K_radial,anchor(1 M_sun) / K_LOS,area(1 M_sun).
#
# The observed tau and the mass inferred above are NOT used to calculate this
# ratio.  They are used only after the model-only correction has been found.
#
# CALCULATE K_RADIAL,ANCHOR FROM THE DOPPLER DISTRIBUTION
# ------------------------------------------------------
# Let q(lambda) be the relative dM/dOmega curve in Mass-per-SolidAngle.csv,
# where lambda is latitude measured from the equator.  First normalize it over
# both axisymmetric lobes:
#
#     I_q = 4*pi * integral_0^(pi/2) q(lambda)*cos(lambda) dlambda
#     p(lambda) = q(lambda) / I_q
#
# so that integral_over_4pi[p(lambda) dOmega] = 1.  For a 1-M_sun model,
#
#     dM/dOmega = M_sun * p(lambda)                        [g sr^-1]
#
# and the corresponding radial (no-LOS-projection) column is
#
#     K_radial,anchor(lambda) = (dM/dOmega) / R(lambda)^2  [g cm^-2].
#
# This is the same physical relation used above:
#
#     dM/dOmega = Sigma_radial * R^2.
#
# The function below performs these operations directly from the CSV.  It uses
# the same sparse-grid trapezoidal normalization, linear interpolation, and
# 160-year radii as the original C_LOS=1 calculation, so its per-unit-mass
# radial columns are exactly compatible with mass_1 and mass_2.
#
# CALCULATE K_LOS,AREA FROM FIGURE 2
# ----------------------------------
# For each front/back shell crossing k, with surface normal n_hat, radial unit
# vector r_hat, and observer direction los_hat, the projected column is
#
#     Sigma_LOS,k = Sigma_radial,k
#                   * abs(r_hat dot n_hat) / abs(n_hat dot los_hat).
#
# The finite-duration Figure 2 calculation divides 1 M_sun equally among 101
# launch-time layers.  All front and back crossings are summed in each image
# pixel.  Thus Area 2 includes the rear side of the shell.
#
# The numbers below are means over the registered Figure 2 apertures.  Area 1
# contains 1133 grid pixels (87.73 percent have non-zero model column), and
# Area 2 contains 2973 grid pixels (100 percent model coverage).  Zero-model
# pixels are retained in the area mean.  Since every pixel has the same
# projected area, taking a ratio of means is identical to taking a ratio of
# area integrals; the aperture area cancels.
#
# The two K_LOS values are reproduced from Mass-per-SolidAngle.csv and
# v_vs_theta.csv by:
#
#     homunculus-los-gui/tools/calculate_los_correction.jl
#
# WHY THE RATIO CORRECTS THE ORIGINAL MASS
# ----------------------------------------
# The original calculation assumes Sigma_radial = Sigma_observed,LOS.  If its
# normalized radial coefficient is K_radial, then
#
#     M_C=1 = Sigma_observed,LOS / K_radial.
#
# The all-crossing Figure 2 model instead gives
#
#     M_LOS = Sigma_observed,LOS / K_LOS.
#
# Dividing the two equations gives
#
#     M_LOS / M_C=1 = K_radial / K_LOS = C_LOS.
#
# The observed column cancels.  Therefore the correction comes only from the
# two normalized model coefficients, not from the previously inferred mass.
#
# AREA 1:
#     K_radial,1 = 0.005336658081657787 g cm^-2 per M_sun
#     K_LOS,1    = 0.019441018682761690 g cm^-2 per M_sun
#     C_LOS,1    = K_radial,1 / K_LOS,1 = 0.274505...
#
# AREA 2 (including the visible back side):
#     K_radial,2 = 0.003145348438813860 g cm^-2 per M_sun
#     K_LOS,2    = 0.008414650086086446 g cm^-2 per M_sun
#     C_LOS,2    = K_radial,2 / K_LOS,2 = 0.373794...


def radial_column_per_one_msun(theta_deg, r_arcsec):
    """Return normalized radial column at one Doppler anchor [g cm^-2]."""
    profile = pd.read_csv('Mass-per-SolidAngle.csv')
    profile.columns = profile.columns.str.strip()

    latitude_deg = profile['theta'].to_numpy(dtype=float)
    relative_dmdomega = profile['dMdOmega'].to_numpy(dtype=float)

    # dOmega = cos(lambda) dlambda dphi = d[sin(lambda)] dphi.
    mu = np.sin(np.radians(latitude_deg))
    order = np.argsort(mu)
    integral_q_domega = 4.0 * np.pi * np.trapezoid(
        y=relative_dmdomega[order],
        x=mu[order],
    )

    q_at_anchor = float(
        interp1d(latitude_deg, relative_dmdomega, kind='linear')(theta_deg)
    )
    normalized_dmdomega_per_sr = q_at_anchor / integral_q_domega

    # A 1-M_sun model has dM/dOmega = M_sun*p(lambda).
    dmdomega_for_one_msun_g_sr = M_sun * normalized_dmdomega_per_sr

    r_rad = r_arcsec * (np.pi / (180.0 * 3600.0))
    radius_cm = r_rad * D_cm
    sigma_radial_g_cm2 = dmdomega_for_one_msun_g_sr / radius_cm**2

    return sigma_radial_g_cm2


# Normalized no-projection coefficients calculated directly from the Doppler
# mass distribution at the two representative latitudes [g cm^-2 per M_sun].
sigma_radial_anchor_1 = radial_column_per_one_msun(theta_1, r_dist_1)
sigma_radial_anchor_2 = radial_column_per_one_msun(theta_2, r_dist_2)

# Area-mean all-crossing LOS coefficients read from the registered 1-M_sun
# Figure 2 grid [g cm^-2 per M_sun].
sigma_los_area_1 = 0.01944101868276169
sigma_los_area_2 = 0.008414650086086446

# Model-only correction.  No observed tau or inferred mass enters these ratios.
los_amplification_1 = sigma_los_area_1 / sigma_radial_anchor_1
los_amplification_2 = sigma_los_area_2 / sigma_radial_anchor_2

los_correction_1 = sigma_radial_anchor_1 / sigma_los_area_1
los_correction_2 = sigma_radial_anchor_2 / sigma_los_area_2

# Apply the already-calculated correction to the masses inferred above under
# the temporary C_LOS=1 assumption.
mass_1_without_los_correction = mass_1
mass_2_without_los_correction = mass_2

mass_1_with_los_correction = mass_1_without_los_correction * los_correction_1
mass_2_with_los_correction = mass_2_without_los_correction * los_correction_2

# Independent forward-model check.  These equations must reproduce the same
# corrected masses because the observed Sigma cancels in the correction ratio.
sigma_observed_1 = (tau_1_obs / kappa_18) * gas_to_dust
sigma_observed_2 = (tau_2_obs / kappa_18) * gas_to_dust

mass_1_direct_from_los_model = sigma_observed_1 / sigma_los_area_1
mass_2_direct_from_los_model = sigma_observed_2 / sigma_los_area_2

print("\n=== LOS Correction from the 1-M_sun Figure 2 Model ===")

print("\n--- Area 1: LOS correction calculation ---")
print(f"K_radial,anchor for 1 M_sun: {sigma_radial_anchor_1:.9f} g cm^-2")
print(f"K_LOS,area for 1 M_sun:      {sigma_los_area_1:.9f} g cm^-2")
print(
    "A_LOS = K_LOS,area / K_radial,anchor "
    f"= {sigma_los_area_1:.9f} / {sigma_radial_anchor_1:.9f} "
    f"= {los_amplification_1:.6f}"
)
print(
    "C_LOS = 1 / A_LOS = K_radial,anchor / K_LOS,area "
    f"= 1 / {los_amplification_1:.6f} = {los_correction_1:.6f}"
)
print(f"Mass without applied LOS correction (C_LOS=1): {mass_1_without_los_correction:.6f} M_sun")
print(f"Mass with LOS correction:    {mass_1_with_los_correction:.6f} M_sun")
print(f"Direct LOS-model check:      {mass_1_direct_from_los_model:.6f} M_sun")

print("\n--- Area 2: LOS correction calculation (front + back) ---")
print(f"K_radial,anchor for 1 M_sun: {sigma_radial_anchor_2:.9f} g cm^-2")
print(f"K_LOS,area for 1 M_sun:      {sigma_los_area_2:.9f} g cm^-2")
print(
    "A_LOS = K_LOS,area / K_radial,anchor "
    f"= {sigma_los_area_2:.9f} / {sigma_radial_anchor_2:.9f} "
    f"= {los_amplification_2:.6f}"
)
print(
    "C_LOS = 1 / A_LOS = K_radial,anchor / K_LOS,area "
    f"= 1 / {los_amplification_2:.6f} = {los_correction_2:.6f}"
)
print(f"Mass without applied LOS correction (C_LOS=1): {mass_2_without_los_correction:.6f} M_sun")
print(f"Mass with LOS correction:    {mass_2_with_los_correction:.6f} M_sun")
print(f"Direct LOS-model check:      {mass_2_direct_from_los_model:.6f} M_sun")

# Interpretation:
# - C_LOS < 1 in Area 1: projection makes the LOS column larger than the
#   single-anchor radial column, so the inferred mass decreases.
# - C_LOS < 1 in Area 2 as well.  The all-crossing LOS model includes both the
#   front and back surfaces, producing more column per total M_sun than the
#   original single-anchor, no-projection assumption.  Therefore the inferred
#   mass decreases from 3.179298 M_sun to about 1.188404 M_sun.
# - The Smith tau values remain observed quantities and are not corrected.
# - The factors map the original 160-year/linear/single-anchor estimator to the
#   Figure 2 152.9-year/PCHIP/finite-aperture LOS model.  They therefore include
#   the change in those model conventions as well as LOS projection.  The
#   final masses are also obtained directly as Sigma_observed/K_LOS,area.
# - Results depend on the adopted Figure 2 geometry and default GUI aperture
#   registration.
