"""
Complete two-component MCMC and Homunculus mass calculation.

This script contains only:
    1. Optical-constant loading and Mie opacity calculations.
    2. The original eight-parameter, two-component MCMC model.
    3. The fitted SED and opacity/optical-depth comparison plots.
    4. A detailed mass calculation using the MCMC posterior columns.

Mass-calculation convention used here:
    - The fitted sigmas are dust columns in g cm^-2.
    - The dense/rare filling fractions are projected-area fractions.
    - No line-of-sight/limb correction is applied: C_LOS = 1.
    - The Smith dM/dOmega file supplies only the relative latitude shape.
    - Region 1 and Region 2 independently estimate the same total mass.
"""

import scipy.integrate

# Compatibility required by some PyMieScatt versions with recent SciPy.
scipy.integrate.trapz = scipy.integrate.trapezoid

import emcee as mc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PyMieScatt as ps
from scipy.interpolate import interp1d


# =============================================================================
# CONSTANTS AND SETTINGS
# =============================================================================

h = 6.626e-27                     # Planck constant [erg s]
c = 3.0e10                        # speed of light [cm s^-1]
k = 1.38e-16                      # Boltzmann constant [erg K^-1]
M_sun = 1.989e33                  # solar mass [g]
AU_cm = 1.495978707e13            # astronomical unit [cm]
seconds_per_year = 365.25 * 24.0 * 3600.0

lam_min = 2.0                     # micron
lam_max = 100.0                   # micron
lam_grid = np.logspace(np.log10(lam_min), np.log10(lam_max), 1000)
a_grid = np.linspace(0.1, 10.0, 30)  # grain radius [micron]

# The requested broad temperature interval.  The lower bound is open because
# the Planck function is undefined at exactly T=0.
T_BOUNDS = (0.0, 1500.0)

# Original MCMC settings.
N_WALKERS = 50
N_STEPS = 5000
DISCARD = 1000
THIN = 15
BACKGROUND_NOISE = 5e-23

# One square arcsecond extraction area.
arcsec_to_rad = np.pi / (180.0 * 3600.0)
omega = arcsec_to_rad**2

# Fixed projected-area filling fractions.
F_REGION_1 = 0.500
F_REGION_2 = 0.444

# Fixed silicate fraction from the supplied model.  d2 remains an MCMC
# parameter and d3 is the remaining fraction, exactly as in the supplied MCMC.
D1_FIXED = 0.99

# Mass-calculation settings.
VELOCITY_FILE = "v_vs_theta.csv"
MASS_PROFILE_FILE = "Mass-per-SolidAngle.csv"
AGE_YR = 160.0
GAS_TO_DUST = 100.0

# Explicitly no line-of-sight correction for now.
LOS_CORRECTION_REGION_1 = 1.0
LOS_CORRECTION_REGION_2 = 1.0

# Latitude measured from the equator: 0 deg = equator, 90 deg = pole.
THETA_REGION_1_DEG = 60.0
THETA_REGION_2_DEG = 80.0

# Values entered from the Smith optical-depth maps.
SMITH_TAU = {
    "region_1": {8.8: 0.03, 18.0: 0.10},
    "region_2": {8.8: 0.02, 18.0: 0.10},
}


# =============================================================================
# LOAD OPTICAL CONSTANTS
# =============================================================================

def load_optical_constants():
    """Load and interpolate n(lambda) and k(lambda) for the three species."""
    lam_sil_list = []
    n_sil_list = []
    k_sil_list = []

    with open("eps_Sil", "r") as file:
        for line in file:
            parts = line.split()

            if len(parts) < 5:
                continue

            try:
                # Parse the complete row before appending any value.  This
                # guarantees equal lengths for lam_sil, n_sil, and k_sil.
                lam_value = float(parts[0])
                n_value = float(parts[3]) + 1.0
                k_value = float(parts[4])
            except ValueError:
                continue

            lam_sil_list.append(lam_value)
            n_sil_list.append(n_value)
            k_sil_list.append(k_value)

    lam_sil = np.asarray(lam_sil_list)
    n_sil = np.asarray(n_sil_list)
    k_sil = np.asarray(k_sil_list)

    sort_index = np.argsort(lam_sil)
    lam_sil = lam_sil[sort_index]
    n_sil = n_sil[sort_index]
    k_sil = k_sil[sort_index]

    lam_coru, n_coru, k_coru = np.loadtxt(
        "corundumAl203data",
        unpack=True,
    )
    lam_fe, n_fe, k_fe = np.loadtxt(
        "iron_ordaldata",
        unpack=True,
    )

    # The corundum table supplied to the original model runs backward.
    lam_cor = lam_coru[::-1]
    n_cor = n_coru[::-1]
    k_cor = k_coru[::-1]

    optical_constants = {
        "silicate": (
            np.interp(lam_grid, lam_sil, n_sil),
            np.interp(lam_grid, lam_sil, k_sil),
        ),
        "corundum": (
            np.interp(lam_grid, lam_cor, n_cor),
            np.interp(lam_grid, lam_cor, k_cor),
        ),
        "iron": (
            np.interp(lam_grid, lam_fe, n_fe),
            np.interp(lam_grid, lam_fe, k_fe),
        ),
    }

    return optical_constants


# =============================================================================
# MIE OPACITY
# =============================================================================

def kappa_from_nk(lam, n, k_imag, rho, a_micron):
    """
    Calculate absorption opacity for one grain radius.

    For a spherical grain:

        kappa_abs = absorption cross-section / grain mass
                  = 3 Q_abs / (4 a rho).

    Because rho is the solid material density, the output units are
    cm^2 per gram of dust, not cm^2 per gram of gas.
    """
    kappa_array = np.zeros_like(lam)
    a_cm = a_micron * 1e-4
    diameter_micron = 2.0 * a_micron

    for i in range(len(lam)):
        refractive_index = n[i] + 1j * k_imag[i]

        _, _, qabs, _, _, _, _ = ps.MieQ(
            refractive_index,
            lam[i],
            diameter_micron,
        )

        kappa_array[i] = 3.0 * qabs / (4.0 * a_cm * rho)

    return kappa_array


def build_kappa_interpolators(optical_constants):
    """Precalculate kappa(a, lambda) for each dust species."""
    print("Pre-calculating Mie opacity grids...")

    densities = {
        "silicate": 3.2,
        "corundum": 3.9,
        "iron": 7.9,
    }

    interpolators = {}

    for species, rho in densities.items():
        n_values, k_values = optical_constants[species]
        kappa_table = np.zeros((len(a_grid), len(lam_grid)))

        for i, a_value in enumerate(a_grid):
            kappa_table[i, :] = kappa_from_nk(
                lam_grid,
                n_values,
                k_values,
                rho,
                a_value,
            )

        interpolators[species] = interp1d(
            a_grid,
            kappa_table,
            axis=0,
            bounds_error=False,
            fill_value="extrapolate",
        )

    print("Pre-calculation done.")
    return interpolators


def calculate_kappa_mix(theta, kappa_interpolators):
    """Calculate the opacity mixture for one MCMC parameter vector."""
    _, _, _, _, d2, w_small, a_small, a_large = theta

    d1 = D1_FIXED
    d3 = 1.0 - d1 - d2
    w_large = 1.0 - w_small

    kappa_silicate = (
        w_small * kappa_interpolators["silicate"](a_small)
        + w_large * kappa_interpolators["silicate"](a_large)
    )

    kappa_corundum = (
        w_small * kappa_interpolators["corundum"](a_small)
        + w_large * kappa_interpolators["corundum"](a_large)
    )

    kappa_iron = (
        w_small * kappa_interpolators["iron"](a_small)
        + w_large * kappa_interpolators["iron"](a_large)
    )

    return (
        d1 * kappa_silicate
        + d2 * kappa_corundum
        + d3 * kappa_iron
    )


# =============================================================================
# PLANCK FUNCTION AND TWO-COMPONENT MODEL
# =============================================================================

def planck(lam, temperature):
    """Planck function B_nu in cgs per steradian."""
    lam = np.asarray(lam, dtype=float)

    if temperature <= 0.0:
        return np.zeros_like(lam)

    cm_lam = 1e-4 * lam
    exponent = h * c / (cm_lam * k * temperature)

    B_lambda = np.zeros_like(cm_lam)
    safe = exponent < 700.0

    B_lambda[safe] = (
        2.0 * h * c**2 / cm_lam[safe] ** 5
    ) / np.expm1(exponent[safe])

    return B_lambda * cm_lam**2 / c


def make_model_area(kappa_mix):
    """Return the original two-component emission model for fixed kappa."""

    def model_area(
        T_dense,
        T_rare,
        fixed_f,
        sigma_dense,
        sigma_rare,
        lam,
        solid_angle,
    ):
        kappa_at_lam = np.interp(lam, lam_grid, kappa_mix)

        tau_dense = kappa_at_lam * sigma_dense
        tau_rare = kappa_at_lam * sigma_rare

        intensity = (
            fixed_f
            * planck(lam, T_dense)
            * (1.0 - np.exp(-tau_dense))
            + (1.0 - fixed_f)
            * planck(lam, T_rare)
            * (1.0 - np.exp(-tau_rare))
        )

        return intensity * solid_angle

    return model_area


# =============================================================================
# MCMC FOR ONE REGION
# =============================================================================

def run_mcmc_for_region(
    data_file,
    init_guess,
    fixed_f,
    temp_rule,
    err_factor,
    kappa_interpolators,
    T_d_bounds=T_BOUNDS,
    T_r_bounds=T_BOUNDS,
):
    """Run the supplied eight-parameter MCMC for one region."""
    data_edge = np.loadtxt(data_file, delimiter=",")
    lam = data_edge[:, 0]
    flux_edge = data_edge[:, 1] * 1e-23

    valid = flux_edge > 0.0
    lam = lam[valid]
    flux_edge = flux_edge[valid]

    yerr = np.sqrt(
        (err_factor * flux_edge) ** 2 + BACKGROUND_NOISE**2
    )

    def log_prior(theta):
        (
            T_dense,
            T_rare,
            log_sigma_dense,
            log_sigma_rare,
            d2,
            w_small,
            a_small,
            a_large,
        ) = theta

        # T=0 is excluded because B_nu is undefined at exactly zero.
        if not (max(0.0, T_d_bounds[0]) < T_dense <= T_d_bounds[1]):
            return -np.inf

        if not (max(0.0, T_r_bounds[0]) < T_rare <= T_r_bounds[1]):
            return -np.inf

        if temp_rule == "Td_less_Tr":
            if T_dense > T_rare:
                return -np.inf
        else:
            if T_rare >= T_dense:
                return -np.inf

        if not (-3.0 <= log_sigma_dense <= -1.0):
            return -np.inf

        if not (-6.0 <= log_sigma_rare <= -3.5):
            return -np.inf

        # With d1 fixed at 0.99, this guarantees d2 >= 0 and d3 >= 0.
        if not (0.0 <= d2 <= 1.0 - D1_FIXED):
            return -np.inf

        if not (0.2 <= w_small <= 1.0):
            return -np.inf

        if not (0.1 <= a_small <= 0.4):
            return -np.inf

        if not (0.1 <= a_large <= 7.0):
            return -np.inf

        if not (a_small < a_large):
            return -np.inf

        return 0.0

    ndim = len(init_guess)

    # Same walker initialization scatter as in the supplied MCMC.
    noise_array = np.array(
        [5.0, 5.0, 0.2, 0.2, 0.001, 0.05, 0.05, 0.5]
    )

    positions = []

    while len(positions) < N_WALKERS:
        trial = init_guess + noise_array * np.random.randn(ndim)

        if np.isfinite(log_prior(trial)):
            positions.append(trial)

    positions = np.asarray(positions)

    def combined_log_probability(theta):
        prior = log_prior(theta)

        if not np.isfinite(prior):
            return -np.inf

        (
            T_dense,
            T_rare,
            log_sigma_dense,
            log_sigma_rare,
            _,
            _,
            _,
            _,
        ) = theta

        sigma_dense = 10.0**log_sigma_dense
        sigma_rare = 10.0**log_sigma_rare

        kappa_mix = calculate_kappa_mix(theta, kappa_interpolators)
        current_model = make_model_area(kappa_mix)

        flux_model = current_model(
            T_dense,
            T_rare,
            fixed_f,
            sigma_dense,
            sigma_rare,
            lam,
            omega,
        )

        if (
            not np.all(np.isfinite(flux_model))
            or np.any(flux_model <= 0.0)
        ):
            return -np.inf

        yerr_log10 = yerr / (flux_edge * np.log(10.0))

        chi_squared = np.sum(
            (
                (
                    np.log10(flux_model)
                    - np.log10(flux_edge)
                )
                / yerr_log10
            ) ** 2
        )

        return prior - 0.5 * chi_squared

    sampler = mc.EnsembleSampler(
        N_WALKERS,
        ndim,
        combined_log_probability,
    )

    print(f"Running MCMC for {data_file}...")
    sampler.run_mcmc(positions, N_STEPS, progress=True)
    print("Done!")

    samples = sampler.get_chain(
        discard=DISCARD,
        thin=THIN,
        flat=True,
    )

    best_theta = np.median(samples, axis=0)

    (
        T_dense,
        T_rare,
        log_sigma_dense,
        log_sigma_rare,
        d2,
        w_small,
        a_small,
        a_large,
    ) = best_theta

    sigma_dense = 10.0**log_sigma_dense
    sigma_rare = 10.0**log_sigma_rare
    d3 = 1.0 - D1_FIXED - d2
    w_large = 1.0 - w_small

    kappa_best = calculate_kappa_mix(
        best_theta,
        kappa_interpolators,
    )

    lam_fit = np.logspace(
        np.log10(lam_min),
        np.log10(lam_max),
        1000,
    )

    final_model = make_model_area(kappa_best)

    flux_fit = final_model(
        T_dense,
        T_rare,
        fixed_f,
        sigma_dense,
        sigma_rare,
        lam_fit,
        omega,
    )

    print(f"\n--- Best Fit for {data_file} ---")
    print(f"T_dense              : {T_dense:.3f} K")
    print(f"T_rare               : {T_rare:.3f} K")
    print(f"f                     : {fixed_f:.4f} (FIXED)")
    print(f"log_sigma_dense       : {log_sigma_dense:.6f}")
    print(f"Sigma_dense           : {sigma_dense:.6e} g/cm^2 dust")
    print(f"log_sigma_rare        : {log_sigma_rare:.6f}")
    print(f"Sigma_rare            : {sigma_rare:.6e} g/cm^2 dust")
    print(f"w_small               : {w_small:.6f}")
    print(f"w_large               : {w_large:.6f}")
    print(f"a_small               : {a_small:.6f} micron")
    print(f"a_large               : {a_large:.6f} micron")
    print(f"Silicate d1           : {D1_FIXED:.6f}")
    print(f"Corundum d2           : {d2:.6f}")
    print(f"Iron d3               : {d3:.6f}")

    for wavelength in (8.8, 18.0):
        kappa_value = np.interp(
            wavelength,
            lam_grid,
            kappa_best,
        )
        print(
            f"kappa({wavelength:.1f} micron)    : "
            f"{kappa_value:.6e} cm^2/g dust"
        )

    return {
        "data_file": data_file,
        "fixed_f": fixed_f,
        "lam": lam,
        "flux": flux_edge,
        "yerr": yerr,
        "samples": samples,
        "best_theta": best_theta,
        "sigma_dense": sigma_dense,
        "sigma_rare": sigma_rare,
        "kappa_best": kappa_best,
        "lam_fit": lam_fit,
        "flux_fit": flux_fit,
    }


# =============================================================================
# FIT AND OPACITY PLOTS
# =============================================================================

def calculate_optical_depths(result):
    """Calculate dense, rare, and area-transmission effective optical depths."""
    tau_dense = result["kappa_best"] * result["sigma_dense"]
    tau_rare = result["kappa_best"] * result["sigma_rare"]
    filling = result["fixed_f"]

    tau_effective = -np.log(
        filling * np.exp(-tau_dense)
        + (1.0 - filling) * np.exp(-tau_rare)
    )

    return tau_dense, tau_rare, tau_effective


def plot_fits(results):
    """Plot only the final data and fitted SED for each region."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        sharey=True,
    )

    plot_settings = {
        "region_1": ("Region 1: lobe.edge.data", "darkred"),
        "region_2": ("Region 2: lobeedgedata2", "darkblue"),
    }

    for axis, region_key in zip(axes, ("region_1", "region_2")):
        result = results[region_key]
        title, color = plot_settings[region_key]

        axis.errorbar(
            result["lam"],
            result["flux"],
            yerr=result["yerr"],
            fmt="o",
            color=color,
            label="Data",
        )

        axis.plot(
            result["lam_fit"],
            result["flux_fit"],
            color="black",
            linewidth=2,
            label="MCMC fit",
        )

        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(2.0, 100.0)
        axis.set_ylim(1e-26, 1e-19)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.set_title(title)
        axis.grid(alpha=0.3)
        axis.legend()

    axes[0].set_ylabel(
        r"Flux density [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]"
    )
    fig.suptitle("Final two-component MCMC fits")
    fig.tight_layout()
    plt.show()


def plot_opacity_comparison(results):
    """Compare fitted kappa and optical depths between the two regions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {
        "region_1": "darkred",
        "region_2": "darkblue",
    }

    labels = {
        "region_1": "Region 1",
        "region_2": "Region 2",
    }

    for region_key in ("region_1", "region_2"):
        result = results[region_key]
        color = colors[region_key]
        label = labels[region_key]

        tau_dense, tau_rare, tau_effective = calculate_optical_depths(result)

        axes[0].plot(
            lam_grid,
            result["kappa_best"],
            color=color,
            linewidth=2,
            label=label,
        )

        axes[1].plot(
            lam_grid,
            tau_dense,
            color=color,
            linewidth=2,
            label=f"{label} dense",
        )

        axes[1].plot(
            lam_grid,
            tau_rare,
            color=color,
            linestyle=":",
            label=f"{label} rare",
        )

        axes[1].plot(
            lam_grid,
            tau_effective,
            color=color,
            linestyle="--",
            label=f"{label} effective",
        )

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlim(2.0, 100.0)
    axes[0].set_xlabel(r"Wavelength [$\mu$m]")
    axes[0].set_ylabel(r"$\kappa$ [cm$^2$/g dust]")
    axes[0].set_title("Fitted opacity comparison")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].axhline(
        1.0,
        color="black",
        linestyle="-.",
        label=r"$\tau=1$",
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(2.0, 100.0)
    axes[1].set_xlabel(r"Wavelength [$\mu$m]")
    axes[1].set_ylabel(r"Optical depth $\tau$")
    axes[1].set_title("Optical-depth comparison")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    plt.show()


def plot_smith_tau_comparison(results):
    """Compare the model effective transmission tau with entered Smith values."""
    wavelengths = np.array([8.8, 18.0])
    x = np.arange(len(wavelengths))
    width = 0.35

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        sharey=True,
    )

    for axis, region_key, color, title in (
        (axes[0], "region_1", "darkred", "Region 1"),
        (axes[1], "region_2", "darkblue", "Region 2"),
    ):
        _, _, tau_effective = calculate_optical_depths(results[region_key])

        model_values = np.interp(
            wavelengths,
            lam_grid,
            tau_effective,
        )

        smith_values = np.array(
            [SMITH_TAU[region_key][value] for value in wavelengths]
        )

        axis.bar(
            x - width / 2.0,
            model_values,
            width,
            color=color,
            label=r"Model $\tau_{eff}$",
        )

        axis.bar(
            x + width / 2.0,
            smith_values,
            width,
            color="gray",
            label="Smith 2003",
        )

        axis.set_xticks(x)
        axis.set_xticklabels([r"8.8 $\mu$m", r"18.0 $\mu$m"])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
        axis.legend()

        print(f"\n--- Smith optical-depth comparison: {title} ---")

        for wavelength, model_tau, smith_tau in zip(
            wavelengths,
            model_values,
            smith_values,
        ):
            print(
                f"{wavelength:4.1f} micron: "
                f"model tau_eff={model_tau:.6f}, "
                f"Smith tau={smith_tau:.6f}"
            )

    axes[0].set_ylabel(r"Optical depth $\tau$")
    fig.suptitle("Model versus Smith optical depth")
    fig.tight_layout()
    plt.show()


# =============================================================================
# DETAILED MASS CALCULATION
# =============================================================================

def percentile_summary(values):
    """Return posterior 16th, 50th, and 84th percentiles."""
    return np.percentile(values, [16.0, 50.0, 84.0])


def formatted_posterior(values, scientific=False):
    """Format median with lower and upper posterior errors."""
    low, median, high = percentile_summary(values)

    if scientific:
        return (
            f"{median:.6e} "
            f"(-{median - low:.3e}, +{high - median:.3e})"
        )

    return (
        f"{median:.6f} "
        f"(-{median - low:.6f}, +{high - median:.6f})"
    )


def load_velocity_data():
    """Load expansion velocity versus latitude."""
    velocity_table = pd.read_csv(VELOCITY_FILE)
    velocity_table.columns = velocity_table.columns.str.strip()

    theta = velocity_table["theta"].to_numpy(dtype=float)
    velocity = velocity_table["v"].to_numpy(dtype=float)

    valid = np.isfinite(theta) & np.isfinite(velocity)
    theta = theta[valid]
    velocity = velocity[valid]

    order = np.argsort(theta)
    return theta[order], velocity[order]


def velocity_at_latitude(theta_deg, theta_velocity, velocity_km_s):
    """Interpolate velocity without silently extrapolating."""
    if theta_deg < theta_velocity[0] or theta_deg > theta_velocity[-1]:
        raise ValueError(
            f"Latitude {theta_deg} deg lies outside the velocity-table "
            f"range {theta_velocity[0]} to {theta_velocity[-1]} deg."
        )

    return np.interp(theta_deg, theta_velocity, velocity_km_s)


def load_mass_profile():
    """
    Load the Smith mass-per-solid-angle curve.

    The values are used only as a RELATIVE latitude profile.  Their absolute
    normalization is replaced by the local MCMC-derived dust column.
    """
    profile_table = pd.read_csv(MASS_PROFILE_FILE)
    profile_table.columns = profile_table.columns.str.strip()

    theta = profile_table["theta"].to_numpy(dtype=float)
    profile = profile_table["dMdOmega"].to_numpy(dtype=float)

    valid = (
        np.isfinite(theta)
        & np.isfinite(profile)
        & (theta >= 0.0)
        & (theta <= 90.0)
    )

    theta = theta[valid]
    profile = profile[valid]

    order = np.argsort(theta)
    theta = theta[order]
    profile = profile[order]

    if len(theta) < 2:
        raise ValueError("Mass-per-SolidAngle.csv has insufficient valid rows.")

    if np.any(profile < 0.0):
        raise ValueError("The mass-per-solid-angle profile contains negatives.")

    if theta[0] > 0.0 or theta[-1] < 90.0:
        raise ValueError(
            "Mass-per-SolidAngle.csv must cover latitude 0 through 90 deg "
            "to calculate a complete two-lobe mass."
        )

    return theta, profile


def smith_shape_integral(
    anchor_theta_deg,
    profile_theta_deg,
    profile_values,
):
    """
    Normalize Smith's profile at one region and integrate over latitude.

    Smith theta is latitude from the equator.  Therefore:

        dOmega = cos(theta) dtheta dphi

    and, with mu = sin(theta):

        dmu = cos(theta) dtheta.

    Thus the one-lobe latitude integral is

        integral_0^1 [q(theta)/q(anchor)] dmu.

    The previous use of mu=cos(theta) was appropriate for polar angle, not
    latitude from the equator.  This script therefore uses sin(theta).
    """
    q_anchor = np.interp(
        anchor_theta_deg,
        profile_theta_deg,
        profile_values,
    )

    if q_anchor <= 0.0:
        raise ValueError("Smith profile is non-positive at the anchor latitude.")

    normalized_profile = profile_values / q_anchor
    mu = np.sin(np.radians(profile_theta_deg))

    integral_value = np.trapezoid(
        normalized_profile,
        x=mu,
    )

    return q_anchor, integral_value


def calculate_mass_for_region(
    region_name,
    result,
    fixed_f,
    theta_deg,
    los_correction,
    theta_velocity,
    velocity_km_s,
    profile_theta_deg,
    profile_values,
):
    """
    Calculate one full-nebula mass estimate from one anchor region.

    STEP 1 -- Area-averaged line-of-sight dust column
    -------------------------------------------------
    The emission model treats the two components as occupying projected-area
    fractions f and (1-f).  Dust mass per projected area therefore averages
    linearly:

        Sigma_dust,LOS = f Sigma_dense + (1-f) Sigma_rare.

    Do not use tau_eff for mass.  Optical depth is useful for radiative
    transfer, but mass is obtained from the linear surface-density average.

    STEP 2 -- Physical radius
    -------------------------
    For homologous expansion:

        R(theta) = v(theta) t.

    STEP 3 -- Local dust mass per solid angle around the star
    ----------------------------------------------------------------
    In general:

        Sigma_dust,radial = C_LOS Sigma_dust,LOS.

    Here C_LOS=1, so no limb correction is applied.  Then:

        (dM_dust/dOmega)_anchor = R^2 Sigma_dust,radial.

    STEP 4 -- Integrate the relative Smith latitude shape
    ------------------------------------------------------
    For two axisymmetric, identical lobes:

        M_dust = 4 pi (dM_dust/dOmega)_anchor
                 integral_0^1 [q(theta)/q(anchor)] d(sin theta).

    STEP 5 -- Convert dust mass to gas and total material
    -----------------------------------------------------

        M_gas = GAS_TO_DUST M_dust
        M_gas+dust = (GAS_TO_DUST + 1) M_dust.

    M_gas includes hydrogen, helium, and metals.  A hydrogen-only mass would
    require an additional adopted hydrogen mass fraction X_H.
    """
    samples = result["samples"]

    # MCMC parameter indices:
    # 0=T_dense, 1=T_rare, 2=log_sigma_dense, 3=log_sigma_rare,
    # 4=d2, 5=w_small, 6=a_small, 7=a_large.
    sigma_dense_samples = 10.0 ** samples[:, 2]
    sigma_rare_samples = 10.0 ** samples[:, 3]

    # STEP 1: projected-area-averaged LOS dust column [g cm^-2 dust].
    sigma_dust_los_samples = (
        fixed_f * sigma_dense_samples
        + (1.0 - fixed_f) * sigma_rare_samples
    )

    # STEP 2: expansion velocity and physical radius.
    velocity = velocity_at_latitude(
        theta_deg,
        theta_velocity,
        velocity_km_s,
    )

    age_seconds = AGE_YR * seconds_per_year
    velocity_cm_s = velocity * 1e5
    radius_cm = velocity_cm_s * age_seconds

    # STEP 3: no-LOS-correction radial column and local dM/dOmega.
    sigma_dust_radial_samples = (
        los_correction * sigma_dust_los_samples
    )

    local_dust_dmdomega_samples = (
        sigma_dust_radial_samples * radius_cm**2
    )

    # STEP 4: dimensionless Smith profile integral.
    q_anchor, profile_integral = smith_shape_integral(
        theta_deg,
        profile_theta_deg,
        profile_values,
    )

    # 2*pi for azimuth around one lobe, multiplied by 2 for both lobes.
    both_lobes_factor = 4.0 * np.pi * profile_integral

    dust_mass_g_samples = (
        local_dust_dmdomega_samples * both_lobes_factor
    )

    dust_mass_msun_samples = dust_mass_g_samples / M_sun

    # STEP 5: gas and total material masses.
    gas_mass_msun_samples = GAS_TO_DUST * dust_mass_msun_samples

    gas_and_dust_mass_msun_samples = (
        GAS_TO_DUST + 1.0
    ) * dust_mass_msun_samples

    mass_result = {
        "sigma_dense_samples": sigma_dense_samples,
        "sigma_rare_samples": sigma_rare_samples,
        "sigma_dust_los_samples": sigma_dust_los_samples,
        "sigma_dust_radial_samples": sigma_dust_radial_samples,
        "velocity_km_s": velocity,
        "age_seconds": age_seconds,
        "radius_cm": radius_cm,
        "q_anchor": q_anchor,
        "profile_integral": profile_integral,
        "both_lobes_factor": both_lobes_factor,
        "local_dust_dmdomega_samples": local_dust_dmdomega_samples,
        "dust_mass_msun_samples": dust_mass_msun_samples,
        "gas_mass_msun_samples": gas_mass_msun_samples,
        "gas_and_dust_mass_msun_samples": gas_and_dust_mass_msun_samples,
    }

    print("\n" + "=" * 78)
    print(f"DETAILED MASS CALCULATION: {region_name}")
    print("=" * 78)

    print("\nSTEP 1: MCMC dust surface densities")
    print(
        "Sigma_dense [g/cm^2 dust] = "
        + formatted_posterior(sigma_dense_samples, scientific=True)
    )
    print(
        "Sigma_rare  [g/cm^2 dust] = "
        + formatted_posterior(sigma_rare_samples, scientific=True)
    )
    print(f"Fixed projected-area fraction f = {fixed_f:.6f}")
    print("Sigma_dust,LOS = f*Sigma_dense + (1-f)*Sigma_rare")
    print(
        "Sigma_dust,LOS [g/cm^2 dust] = "
        + formatted_posterior(sigma_dust_los_samples, scientific=True)
    )

    print("\nSTEP 2: Kinematic radius")
    print(f"Latitude theta = {theta_deg:.6f} deg")
    print(f"Interpolated velocity = {velocity:.6f} km/s")
    print(f"Age = {AGE_YR:.6f} yr = {age_seconds:.6e} s")
    print("R = v*t")
    print(f"R = {radius_cm:.6e} cm")
    print(f"R = {radius_cm / AU_cm:.6f} AU")

    print("\nSTEP 3: Local dust mass per stellar solid angle")
    print(
        "C_LOS = Sigma_radial/Sigma_LOS = "
        f"{los_correction:.6f}"
    )
    print("C_LOS=1 means that no LOS/limb correction is applied.")
    print("(dM_dust/dOmega)_anchor = R^2*C_LOS*Sigma_dust,LOS")
    print(
        "Local dM_dust/dOmega [g/sr] = "
        + formatted_posterior(
            local_dust_dmdomega_samples,
            scientific=True,
        )
    )

    print("\nSTEP 4: Smith relative latitude-profile integration")
    print(f"Raw q(theta_anchor) = {q_anchor:.6e}")
    print("Only q(theta)/q(theta_anchor) is used; raw normalization is ignored.")
    print("I_shape = integral [q(theta)/q(anchor)] d(sin theta)")
    print(f"I_shape = {profile_integral:.9f}")
    print("Both-lobe multiplier = 4*pi*I_shape")
    print(f"4*pi*I_shape = {both_lobes_factor:.9f} sr")

    print("\nSTEP 5: Integrated masses")
    print("M_dust = local_dM_dust/dOmega * 4*pi*I_shape")
    print(
        "M_dust [M_sun] = "
        + formatted_posterior(dust_mass_msun_samples)
    )
    print(f"Adopted gas-to-dust ratio = {GAS_TO_DUST:.6f}")
    print("M_gas = GAS_TO_DUST*M_dust")
    print(
        "M_gas [M_sun; hydrogen+helium+metals] = "
        + formatted_posterior(gas_mass_msun_samples)
    )
    print("M_gas+dust = (GAS_TO_DUST+1)*M_dust")
    print(
        "M_gas+dust [M_sun] = "
        + formatted_posterior(gas_and_dust_mass_msun_samples)
    )
    print(
        "Hydrogen is included in M_gas. Hydrogen-only mass is not calculated "
        "because no hydrogen mass fraction X_H has been assumed."
    )

    return mass_result


# =============================================================================
# RUN EVERYTHING IN ORDER
# =============================================================================

def main():
    # 1. Optical constants and Mie opacity grids.
    optical_constants = load_optical_constants()
    kappa_interpolators = build_kappa_interpolators(optical_constants)

    # 2. Region 1 MCMC.
    region_1 = run_mcmc_for_region(
        data_file="lobe.edge.data",
        init_guess=np.array(
            [150.0, 250.0, -2.5, -4.5, 0.01, 0.99, 0.1, 4.0],
            dtype=float,
        ),
        fixed_f=F_REGION_1,
        temp_rule="Td_less_Tr",
        err_factor=0.05,
        kappa_interpolators=kappa_interpolators,
        T_d_bounds=T_BOUNDS,
        T_r_bounds=T_BOUNDS,
    )

    # 3. Region 2 MCMC.
    region_2 = run_mcmc_for_region(
        data_file="lobeedgedata2",
        init_guess=np.array(
            [150.0, 250.0, -2.5, -4.5, 0.01, 0.50, 0.1, 4.0],
            dtype=float,
        ),
        fixed_f=F_REGION_2,
        temp_rule="Td_less_Tr",
        err_factor=0.05,
        kappa_interpolators=kappa_interpolators,
        T_d_bounds=T_BOUNDS,
        T_r_bounds=T_BOUNDS,
    )

    results = {
        "region_1": region_1,
        "region_2": region_2,
    }

    # 4. Only the final fit and opacity-comparison figures.
    plot_fits(results)
    plot_opacity_comparison(results)
    plot_smith_tau_comparison(results)

    # 5. Load the velocity and Smith relative-profile data for mass.
    theta_velocity, velocity_km_s = load_velocity_data()
    profile_theta_deg, profile_values = load_mass_profile()

    # 6. Calculate two INDEPENDENT estimates of the same full-nebula mass.
    mass_region_1 = calculate_mass_for_region(
        region_name="Region 1 (lobe.edge.data)",
        result=region_1,
        fixed_f=F_REGION_1,
        theta_deg=THETA_REGION_1_DEG,
        los_correction=LOS_CORRECTION_REGION_1,
        theta_velocity=theta_velocity,
        velocity_km_s=velocity_km_s,
        profile_theta_deg=profile_theta_deg,
        profile_values=profile_values,
    )

    mass_region_2 = calculate_mass_for_region(
        region_name="Region 2 (lobeedgedata2)",
        result=region_2,
        fixed_f=F_REGION_2,
        theta_deg=THETA_REGION_2_DEG,
        los_correction=LOS_CORRECTION_REGION_2,
        theta_velocity=theta_velocity,
        velocity_km_s=velocity_km_s,
        profile_theta_deg=profile_theta_deg,
        profile_values=profile_values,
    )

    print("\n" + "=" * 78)
    print("FINAL COMPARISON OF THE TWO INDEPENDENT MASS ESTIMATES")
    print("=" * 78)
    print(
        "Do not add these masses: each region independently normalizes the "
        "same full two-lobe Smith profile."
    )
    print(
        "Region 1 gas+dust mass [M_sun] = "
        + formatted_posterior(
            mass_region_1["gas_and_dust_mass_msun_samples"]
        )
    )
    print(
        "Region 2 gas+dust mass [M_sun] = "
        + formatted_posterior(
            mass_region_2["gas_and_dust_mass_msun_samples"]
        )
    )

    median_mass_1 = np.median(
        mass_region_1["gas_and_dust_mass_msun_samples"]
    )
    median_mass_2 = np.median(
        mass_region_2["gas_and_dust_mass_msun_samples"]
    )

    print(
        "Median Region-1/Region-2 mass ratio = "
        f"{median_mass_1 / median_mass_2:.6f}"
    )
    print(
        "These posterior intervals include the fitted-column uncertainty. "
        "They do not yet include uncertainty in LOS geometry, age, velocity, "
        "the Smith profile, or the gas-to-dust ratio."
    )

    return results, {
        "region_1": mass_region_1,
        "region_2": mass_region_2,
    }


if __name__ == "__main__":
    FIT_RESULTS, MASS_RESULTS = main()
