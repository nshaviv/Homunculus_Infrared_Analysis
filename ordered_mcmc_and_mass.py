"""
Ordered two-component dust fit and Homunculus mass calculation.

The MCMC model is the same model supplied by the user:

    I_nu = f B_nu(T_dense) [1-exp(-kappa Sigma_dense)]
         + (1-f) B_nu(T_rare) [1-exp(-kappa Sigma_rare)]

The filling fractions are fixed for each region.  The dense and rare
temperatures are allowed anywhere in the physically broad interval
0 < T <= 1500 K, while retaining the supplied ordering T_dense <= T_rare.

After the MCMC, the script makes only these diagnostics:

1. The SED fit in both regions.
2. The fitted kappa and optical-depth comparisons.
3. The model-versus-Smith optical-depth comparison at 8.8 and 18 micron.

The final section estimates the mass in deliberately explicit steps.  No
line-of-sight/limb correction is applied yet: C_LOS is explicitly set to 1.
"""

import scipy.integrate

# PyMieScatt imports scipy.integrate.trapz on some installations.  Newer
# SciPy versions call the same routine "trapezoid".
scipy.integrate.trapz = scipy.integrate.trapezoid

import emcee as mc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PyMieScatt as ps
from scipy.interpolate import interp1d


# =============================================================================
# 1. CONSTANTS AND USER SETTINGS
# =============================================================================

# Physical constants in cgs.
H_PLANCK = 6.626e-27                 # erg s
C_LIGHT = 3.0e10                    # cm s^-1
K_BOLTZMANN = 1.38e-16              # erg K^-1
M_SUN = 1.989e33                    # g
AU_CM = 1.495978707e13              # cm
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0

# Wavelength and grain-radius grids.
LAM_GRID = np.logspace(np.log10(2.0), np.log10(100.0), 1000)  # micron
A_GRID = np.linspace(0.1, 10.0, 30)                           # micron

# Grain material densities in g cm^-3.
RHO_SILICATE = 3.2
RHO_CORUNDUM = 3.9
RHO_IRON = 7.9

# The supplied MCMC fixes the silicate mass fraction and samples d2.
# d3 is always the remainder: d3 = 1 - d1 - d2.
D1_SILICATE = 0.99

# Broad temperature bounds requested by the user.  T=0 itself is excluded
# because the Planck function is singular there.
TEMPERATURE_BOUNDS = (0.0, 1500.0)

# MCMC settings retained from the supplied program.
N_WALKERS = 50
N_STEPS = 5000
DISCARD = 1000
THIN = 15
ERROR_FACTOR = 0.05
BACKGROUND_NOISE = 5e-23

# The input spectra are treated as Jy from a 1 arcsec x 1 arcsec region.
# B_nu is per steradian, so the model intensity is multiplied by this omega.
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
OMEGA_ONE_ARCSEC2 = ARCSEC_TO_RAD**2

# Mass assumptions.
MASS_PROFILE_FILE = "Mass-per-SolidAngle.csv"
VELOCITY_FILE = "v_vs_theta.csv"
AGE_YR = 160.0
GAS_TO_DUST = 100.0

# The two regions anchor the same full-nebula mass independently.
# theta_lat_deg is latitude measured from the equator: 0 deg is equatorial
# and 90 deg is polar.  C_LOS=1 explicitly means no LOS/limb correction.
REGIONS = {
    "region_1": {
        "label": "Region 1 (lobe.edge.data)",
        "data_file": "lobe.edge.data",
        "fixed_f": 0.500,
        "theta_lat_deg": 60.0,
        "C_LOS": 1.0,
        "init_guess": np.array(
            [150.0, 250.0, -2.5, -4.5, 0.01, 0.99, 0.1, 4.0]
        ),
        "color": "darkred",
    },
    "region_2": {
        "label": "Region 2 (lobeedgedata2)",
        "data_file": "lobeedgedata2",
        "fixed_f": 0.444,
        "theta_lat_deg": 80.0,
        "C_LOS": 1.0,
        "init_guess": np.array(
            [150.0, 250.0, -2.5, -4.5, 0.01, 0.50, 0.1, 4.0]
        ),
        "color": "darkblue",
    },
}

# Smith optical depths used only for the requested comparison plot.
SMITH_TAU = {
    "region_1": {8.8: 0.03, 18.0: 0.10},
    "region_2": {8.8: 0.02, 18.0: 0.10},
}


# =============================================================================
# 2. OPTICAL CONSTANTS
# =============================================================================

def load_optical_constants():
    """Load n(lambda) and k(lambda) for all three dust species."""
    lam_sil_list = []
    n_sil_list = []
    k_sil_list = []

    with open("eps_Sil", "r") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                # Parse the complete row before appending anything.  If one
                # field is invalid, all three values from that row are skipped,
                # so the wavelength, n, and k arrays always have equal length.
                wavelength = float(parts[0])
                n_value = float(parts[3]) + 1.0
                k_value = float(parts[4])
            except ValueError:
                continue

            lam_sil_list.append(wavelength)
            n_sil_list.append(n_value)
            k_sil_list.append(k_value)

    lam_sil = np.asarray(lam_sil_list)
    n_sil = np.asarray(n_sil_list)
    k_sil = np.asarray(k_sil_list)

    sil_sort = np.argsort(lam_sil)
    lam_sil = lam_sil[sil_sort]
    n_sil = n_sil[sil_sort]
    k_sil = k_sil[sil_sort]

    lam_cor, n_cor, k_cor = np.loadtxt("corundumAl203data", unpack=True)
    lam_fe, n_fe, k_fe = np.loadtxt("iron_ordaldata", unpack=True)

    # The supplied corundum table is in descending wavelength order.
    lam_cor = lam_cor[::-1]
    n_cor = n_cor[::-1]
    k_cor = k_cor[::-1]

    return {
        "silicate": (
            np.interp(LAM_GRID, lam_sil, n_sil),
            np.interp(LAM_GRID, lam_sil, k_sil),
        ),
        "corundum": (
            np.interp(LAM_GRID, lam_cor, n_cor),
            np.interp(LAM_GRID, lam_cor, k_cor),
        ),
        "iron": (
            np.interp(LAM_GRID, lam_fe, n_fe),
            np.interp(LAM_GRID, lam_fe, k_fe),
        ),
    }


# =============================================================================
# 3. MIE MASS ABSORPTION OPACITY
# =============================================================================

def kappa_from_nk(lam_micron, n, k_imag, rho, a_micron):
    """
    Return kappa_abs(lambda) for one spherical grain radius.

    Q_abs is dimensionless.  For a spherical grain,

        absorption cross-section = pi a^2 Q_abs
        grain mass              = (4/3) pi a^3 rho

    Therefore

        kappa_abs = 3 Q_abs / (4 a rho),

    in cm^2 per gram of DUST.
    """
    kappa = np.zeros_like(lam_micron)
    a_cm = a_micron * 1e-4
    diameter_micron = 2.0 * a_micron

    for i, wavelength in enumerate(lam_micron):
        refractive_index = n[i] + 1j * k_imag[i]
        _, _, q_abs, _, _, _, _ = ps.MieQ(
            refractive_index,
            wavelength,
            diameter_micron,
        )
        kappa[i] = 3.0 * q_abs / (4.0 * a_cm * rho)

    return kappa


def precompute_kappa_interpolators(optical_constants):
    """Precompute kappa(a, lambda), then interpolate along grain radius."""
    print("Pre-calculating Mie opacity grids...")

    species_density = {
        "silicate": RHO_SILICATE,
        "corundum": RHO_CORUNDUM,
        "iron": RHO_IRON,
    }
    interpolators = {}

    for species, rho in species_density.items():
        n, k_imag = optical_constants[species]
        table = np.zeros((len(A_GRID), len(LAM_GRID)))

        for i, a_micron in enumerate(A_GRID):
            table[i] = kappa_from_nk(
                LAM_GRID,
                n,
                k_imag,
                rho,
                a_micron,
            )

        interpolators[species] = interp1d(
            A_GRID,
            table,
            axis=0,
            bounds_error=False,
            fill_value="extrapolate",
        )

    print("Mie opacity grids complete.")
    return interpolators


def mixed_kappa(theta, kappa_interpolators):
    """Build the wavelength-dependent mixture opacity for one MCMC state."""
    _, _, _, _, d2, w_small, a_small, a_large = theta

    d1 = D1_SILICATE
    d3 = 1.0 - d1 - d2
    w_large = 1.0 - w_small

    species_kappa = {}
    for species, interpolator in kappa_interpolators.items():
        kappa_small = interpolator(a_small)
        kappa_large = interpolator(a_large)
        species_kappa[species] = (
            w_small * kappa_small + w_large * kappa_large
        )

    return (
        d1 * species_kappa["silicate"]
        + d2 * species_kappa["corundum"]
        + d3 * species_kappa["iron"]
    )


# =============================================================================
# 4. PLANCK FUNCTION AND TWO-COMPONENT EMISSION MODEL
# =============================================================================

def planck_nu(lam_micron, temperature_k):
    """Planck function B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1."""
    lam_micron = np.asarray(lam_micron, dtype=float)

    # The prior rejects T <= 0.  This guard keeps the function numerically safe.
    if temperature_k <= 0.0:
        return np.zeros_like(lam_micron)

    lam_cm = 1e-4 * lam_micron
    exponent = H_PLANCK * C_LIGHT / (lam_cm * K_BOLTZMANN * temperature_k)

    b_lambda = np.zeros_like(lam_cm)
    safe = exponent < 700.0
    b_lambda[safe] = (
        2.0 * H_PLANCK * C_LIGHT**2 / lam_cm[safe] ** 5
    ) / np.expm1(exponent[safe])

    return b_lambda * lam_cm**2 / C_LIGHT


def two_component_flux(
    lam_micron,
    temperature_dense,
    temperature_rare,
    sigma_dense,
    sigma_rare,
    fixed_f,
    solid_angle,
    kappa_mix,
):
    """Flux density from side-by-side dense and rare projected-area components."""
    kappa_at_data = np.interp(lam_micron, LAM_GRID, kappa_mix)
    tau_dense = kappa_at_data * sigma_dense
    tau_rare = kappa_at_data * sigma_rare

    intensity = (
        fixed_f
        * planck_nu(lam_micron, temperature_dense)
        * (1.0 - np.exp(-tau_dense))
        + (1.0 - fixed_f)
        * planck_nu(lam_micron, temperature_rare)
        * (1.0 - np.exp(-tau_rare))
    )

    return intensity * solid_angle


# =============================================================================
# 5. MCMC FOR ONE REGION
# =============================================================================

def load_spectrum(data_file, err_factor):
    """Load wavelength and Jy values and convert Jy to cgs flux density."""
    data = np.loadtxt(data_file, delimiter=",")
    lam = data[:, 0]
    flux = data[:, 1] * 1e-23

    positive = flux > 0.0
    lam = lam[positive]
    flux = flux[positive]

    yerr = np.sqrt((err_factor * flux) ** 2 + BACKGROUND_NOISE**2)
    return lam, flux, yerr


def log_prior(theta, temperature_bounds, temp_rule):
    """The supplied hard priors, with only the temperature range broadened."""
    (
        temperature_dense,
        temperature_rare,
        log_sigma_dense,
        log_sigma_rare,
        d2,
        w_small,
        a_small,
        a_large,
    ) = theta

    t_min, t_max = temperature_bounds

    # Zero is written as the nominal lower bound, but must be open because
    # B_nu(T=0) is undefined.
    if not (max(0.0, t_min) < temperature_dense <= t_max):
        return -np.inf
    if not (max(0.0, t_min) < temperature_rare <= t_max):
        return -np.inf

    if temp_rule == "Td_less_Tr":
        if temperature_dense > temperature_rare:
            return -np.inf
    elif temperature_rare >= temperature_dense:
        return -np.inf

    if not (-3.0 <= log_sigma_dense <= -1.0):
        return -np.inf
    if not (-6.0 <= log_sigma_rare <= -3.5):
        return -np.inf

    # This is exactly the allowed d2 interval implied by d1=0.99 and
    # non-negative d2 and d3.
    if not (0.0 <= d2 <= 1.0 - D1_SILICATE):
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


def initialize_walkers(init_guess, temperature_bounds, temp_rule):
    """Use the same walker scatter supplied in the original MCMC."""
    ndim = len(init_guess)
    scatter = np.array([5.0, 5.0, 0.2, 0.2, 0.001, 0.05, 0.05, 0.5])
    positions = []

    while len(positions) < N_WALKERS:
        trial = init_guess + scatter * np.random.randn(ndim)
        if np.isfinite(log_prior(trial, temperature_bounds, temp_rule)):
            positions.append(trial)

    return np.asarray(positions)


def run_mcmc_for_region(
    data_file,
    init_guess,
    fixed_f,
    kappa_interpolators,
    temp_rule="Td_less_Tr",
    temperature_bounds=TEMPERATURE_BOUNDS,
    err_factor=ERROR_FACTOR,
):
    """Fit one region and return its posterior plus its median model."""
    lam, flux_obs, yerr = load_spectrum(data_file, err_factor)
    ndim = len(init_guess)

    def log_probability(theta):
        lp = log_prior(theta, temperature_bounds, temp_rule)
        if not np.isfinite(lp):
            return -np.inf

        (
            temperature_dense,
            temperature_rare,
            log_sigma_dense,
            log_sigma_rare,
            _,
            _,
            _,
            _,
        ) = theta

        sigma_dense = 10.0**log_sigma_dense
        sigma_rare = 10.0**log_sigma_rare
        kappa_mix = mixed_kappa(theta, kappa_interpolators)

        flux_model = two_component_flux(
            lam,
            temperature_dense,
            temperature_rare,
            sigma_dense,
            sigma_rare,
            fixed_f,
            OMEGA_ONE_ARCSEC2,
            kappa_mix,
        )

        if not np.all(np.isfinite(flux_model)) or np.any(flux_model <= 0.0):
            return -np.inf

        yerr_log10 = yerr / (flux_obs * np.log(10.0))
        residual = (
            np.log10(flux_model) - np.log10(flux_obs)
        ) / yerr_log10
        chi_squared = np.sum(residual**2)

        return lp - 0.5 * chi_squared

    initial_positions = initialize_walkers(
        init_guess,
        temperature_bounds,
        temp_rule,
    )
    sampler = mc.EnsembleSampler(N_WALKERS, ndim, log_probability)

    print(f"Running MCMC for {data_file}...")
    sampler.run_mcmc(initial_positions, N_STEPS, progress=True)
    print("Done.")

    samples = sampler.get_chain(discard=DISCARD, thin=THIN, flat=True)
    best_theta = np.median(samples, axis=0)

    (
        temperature_dense,
        temperature_rare,
        log_sigma_dense,
        log_sigma_rare,
        d2,
        w_small,
        a_small,
        a_large,
    ) = best_theta

    sigma_dense = 10.0**log_sigma_dense
    sigma_rare = 10.0**log_sigma_rare
    kappa_best = mixed_kappa(best_theta, kappa_interpolators)
    lam_fit = np.logspace(np.log10(2.0), np.log10(100.0), 1000)
    flux_fit = two_component_flux(
        lam_fit,
        temperature_dense,
        temperature_rare,
        sigma_dense,
        sigma_rare,
        fixed_f,
        OMEGA_ONE_ARCSEC2,
        kappa_best,
    )

    print(f"\n--- Median fit: {data_file} ---")
    print(f"T_dense              = {temperature_dense:.2f} K")
    print(f"T_rare               = {temperature_rare:.2f} K")
    print(f"fixed area fraction  = {fixed_f:.4f}")
    print(f"Sigma_dense          = {sigma_dense:.6e} g cm^-2 dust")
    print(f"Sigma_rare           = {sigma_rare:.6e} g cm^-2 dust")
    print(f"silicate fraction    = {D1_SILICATE:.6f}")
    print(f"corundum fraction    = {d2:.6f}")
    print(f"iron fraction        = {1.0 - D1_SILICATE - d2:.6f}")
    print(f"small-grain weight   = {w_small:.6f}")
    print(f"large-grain weight   = {1.0 - w_small:.6f}")
    print(f"a_small              = {a_small:.6f} micron")
    print(f"a_large              = {a_large:.6f} micron")

    for wavelength in (8.8, 18.0):
        kappa_value = np.interp(wavelength, LAM_GRID, kappa_best)
        print(
            f"kappa({wavelength:4.1f} micron)   = "
            f"{kappa_value:.6e} cm^2 g^-1 dust"
        )

    return {
        "data_file": data_file,
        "fixed_f": fixed_f,
        "lam": lam,
        "flux": flux_obs,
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
# 6. ONLY THE REQUESTED FIT AND OPACITY PLOTS
# =============================================================================

def plot_sed_fits(results):
    """One two-panel figure containing the two fitted SEDs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for axis, (region_key, config) in zip(axes, REGIONS.items()):
        result = results[region_key]
        axis.errorbar(
            result["lam"],
            result["flux"],
            yerr=result["yerr"],
            fmt="o",
            color=config["color"],
            label="data",
            zorder=3,
        )
        axis.plot(
            result["lam_fit"],
            result["flux_fit"],
            color="black",
            linewidth=2,
            label="median MCMC fit",
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(2.0, 100.0)
        axis.set_ylim(1e-26, 1e-19)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.set_title(config["label"])
        axis.grid(alpha=0.3)
        axis.legend()

    axes[0].set_ylabel(r"Flux density [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
    fig.suptitle("Two-component dust fits")
    fig.tight_layout()
    plt.show()


def component_optical_depths(result):
    """Return dense, rare, and covering-factor effective optical depths."""
    tau_dense = result["kappa_best"] * result["sigma_dense"]
    tau_rare = result["kappa_best"] * result["sigma_rare"]
    f = result["fixed_f"]

    # This is an area-averaged TRANSMISSION optical depth.  Because the two
    # emitting components have different temperatures, it is not generally
    # identical to the tau inferred by fitting their summed emission with one
    # temperature.  It is retained only as a clearly labelled Smith diagnostic.
    tau_effective = -np.log(
        f * np.exp(-tau_dense) + (1.0 - f) * np.exp(-tau_rare)
    )
    return tau_dense, tau_rare, tau_effective


def plot_opacity_comparisons(results):
    """Compare kappa and component/effective optical depths between regions."""
    fig, (ax_kappa, ax_tau) = plt.subplots(1, 2, figsize=(13, 5))

    for region_key, config in REGIONS.items():
        result = results[region_key]
        tau_dense, tau_rare, tau_effective = component_optical_depths(result)

        ax_kappa.plot(
            LAM_GRID,
            result["kappa_best"],
            color=config["color"],
            linewidth=2,
            label=config["label"],
        )
        ax_tau.plot(
            LAM_GRID,
            tau_dense,
            color=config["color"],
            linewidth=1.5,
            label=f"{config['label']} dense",
        )
        ax_tau.plot(
            LAM_GRID,
            tau_rare,
            color=config["color"],
            linestyle=":",
            linewidth=1.5,
            label=f"{config['label']} rare",
        )
        ax_tau.plot(
            LAM_GRID,
            tau_effective,
            color=config["color"],
            linestyle="--",
            linewidth=2,
            label=f"{config['label']} effective",
        )

    ax_kappa.set_xscale("log")
    ax_kappa.set_yscale("log")
    ax_kappa.set_xlim(2.0, 100.0)
    ax_kappa.set_xlabel(r"Wavelength [$\mu$m]")
    ax_kappa.set_ylabel(r"$\kappa_{\rm abs}$ [cm$^2$ g$^{-1}$ dust]")
    ax_kappa.set_title("Fitted dust opacity")
    ax_kappa.grid(alpha=0.3)
    ax_kappa.legend()

    ax_tau.axhline(1.0, color="black", linestyle="-.", label=r"$\tau=1$")
    ax_tau.set_xscale("log")
    ax_tau.set_yscale("log")
    ax_tau.set_xlim(2.0, 100.0)
    ax_tau.set_xlabel(r"Wavelength [$\mu$m]")
    ax_tau.set_ylabel(r"Optical depth $\tau$")
    ax_tau.set_title("Component and effective optical depths")
    ax_tau.grid(alpha=0.3)
    ax_tau.legend(fontsize=8)

    fig.tight_layout()
    plt.show()


def plot_smith_tau_comparison(results):
    """Compare the covering-factor effective tau with the entered Smith values."""
    wavelengths = np.array([8.8, 18.0])
    x = np.arange(len(wavelengths))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for axis, (region_key, config) in zip(axes, REGIONS.items()):
        _, _, tau_effective = component_optical_depths(results[region_key])
        model_values = np.interp(wavelengths, LAM_GRID, tau_effective)
        smith_values = np.array(
            [SMITH_TAU[region_key][wavelength] for wavelength in wavelengths]
        )

        axis.bar(
            x - width / 2.0,
            model_values,
            width,
            color=config["color"],
            label=r"model transmission $\tau_{\rm eff}$",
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
        axis.set_title(config["label"])
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=8)

        print(f"\n--- Effective optical-depth comparison: {config['label']} ---")
        for wavelength, model_tau, smith_tau in zip(
            wavelengths,
            model_values,
            smith_values,
        ):
            print(
                f"{wavelength:4.1f} micron: model={model_tau:.6f}, "
                f"Smith={smith_tau:.6f}"
            )

    axes[0].set_ylabel(r"Optical depth $\tau$")
    fig.suptitle("Optical-depth comparison at 8.8 and 18 micron")
    fig.tight_layout()
    plt.show()


# =============================================================================
# 7. MASS CALCULATION: EXPLICIT PHYSICS AND UNITS
# =============================================================================

def percentile_triplet(values):
    """Return the 16th, 50th, and 84th percentiles."""
    return np.percentile(values, [16.0, 50.0, 84.0])


def format_percentiles(values, scientific=False):
    """Format posterior median with its 16th/84th percentile interval."""
    low, median, high = percentile_triplet(values)
    if scientific:
        return f"{median:.6e} (-{median-low:.2e}, +{high-median:.2e})"
    return f"{median:.6f} (-{median-low:.6f}, +{high-median:.6f})"


def load_velocity_curve(filename):
    """Load radial expansion velocity as a function of latitude."""
    table = pd.read_csv(filename)
    table.columns = table.columns.str.strip()

    theta = table["theta"].to_numpy(dtype=float)
    velocity = table["v"].to_numpy(dtype=float)
    order = np.argsort(theta)
    return theta[order], velocity[order]


def velocity_at_latitude(theta_lat_deg, velocity_theta, velocity_kms):
    """Interpolate v(theta), refusing to silently extrapolate."""
    if not velocity_theta[0] <= theta_lat_deg <= velocity_theta[-1]:
        raise ValueError(
            f"Anchor latitude {theta_lat_deg} deg is outside the velocity "
            f"table range [{velocity_theta[0]}, {velocity_theta[-1]}] deg."
        )
    return np.interp(theta_lat_deg, velocity_theta, velocity_kms)


def load_relative_mass_profile(filename):
    """
    Load Smith's relative dM/dOmega latitude profile.

    Only the SHAPE is used.  The numeric CSV values are not assumed to carry
    absolute units of solar mass per steradian.  The local MCMC dust column
    supplies the absolute normalization.
    """
    table = pd.read_csv(filename)
    table.columns = table.columns.str.strip()

    theta = table["theta"].to_numpy(dtype=float)
    profile = table["dMdOmega"].to_numpy(dtype=float)

    finite = np.isfinite(theta) & np.isfinite(profile)
    theta = theta[finite]
    profile = profile[finite]

    order = np.argsort(theta)
    theta = theta[order]
    profile = profile[order]

    if np.any(profile < 0.0):
        raise ValueError("Mass-per-solid-angle profile contains negative values.")
    if theta[0] > 0.0 or theta[-1] < 90.0:
        raise ValueError(
            "The relative mass profile must cover the full one-lobe latitude "
            "range 0 to 90 deg; otherwise the total solid-angle integral is "
            "incomplete."
        )

    # Retain exactly the physical one-lobe interval in case the table includes
    # additional rows.
    one_lobe = (theta >= 0.0) & (theta <= 90.0)
    return theta[one_lobe], profile[one_lobe]


def normalized_profile_integral(theta_anchor_deg, theta_profile, profile):
    """
    Normalize q(theta) at the anchor and integrate it over one lobe.

    theta is LATITUDE from the equator, so

        dOmega = cos(theta) dtheta dphi.

    With mu = sin(theta), dmu = cos(theta)dtheta.  Thus the dimensionless
    latitude factor is

        integral_0^1 [q(theta)/q(theta_anchor)] dmu.

    This is why mu must be sin(theta), not cos(theta), for the supplied Smith
    latitude convention.
    """
    if not theta_profile[0] <= theta_anchor_deg <= theta_profile[-1]:
        raise ValueError("Mass-profile anchor lies outside the profile table.")

    q_anchor = np.interp(theta_anchor_deg, theta_profile, profile)
    if q_anchor <= 0.0:
        raise ValueError("Mass-profile normalization at the anchor is not positive.")

    normalized_profile = profile / q_anchor
    mu = np.sin(np.radians(theta_profile))
    shape_integral = np.trapezoid(normalized_profile, x=mu)

    return q_anchor, shape_integral


def calculate_mass_from_region(
    region_key,
    result,
    config,
    velocity_theta,
    velocity_kms,
    profile_theta,
    relative_profile,
):
    """
    Calculate one independent full-nebula mass posterior from one region.

    There are four physical steps:

    (1) Projected-area-averaged dust column:

        Sigma_dust,LOS = f Sigma_dense + (1-f) Sigma_rare.

        This follows directly from the model: f and 1-f are projected-area
        filling fractions.  Mass columns add linearly; effective optical depth
        must not be substituted here.

    (2) Radial dust mass per stellar solid angle at the anchor:

        A_dust = (dM_dust/dOmega)_anchor
               = R^2 C_LOS Sigma_dust,LOS.

        C_LOS is fixed to 1 for now, exactly as requested.

    (3) Both-lobe dust mass using Smith's relative latitude shape:

        M_dust = 4 pi A_dust integral_0^1 f_profile(mu) dmu.

    (4) Gas and total material:

        M_gas          = (gas/dust) M_dust
        M_gas_plus_dust = (gas/dust + 1) M_dust.

        M_gas includes hydrogen, helium, and metals.  It is not hydrogen-only.
    """
    samples = result["samples"]
    fixed_f = config["fixed_f"]
    theta_anchor_deg = config["theta_lat_deg"]
    c_los = config["C_LOS"]

    # -------------------------------------------------------------------------
    # STEP M1: posterior columns of the two fitted components
    # -------------------------------------------------------------------------
    sigma_dense_samples = 10.0 ** samples[:, 2]
    sigma_rare_samples = 10.0 ** samples[:, 3]

    # Because f is a projected-area filling fraction in the emission equation,
    # this is the dust mass per projected area averaged over the 1 arcsec^2
    # extraction region.
    sigma_dust_los_samples = (
        fixed_f * sigma_dense_samples
        + (1.0 - fixed_f) * sigma_rare_samples
    )

    # -------------------------------------------------------------------------
    # STEP M2: kinematic radius R = v t
    # -------------------------------------------------------------------------
    velocity_km_s = velocity_at_latitude(
        theta_anchor_deg,
        velocity_theta,
        velocity_kms,
    )
    velocity_cm_s = velocity_km_s * 1e5
    age_seconds = AGE_YR * SECONDS_PER_YEAR
    radius_cm = velocity_cm_s * age_seconds

    # -------------------------------------------------------------------------
    # STEP M3: local radial dust mass per solid angle
    # -------------------------------------------------------------------------
    # C_LOS=1 means Sigma_radial = Sigma_LOS.  This is the explicit temporary
    # no-limb-correction assumption, not a hidden omission.
    sigma_dust_radial_samples = c_los * sigma_dust_los_samples
    local_dmdomega_dust_samples = sigma_dust_radial_samples * radius_cm**2

    # -------------------------------------------------------------------------
    # STEP M4: normalize and integrate the relative latitude profile
    # -------------------------------------------------------------------------
    q_anchor, shape_integral = normalized_profile_integral(
        theta_anchor_deg,
        profile_theta,
        relative_profile,
    )

    # 2*pi integrates azimuth around one lobe.  The additional factor 2 is for
    # the opposite lobe, giving 4*pi in total.
    solid_angle_shape_factor = 4.0 * np.pi * shape_integral
    dust_mass_g_samples = (
        local_dmdomega_dust_samples * solid_angle_shape_factor
    )
    dust_mass_msun_samples = dust_mass_g_samples / M_SUN

    # -------------------------------------------------------------------------
    # STEP M5: gas and gas+dust mass
    # -------------------------------------------------------------------------
    gas_mass_msun_samples = GAS_TO_DUST * dust_mass_msun_samples
    material_mass_msun_samples = (
        GAS_TO_DUST + 1.0
    ) * dust_mass_msun_samples

    mass_result = {
        "region_key": region_key,
        "sigma_dense_samples": sigma_dense_samples,
        "sigma_rare_samples": sigma_rare_samples,
        "sigma_dust_los_samples": sigma_dust_los_samples,
        "sigma_dust_radial_samples": sigma_dust_radial_samples,
        "velocity_km_s": velocity_km_s,
        "age_seconds": age_seconds,
        "radius_cm": radius_cm,
        "q_anchor": q_anchor,
        "shape_integral": shape_integral,
        "solid_angle_shape_factor": solid_angle_shape_factor,
        "local_dmdomega_dust_samples": local_dmdomega_dust_samples,
        "dust_mass_msun_samples": dust_mass_msun_samples,
        "gas_mass_msun_samples": gas_mass_msun_samples,
        "material_mass_msun_samples": material_mass_msun_samples,
    }

    print_mass_details(config, mass_result)
    return mass_result


def print_mass_details(config, mass_result):
    """Print every numerical stage and its units."""
    print("\n" + "=" * 78)
    print(f"MASS CALCULATION: {config['label']}")
    print("=" * 78)

    print("\nM1. MCMC dust columns")
    print(
        "    Sigma_dense [g cm^-2 dust] = "
        + format_percentiles(mass_result["sigma_dense_samples"], scientific=True)
    )
    print(
        "    Sigma_rare  [g cm^-2 dust] = "
        + format_percentiles(mass_result["sigma_rare_samples"], scientific=True)
    )
    print(f"    Fixed dense projected-area fraction f = {config['fixed_f']:.6f}")
    print("    Sigma_dust,LOS = f*Sigma_dense + (1-f)*Sigma_rare")
    print(
        "    Sigma_dust,LOS [g cm^-2 dust] = "
        + format_percentiles(
            mass_result["sigma_dust_los_samples"],
            scientific=True,
        )
    )

    print("\nM2. Physical radius of the anchor")
    print(f"    Latitude theta = {config['theta_lat_deg']:.6f} deg")
    print(f"    Interpolated v(theta) = {mass_result['velocity_km_s']:.6f} km s^-1")
    print(f"    Expansion age = {AGE_YR:.6f} yr")
    print(f"    Expansion age = {mass_result['age_seconds']:.6e} s")
    print("    R = v*t")
    print(f"    R = {mass_result['radius_cm']:.6e} cm")
    print(f"    R = {mass_result['radius_cm'] / AU_CM:.6f} AU")

    print("\nM3. LOS assumption and local mass per stellar solid angle")
    print(f"    C_LOS = Sigma_radial/Sigma_LOS = {config['C_LOS']:.6f}")
    print("    No LOS/limb correction is being applied when C_LOS=1.")
    print("    (dM_dust/dOmega)_anchor = R^2*C_LOS*Sigma_dust,LOS")
    print(
        "    Local dM_dust/dOmega [g sr^-1] = "
        + format_percentiles(
            mass_result["local_dmdomega_dust_samples"],
            scientific=True,
        )
    )

    print("\nM4. Smith relative latitude profile")
    print(f"    Raw q(theta_anchor) = {mass_result['q_anchor']:.6e}")
    print("    The raw q normalization is discarded; only q(theta)/q(anchor) is used.")
    print(
        "    Integral I = integral_0^1 [q(theta)/q(anchor)] d(sin theta)"
    )
    print(f"    I = {mass_result['shape_integral']:.9f}")
    print("    Both-lobe solid-angle multiplier = 4*pi*I")
    print(
        f"    4*pi*I = {mass_result['solid_angle_shape_factor']:.9f} sr"
    )

    print("\nM5. Integrated dust, gas, and material masses")
    print("    M_dust = (dM_dust/dOmega)_anchor * 4*pi*I")
    print(
        "    M_dust [M_sun] = "
        + format_percentiles(
            mass_result["dust_mass_msun_samples"],
            scientific=False,
        )
    )
    print(f"    Adopted gas-to-dust ratio = {GAS_TO_DUST:.6f}")
    print("    M_gas = gas_to_dust*M_dust")
    print(
        "    M_gas [M_sun; H+He+metals] = "
        + format_percentiles(
            mass_result["gas_mass_msun_samples"],
            scientific=False,
        )
    )
    print("    M_material = M_gas + M_dust = (gas_to_dust+1)*M_dust")
    print(
        "    M_gas+dust [M_sun] = "
        + format_percentiles(
            mass_result["material_mass_msun_samples"],
            scientific=False,
        )
    )
    print(
        "    Hydrogen is included inside M_gas, but an H-only mass requires "
        "an independently adopted hydrogen mass fraction X_H."
    )


def compare_region_mass_estimates(mass_results):
    """Print the two independent estimates without adding them together."""
    print("\n" + "=" * 78)
    print("INDEPENDENT FULL-NEBULA MASS ESTIMATES")
    print("=" * 78)
    print(
        "Each region normalizes the same Smith latitude profile.  Therefore, "
        "the two results estimate the same total nebular mass and must not be "
        "summed."
    )

    for region_key, config in REGIONS.items():
        mass = mass_results[region_key]
        print(
            f"{config['label']}: gas+dust mass [M_sun] = "
            + format_percentiles(
                mass["material_mass_msun_samples"],
                scientific=False,
            )
        )

    median_1 = np.median(
        mass_results["region_1"]["material_mass_msun_samples"]
    )
    median_2 = np.median(
        mass_results["region_2"]["material_mass_msun_samples"]
    )
    print(f"Median Region-1 / Region-2 mass ratio = {median_1 / median_2:.6f}")
    print(
        "Any difference includes MCMC uncertainty but not yet uncertainty in "
        "the gas-to-dust ratio, age, velocity curve, Smith profile, or LOS "
        "geometry."
    )


# =============================================================================
# 8. RUN IN PHYSICAL ORDER
# =============================================================================

def main():
    # A. Dust physics shared by both regional fits.
    optical_constants = load_optical_constants()
    kappa_interpolators = precompute_kappa_interpolators(optical_constants)

    # B. Fit each region independently, with its own fixed filling fraction.
    results = {}
    for region_key, config in REGIONS.items():
        results[region_key] = run_mcmc_for_region(
            data_file=config["data_file"],
            init_guess=config["init_guess"],
            fixed_f=config["fixed_f"],
            kappa_interpolators=kappa_interpolators,
            temp_rule="Td_less_Tr",
            temperature_bounds=TEMPERATURE_BOUNDS,
            err_factor=ERROR_FACTOR,
        )

    # C. Requested fit and opacity comparisons only.
    plot_sed_fits(results)
    plot_opacity_comparisons(results)
    plot_smith_tau_comparison(results)

    # D. Geometry/profile inputs used only after the MCMC is complete.
    velocity_theta, velocity_kms = load_velocity_curve(VELOCITY_FILE)
    profile_theta, relative_profile = load_relative_mass_profile(
        MASS_PROFILE_FILE
    )

    # E. One independent full-nebula mass estimate per anchor region.
    mass_results = {}
    for region_key, config in REGIONS.items():
        mass_results[region_key] = calculate_mass_from_region(
            region_key,
            results[region_key],
            config,
            velocity_theta,
            velocity_kms,
            profile_theta,
            relative_profile,
        )

    compare_region_mass_estimates(mass_results)
    return results, mass_results


if __name__ == "__main__":
    FIT_RESULTS, MASS_RESULTS = main()
