#!/usr/bin/env python3
"""Fit the integrated Homunculus flux with one two-component MCMC model.

This uses the same two-phase dust-transfer model and the same hard limits used
in ``ordered_mcmc_and_mass.py`` where they still apply.  The entire Homunculus
is treated as one observed spectrum, so only one MCMC is run.  After fixing the
composition, eight parameters remain: two temperatures, two columns, three
grain-size parameters, and the dense projected-area fraction f.

The dense projected-area fraction f is sampled by the MCMC; the rare fraction
is 1-f.  Thus neither fraction is fixed.  Corundum and iron are fixed at 0.005
each, leaving the silicate fraction fixed at 0.99.

Each fraction is integrated over the projected solid angle of both lobes.  The
default solid angle is the double-ellipsoid value used in ``model.py``.

PHYSICAL AND STATISTICAL ASSUMPTIONS
------------------------------------
1. The supplied CSV is a cgs conversion of the Smith et al. (2003), Figure 8
   digitization.  The original ordinate was F_nu in Jy; the companion data
   file was converted once using 1 Jy = 1e-23 erg s^-1 cm^-2 Hz^-1.  The code
   reads, fits, stores, reports, and plots only cgs F_nu.
2. Figure 8 (printed page 1464) traces the ISO spectrum of eta Car.  In Section
   4 (printed page 1465), Smith et al. state that the smallest ISO aperture
   included nearly the entire Homunculus, while the far-IR aperture exceeded
   1 arcminute in diameter.  The data therefore include central/equatorial
   emission as well as the lobes.  The aperture varies with wavelength; no
   wavelength-dependent aperture correction is applied here.
3. The calculated spectrum represents only two lobe dust phases.  It has no
   separate star, central core, equatorial torus, foreground extinction, line
   emission, or unrelated emission admitted by the large ISO aperture.
4. The two phases occupy fractions f and 1-f of the same projected lobe area.
   They are side-by-side, do not occult each other, and their fluxes add.
5. Each phase has one uniform temperature and one uniform line-of-sight dust
   column Sigma over both lobes.  Real spatial temperature/column gradients
   and line-of-sight shell structure are not included.
6. Thermal transfer is I_nu = B_nu(T)[1-exp(-tau_nu)], with
   tau_nu = kappa_nu Sigma.  Scattering and external heating variations are
   ignored.  Sigma is dust column density because kappa is per gram of dust.
7. Both phases share one opacity curve.  Grains are homogeneous spheres and
   Mie absorption is used; a two-size mixture represents the grain-size
   distribution.  Corundum=0.005, iron=0.005, and silicate=0.99 by dust mass.
8. The projected solid angle follows the two-ellipse approximation in
   ``model.py`` (distance 7.1e21 cm, major diameter 3.12e17 cm, axis ratio 0.7,
   inclination 41 degrees).  No additional LOS mass correction is applied.
9. Only 2-100 micron points enter the likelihood.  Longer-wavelength points
   are plotted but not fitted because the opacity grid stops at 100 micron.
10. Errors are independent Gaussian errors in log10(F_nu), using 5 percent of
    the flux plus a 5e-23 erg s^-1 cm^-2 Hz^-1 absolute floor.  Digitized curve
    samples are treated as independent even though they trace one spectrum.
11. A free MCMC fit to the whole-nebula spectrum is not an independent test for
    equatorial excess: its lobe parameters can absorb central flux.  That test
    requires lobe parameters constrained independently and then held fixed.
12. The supplied corundum optical constants begin at 6.667 micron.  Between
    2 and 6.667 micron their shortest-wavelength endpoint is held constant by
    numpy interpolation.  This extrapolation affects the fixed 0.5% corundum
    contribution and should be replaced if shorter-wavelength data are found.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import scipy.integrate

# Compatibility for PyMieScatt with recent SciPy releases.
scipy.integrate.trapz = scipy.integrate.trapezoid

import emcee
import matplotlib.pyplot as plt
import numpy as np
import PyMieScatt as ps
from scipy.interpolate import interp1d


# =============================================================================
# CONSTANTS AND FIXED SETTINGS
# =============================================================================

H_PLANCK = 6.626e-27             # erg s
C_LIGHT = 3.0e10                # cm s^-1
K_BOLTZMANN = 1.38e-16          # erg K^-1
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)

# Whole-nebula geometry copied from model.py: two projected ellipsoidal lobes.
DISTANCE_CM = 7.1e21
SEMI_MAJOR_CM = 3.12e17 / 2.0
SEMI_MINOR_CM = 0.7 * SEMI_MAJOR_CM
INCLINATION_RAD = np.radians(41.0)
PROJECTED_SEMI_MAJOR_CM = np.sqrt(
    SEMI_MAJOR_CM**2 * np.sin(INCLINATION_RAD) ** 2
    + SEMI_MINOR_CM**2 * np.cos(INCLINATION_RAD) ** 2
)
WHOLE_SOLID_ANGLE_SR = (
    2.0 * np.pi * PROJECTED_SEMI_MAJOR_CM * SEMI_MINOR_CM / DISTANCE_CM**2
)

LAM_MIN = 2.0                    # micron
LAM_MAX = 100.0                  # micron
LAM_GRID = np.logspace(np.log10(LAM_MIN), np.log10(LAM_MAX), 1000)
A_GRID = np.linspace(0.1, 10.0, 30)  # grain radius, micron

RHO_SILICATE = 3.2              # g cm^-3
RHO_CORUNDUM = 3.9              # g cm^-3
RHO_IRON = 7.9                  # g cm^-3
# Fixed dust mass fractions requested by the user; they sum exactly to unity.
FRACTION_SILICATE = 0.990
FRACTION_CORUNDUM = 0.005
FRACTION_IRON = 0.005

# A longer run replaces the earlier 5000-step run, which failed the usual
# chain-length > 50 autocorrelation-times convergence check.
N_WALKERS = 50
N_STEPS = 12000
DISCARD = 2000
THIN = 15
ERROR_FACTOR = 0.05
BACKGROUND_NOISE_CGS = 5.0e-23  # absolute digitization-scale floor in cgs F_nu

# Equivalent projected area in square arcseconds, retained as a CLI override.
DEFAULT_AREA_ARCSEC2 = WHOLE_SOLID_ANGLE_SR / ARCSEC_TO_RAD**2

PARAMETER_NAMES = (
    "T_dense_K",
    "T_rare_K",
    "log10_Sigma_dense",
    "log10_Sigma_rare",
    "small_grain_weight",
    "a_small_micron",
    "a_large_micron",
    "f_dense_area",
)


# =============================================================================
# DUST OPACITY
# =============================================================================

def load_optical_constants(data_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load and interpolate n(lambda) and k(lambda) for the three species."""
    lam_sil_list: list[float] = []
    n_sil_list: list[float] = []
    k_sil_list: list[float] = []

    with (data_dir / "eps_Sil").open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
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
    order = np.argsort(lam_sil)
    lam_sil = lam_sil[order]
    n_sil = n_sil[order]
    k_sil = k_sil[order]

    lam_cor, n_cor, k_cor = np.loadtxt(
        data_dir / "corundumAl203data", unpack=True
    )
    lam_fe, n_fe, k_fe = np.loadtxt(data_dir / "iron_ordaldata", unpack=True)

    # The supplied corundum table is stored in descending wavelength order.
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


def kappa_from_nk(
    lam_micron: np.ndarray,
    n: np.ndarray,
    k_imag: np.ndarray,
    rho: float,
    a_micron: float,
) -> np.ndarray:
    """Return absorption opacity in cm^2 per gram of dust."""
    kappa = np.zeros_like(lam_micron)
    a_cm = a_micron * 1.0e-4
    diameter_micron = 2.0 * a_micron

    for index, wavelength in enumerate(lam_micron):
        refractive_index = n[index] + 1j * k_imag[index]
        _, _, q_abs, _, _, _, _ = ps.MieQ(
            refractive_index, wavelength, diameter_micron
        )
        kappa[index] = 3.0 * q_abs / (4.0 * a_cm * rho)

    return kappa


def precompute_kappa_interpolators(
    optical_constants: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, interp1d]:
    """Precompute kappa(a, lambda), then interpolate along grain radius."""
    densities = {
        "silicate": RHO_SILICATE,
        "corundum": RHO_CORUNDUM,
        "iron": RHO_IRON,
    }
    interpolators: dict[str, interp1d] = {}

    print("Pre-calculating Mie opacity grids...")
    for species, density in densities.items():
        n_values, k_values = optical_constants[species]
        table = np.zeros((len(A_GRID), len(LAM_GRID)))
        for index, radius in enumerate(A_GRID):
            table[index] = kappa_from_nk(
                LAM_GRID, n_values, k_values, density, radius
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


def mixed_kappa(theta: np.ndarray, interpolators: dict[str, interp1d]) -> np.ndarray:
    """Build kappa using the fixed 0.990/0.005/0.005 composition."""
    _, _, _, _, w_small, a_small, a_large, _ = theta
    w_large = 1.0 - w_small

    species_kappa = {}
    for species in ("silicate", "corundum", "iron"):
        species_kappa[species] = (
            w_small * interpolators[species](a_small)
            + w_large * interpolators[species](a_large)
        )

    return (
        FRACTION_SILICATE * species_kappa["silicate"]
        + FRACTION_CORUNDUM * species_kappa["corundum"]
        + FRACTION_IRON * species_kappa["iron"]
    )


# =============================================================================
# TWO-COMPONENT WHOLE-NEBULA MODEL
# =============================================================================

def planck_nu(lam_micron: np.ndarray, temperature_k: float) -> np.ndarray:
    """Planck function B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1."""
    lam_micron = np.asarray(lam_micron, dtype=float)
    if temperature_k <= 0.0:
        return np.zeros_like(lam_micron)

    lam_cm = 1.0e-4 * lam_micron
    exponent = H_PLANCK * C_LIGHT / (lam_cm * K_BOLTZMANN * temperature_k)
    b_lambda = np.zeros_like(lam_cm)
    safe = exponent < 700.0
    b_lambda[safe] = (
        2.0 * H_PLANCK * C_LIGHT**2 / lam_cm[safe] ** 5
    ) / np.expm1(exponent[safe])
    return b_lambda * lam_cm**2 / C_LIGHT


def model_flux_components_cgs(
    lam_micron: np.ndarray,
    theta: np.ndarray,
    solid_angle_sr: float,
    interpolators: dict[str, interp1d],
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the dense and rare fractions over the whole nebula.

    B_nu is an intensity per steradian.  With uniform parameters inside each
    fraction, the two surface integrals reduce exactly to

        F_dense = I_dense * (f * Omega_total)
        F_rare  = I_rare  * ((1-f) * Omega_total).

    The returned components are F_nu in cgs flux-density units.
    """
    temperature_dense, temperature_rare, log_sigma_dense, log_sigma_rare = theta[:4]
    f_dense = theta[7]
    sigma_dense = 10.0**log_sigma_dense
    sigma_rare = 10.0**log_sigma_rare
    kappa_at_lam = np.interp(
        lam_micron, LAM_GRID, mixed_kappa(theta, interpolators)
    )

    tau_dense = kappa_at_lam * sigma_dense
    tau_rare = kappa_at_lam * sigma_rare
    intensity_dense = planck_nu(lam_micron, temperature_dense) * (
        1.0 - np.exp(-tau_dense)
    )
    intensity_rare = planck_nu(lam_micron, temperature_rare) * (
        1.0 - np.exp(-tau_rare)
    )
    flux_dense = intensity_dense * (f_dense * solid_angle_sr)
    flux_rare = intensity_rare * ((1.0 - f_dense) * solid_angle_sr)
    return flux_dense, flux_rare


def model_flux_cgs(
    lam_micron: np.ndarray,
    theta: np.ndarray,
    solid_angle_sr: float,
    interpolators: dict[str, interp1d],
) -> np.ndarray:
    """Return the sum of the two integrated whole-nebula fractions."""
    flux_dense, flux_rare = model_flux_components_cgs(
        lam_micron, theta, solid_angle_sr, interpolators
    )
    return flux_dense + flux_rare


def log_prior(theta: np.ndarray) -> float:
    """Exactly the hard parameter limits used in the two-area program."""
    (
        temperature_dense,
        temperature_rare,
        log_sigma_dense,
        log_sigma_rare,
        w_small,
        a_small,
        a_large,
        f_dense,
    ) = theta

    if not (0.0 < temperature_dense <= 1500.0):
        return -np.inf
    if not (0.0 < temperature_rare <= 1500.0):
        return -np.inf
    if temperature_dense > temperature_rare:
        return -np.inf
    if not (-3.0 <= log_sigma_dense <= -1.0):
        return -np.inf
    if not (-6.0 <= log_sigma_rare <= -3.5):
        return -np.inf
    if not (0.2 <= w_small <= 1.0):
        return -np.inf
    if not (0.1 <= a_small <= 0.4):
        return -np.inf
    if not (0.1 <= a_large <= 7.0):
        return -np.inf
    if not (a_small < a_large):
        return -np.inf
    if not (0.0 <= f_dense <= 0.3):
        return -np.inf
    return 0.0


def initialize_walkers(initial_guess: np.ndarray, seed: int) -> np.ndarray:
    """Create valid starting walkers using the original scatter sizes."""
    rng = np.random.default_rng(seed)
    scatter = np.array([5.0, 5.0, 0.2, 0.2, 0.05, 0.05, 0.5, 0.05])
    positions = []
    while len(positions) < N_WALKERS:
        trial = initial_guess + scatter * rng.standard_normal(len(initial_guess))
        if np.isfinite(log_prior(trial)):
            positions.append(trial)
    return np.asarray(positions)


def load_observations_cgs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load wavelength and cgs F_nu columns, validate them, and sort."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("Input must contain exactly two numeric columns.")
    valid = np.all(np.isfinite(data), axis=1) & (data[:, 0] > 0.0) & (data[:, 1] > 0.0)
    data = data[valid]
    order = np.argsort(data[:, 0])
    wavelength_micron = data[order, 0]
    flux_cgs = data[order, 1]
    return wavelength_micron, flux_cgs


def run_mcmc(
    lam_fit_data: np.ndarray,
    flux_fit_cgs: np.ndarray,
    solid_angle_sr: float,
    interpolators: dict[str, interp1d],
    steps: int,
    seed: int,
) -> tuple[emcee.EnsembleSampler, np.ndarray]:
    """Run the single whole-nebula MCMC and return its posterior samples."""
    # The input array is already cgs; no unit conversion occurs here.
    flux_obs_cgs = flux_fit_cgs
    yerr_cgs = np.sqrt(
        (ERROR_FACTOR * flux_obs_cgs) ** 2 + BACKGROUND_NOISE_CGS**2
    )

    def log_probability(theta: np.ndarray) -> float:
        prior = log_prior(theta)
        if not np.isfinite(prior):
            return -np.inf
        flux_model = model_flux_cgs(
            lam_fit_data, theta, solid_angle_sr, interpolators
        )
        if not np.all(np.isfinite(flux_model)) or np.any(flux_model <= 0.0):
            return -np.inf

        yerr_log10 = yerr_cgs / (flux_obs_cgs * np.log(10.0))
        residual = (
            np.log10(flux_model) - np.log10(flux_obs_cgs)
        ) / yerr_log10
        return prior - 0.5 * np.sum(residual**2)

    initial_guess = np.array(
        [150.0, 250.0, -2.3, -4.3, 0.75, 0.20, 3.0, 0.10]
    )
    positions = initialize_walkers(initial_guess, seed)
    np.random.seed(seed)
    sampler = emcee.EnsembleSampler(N_WALKERS, len(initial_guess), log_probability)
    print(f"Running one whole-Homunculus MCMC: {N_WALKERS} walkers x {steps} steps")
    sampler.run_mcmc(positions, steps, progress=True)

    discard = min(DISCARD, max(0, steps // 5))
    samples = sampler.get_chain(discard=discard, thin=THIN, flat=True)
    if samples.size == 0:
        raise RuntimeError("No posterior samples remain; increase --steps.")
    return sampler, samples


def posterior_curves(
    samples: np.ndarray,
    lam_model: np.ndarray,
    solid_angle_sr: float,
    interpolators: dict[str, interp1d],
    seed: int,
    max_draws: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the posterior interval and one internally additive model.

    The shaded limits are pointwise posterior percentiles.  The central total,
    dense, and rare curves are all evaluated at the same coordinatewise-median
    parameter vector, so the two displayed components sum exactly to the
    displayed total.
    """
    rng = np.random.default_rng(seed + 1)
    count = min(max_draws, len(samples))
    indices = rng.choice(len(samples), size=count, replace=False)
    curves_cgs = np.asarray(
        [
            model_flux_cgs(
                lam_model, samples[index], solid_angle_sr, interpolators
            )
            for index in indices
        ]
    )
    model_p16, _, model_p84 = np.percentile(
        curves_cgs, [16.0, 50.0, 84.0], axis=0
    )
    median_theta = np.median(samples, axis=0)
    dense_cgs, rare_cgs = model_flux_components_cgs(
        lam_model, median_theta, solid_angle_sr, interpolators
    )
    model_central_cgs = dense_cgs + rare_cgs
    return (
        model_p16,
        model_central_cgs,
        model_p84,
        dense_cgs,
        rare_cgs,
    )


def fit_diagnostics(
    lam_observed: np.ndarray,
    flux_observed_cgs: np.ndarray,
    lam_model: np.ndarray,
    flux_model_cgs: np.ndarray,
) -> tuple[float, int, float, float]:
    """Return chi-square, degrees of freedom, reduced chi-square, and RMS ratio.

    These numbers use the same independent 5%-plus-floor log-flux error model
    as the likelihood.  They are descriptive only: digitized neighboring trace
    points are correlated and the wavelength-dependent ISO aperture adds a
    systematic uncertainty that this likelihood does not model.
    """
    fit_mask = (lam_observed >= LAM_MIN) & (lam_observed <= LAM_MAX)
    observed = flux_observed_cgs[fit_mask]
    modeled = np.interp(lam_observed[fit_mask], lam_model, flux_model_cgs)
    error_cgs = np.sqrt(
        (ERROR_FACTOR * observed) ** 2 + BACKGROUND_NOISE_CGS**2
    )
    error_log10 = error_cgs / (observed * np.log(10.0))
    residual = (np.log10(modeled) - np.log10(observed)) / error_log10
    chi_square = float(np.sum(residual**2))
    degrees_of_freedom = int(np.count_nonzero(fit_mask) - len(PARAMETER_NAMES))
    reduced_chi_square = chi_square / degrees_of_freedom
    rms_fractional_ratio = float(np.sqrt(np.mean((observed / modeled - 1.0) ** 2)))
    return chi_square, degrees_of_freedom, reduced_chi_square, rms_fractional_ratio


def write_summary(
    path: Path,
    samples: np.ndarray,
    sampler: emcee.EnsembleSampler,
    area_arcsec2: float,
    n_fit: int,
    n_total: int,
    chi_square: float,
    degrees_of_freedom: int,
    reduced_chi_square: float,
    rms_fractional_ratio: float,
    seed: int,
) -> None:
    """Write a compact, reproducible text summary of the posterior."""
    percentiles = np.percentile(samples, [16.0, 50.0, 84.0], axis=0)
    discard = min(DISCARD, max(0, sampler.iteration // 5))
    tau = sampler.get_autocorr_time(discard=discard, tol=0)
    post_burn_steps = sampler.iteration - discard
    needed_steps = int(np.ceil(50.0 * np.max(tau)))
    convergence_status = "YES" if post_burn_steps >= needed_steps else "NO"
    lines = [
        "Whole-Homunculus two-component MCMC",
        "source = cgs conversion of Smith et al. 2003 Figure 8 digitization",
        "input_flux_unit = erg s^-1 cm^-2 Hz^-1",
        "likelihood_flux_unit = erg s^-1 cm^-2 Hz^-1",
        "reported_and_plotted_flux_unit = erg s^-1 cm^-2 Hz^-1",
        "fixed_dust_mass_fractions = silicate:0.990,corundum:0.005,iron:0.005",
        "f_dense is fitted; f_rare = 1 - f_dense",
        f"projected_area_arcsec2 = {area_arcsec2:.9f}",
        f"fitted_points_2_to_100_micron = {n_fit}",
        f"all_observed_points = {n_total}",
        f"descriptive_chi_square = {chi_square:.8g}",
        f"degrees_of_freedom = {degrees_of_freedom}",
        f"descriptive_reduced_chi_square = {reduced_chi_square:.8g}",
        f"rms_observed_over_model_minus_one = {rms_fractional_ratio:.8g}",
        "diagnostic_caveat = digitized trace points are correlated and aperture systematics are omitted",
        f"random_seed = {seed}",
        f"walkers = {N_WALKERS}",
        f"chain_steps = {sampler.iteration}",
        f"discarded_steps = {discard}",
        f"thinning = {THIN}",
        f"mean_acceptance_fraction = {np.mean(sampler.acceptance_fraction):.6f}",
        f"formal_50tau_convergence = {convergence_status}",
        f"post_burn_steps = {post_burn_steps}",
        f"approximately_needed_steps = {needed_steps}",
        "",
        "parameter,median,p16,p84",
    ]
    for name, p16, median, p84 in zip(PARAMETER_NAMES, *percentiles):
        lines.append(f"{name},{median:.10g},{p16:.10g},{p84:.10g}")
    f_p16, f_median, f_p84 = percentiles[:, -1]
    lines.append(
        f"f_rare_area,{1.0 - f_median:.10g},{1.0 - f_p84:.10g},{1.0 - f_p16:.10g}"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_posterior_results(
    samples: np.ndarray,
    sampler: emcee.EnsembleSampler,
) -> None:
    """Print the fitted MCMC values and a simple convergence diagnostic."""
    percentiles = np.percentile(samples, [16.0, 50.0, 84.0], axis=0)
    print("\n=== Whole-Homunculus MCMC results ===")
    print("value = median (-16th, +84th percentile distance)")
    for name, p16, median, p84 in zip(PARAMETER_NAMES, *percentiles):
        print(
            f"{name}: {median:.6g} "
            f"(-{median - p16:.3g}, +{p84 - median:.3g})"
        )

    f_p16, f_median, f_p84 = percentiles[:, -1]
    print(
        f"f_rare_area: {1.0 - f_median:.6g} "
        f"(-{f_p84 - f_median:.3g}, +{f_median - f_p16:.3g})"
    )
    print(f"Sigma_dense_g_cm^-2: {10.0**percentiles[1, 2]:.6g}")
    print(f"Sigma_rare_g_cm^-2: {10.0**percentiles[1, 3]:.6g}")
    print(f"mean_acceptance_fraction: {np.mean(sampler.acceptance_fraction):.6f}")

    discard = min(DISCARD, max(0, sampler.iteration // 5))
    tau = sampler.get_autocorr_time(discard=discard, tol=0)
    post_burn_steps = sampler.iteration - discard
    needed = int(np.ceil(50.0 * np.max(tau)))
    status = "YES" if post_burn_steps >= needed else "NO"
    print(f"formal_50tau_convergence: {status}")
    print(f"post_burn_steps: {post_burn_steps}; approximately_needed: {needed}")


def plot_fit(
    path: Path,
    lam_all: np.ndarray,
    flux_all_cgs: np.ndarray,
    lam_model: np.ndarray,
    model_p16: np.ndarray,
    model_central: np.ndarray,
    model_p84: np.ndarray,
    dense_central: np.ndarray,
    rare_central: np.ndarray,
) -> None:
    """Plot all observations, the fitted interval, and the posterior MCMC model."""
    in_range = (lam_all >= LAM_MIN) & (lam_all <= LAM_MAX)
    central_at_data = np.interp(lam_all[in_range], lam_model, model_central)

    fig, (ax_sed, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(8.2, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.06},
    )

    ax_sed.scatter(
        lam_all[in_range],
        flux_all_cgs[in_range],
        s=18,
        color="#171717",
        label="Observed whole Homunculus (cgs; fit range)",
        zorder=3,
    )
    if np.any(~in_range):
        ax_sed.scatter(
            lam_all[~in_range],
            flux_all_cgs[~in_range],
            s=18,
            facecolors="none",
            edgecolors="#777777",
            label="Observed outside 2–100 µm model range",
            zorder=2,
        )
    ax_sed.fill_between(
        lam_model,
        model_p16,
        model_p84,
        color="#c94c4c",
        alpha=0.24,
        linewidth=0,
        label="MCMC 16–84% interval",
    )
    ax_sed.plot(
        lam_model,
        model_central,
        color="#a62326",
        linewidth=2.2,
        label="Model at median parameters",
    )
    ax_sed.plot(
        lam_model,
        dense_central,
        color="#d37728",
        linestyle="--",
        linewidth=1.5,
        label="Integrated dense fraction",
    )
    ax_sed.plot(
        lam_model,
        rare_central,
        color="#2a648f",
        linestyle=":",
        linewidth=1.8,
        label="Integrated rare fraction",
    )
    ax_sed.set_xscale("log")
    ax_sed.set_yscale("log")
    ax_sed.set_ylabel(r"$F_\nu$ (erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$)")
    ax_sed.set_title("Whole Homunculus: observed and modeled cgs flux density")
    # Keep tiny component tails from compressing the observation/model panel.
    visible_positive = np.concatenate([flux_all_cgs, model_central])
    visible_positive = visible_positive[visible_positive > 0.0]
    ax_sed.set_ylim(visible_positive.min() / 2.0, visible_positive.max() * 2.0)
    ax_sed.grid(True, which="both", alpha=0.18)
    ax_sed.legend(frameon=False, fontsize=9)

    ratio = flux_all_cgs[in_range] / central_at_data
    ax_ratio.scatter(lam_all[in_range], ratio, s=18, color="#171717")
    ax_ratio.axhline(1.0, color="#a62326", linewidth=1.4)
    ax_ratio.set_xscale("log")
    ax_ratio.set_xlabel(r"Wavelength ($\mu$m)")
    ax_ratio.set_ylabel("Obs./model")
    ax_ratio.grid(True, which="both", alpha=0.18)
    ax_ratio.set_xlim(lam_all.min() * 0.95, lam_all.max() * 1.05)

    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_direct_overlay(
    path: Path,
    lam_all: np.ndarray,
    flux_all_cgs: np.ndarray,
    lam_model: np.ndarray,
    model_p16: np.ndarray,
    model_central: np.ndarray,
    model_p84: np.ndarray,
    dense_central: np.ndarray,
    rare_central: np.ndarray,
    keep_open: bool = False,
) -> None:
    """Put observed and modeled cgs F_nu on one axis."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.scatter(
        lam_all,
        flux_all_cgs,
        s=19,
        color="#171717",
        label="Observed whole Homunculus (cgs)",
        zorder=4,
    )
    ax.fill_between(
        lam_model,
        model_p16,
        model_p84,
        color="#c94c4c",
        alpha=0.22,
        linewidth=0,
        label="MCMC 16–84%",
    )
    ax.plot(lam_model, model_central, color="#a62326", linewidth=2.3,
            label="Total model at median parameters")
    ax.plot(lam_model, dense_central, color="#d37728", linestyle="--",
            linewidth=1.5, label="Integrated dense fraction")
    ax.plot(lam_model, rare_central, color="#2a648f", linestyle=":",
            linewidth=1.8, label="Integrated rare fraction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lam_all.min() * 0.95, lam_all.max() * 1.05)
    # Scale the panel to the requested observation-versus-total comparison.
    # Component tails may fall below it without compressing the main curves.
    visible_positive = np.concatenate([flux_all_cgs, model_central])
    visible_positive = visible_positive[visible_positive > 0.0]
    ax.set_ylim(visible_positive.min() / 2.0, visible_positive.max() * 2.0)
    ax.set_xlabel(r"Wavelength ($\mu$m)")
    ax.set_ylabel(r"$F_\nu$ (erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$)")
    ax.set_title("Observed and integrated lobe model on the same cgs scale")
    ax.grid(True, which="both", alpha=0.18)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    if not keep_open:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/maggi/ηCar "),
        help="Directory containing the three optical-constant files.",
    )
    parser.add_argument(
        "--observations",
        type=Path,
        default=None,
        help="Figure 8 wavelength/micron and cgs F_nu CSV.",
    )
    parser.add_argument(
        "--area-arcsec2", type=float, default=DEFAULT_AREA_ARCSEC2
    )
    parser.add_argument("--steps", type=int, default=N_STEPS)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the graph without opening a window at the end.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("whole_homunculus_mcmc_output"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.area_arcsec2 <= 0.0:
        raise ValueError("--area-arcsec2 must be positive.")
    if args.steps <= THIN:
        raise ValueError(f"--steps must be greater than {THIN}.")

    data_dir = args.data_dir.expanduser().resolve()
    observations = (
        args.observations.expanduser().resolve()
        if args.observations is not None
        else Path(__file__).resolve().parent / "homunculus_obs_flux_cgs.csv"
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # The companion data file has already been converted; this run is cgs-only.
    lam_all, flux_all_cgs = load_observations_cgs(observations)
    fit_mask = (lam_all >= LAM_MIN) & (lam_all <= LAM_MAX)
    lam_fit_data = lam_all[fit_mask]
    flux_fit_cgs = flux_all_cgs[fit_mask]
    if len(lam_fit_data) == 0:
        raise ValueError("No observations fall inside the 2–100 micron model range.")

    solid_angle_sr = args.area_arcsec2 * ARCSEC_TO_RAD**2
    print(f"Observed points: {len(lam_all)} total; {len(lam_fit_data)} fitted")
    print(f"Loaded cgs Figure 8 data: {observations}")
    print("All input, likelihood, posterior, and plotted flux values are cgs")
    print("Fixed dust fractions: silicate=0.990, corundum=0.005, iron=0.005")
    print("Dense fraction f is an MCMC parameter; rare fraction = 1 - f")
    print(f"Two-lobe projected area = {args.area_arcsec2:.6f} arcsec^2")

    optical_constants = load_optical_constants(data_dir)
    interpolators = precompute_kappa_interpolators(optical_constants)
    sampler, samples = run_mcmc(
        lam_fit_data,
        flux_fit_cgs,
        solid_angle_sr,
        interpolators,
        args.steps,
        args.seed,
    )

    lam_model = LAM_GRID.copy()
    model_p16, model_central, model_p84, dense_central, rare_central = posterior_curves(
        samples,
        lam_model,
        solid_angle_sr,
        interpolators,
        args.seed,
    )
    chi_square, degrees_of_freedom, reduced_chi_square, rms_fractional_ratio = (
        fit_diagnostics(
            lam_all,
            flux_all_cgs,
            lam_model,
            model_central,
        )
    )

    plot_path = output_dir / "whole_homunculus_mcmc_fit.png"
    overlay_path = output_dir / "whole_homunculus_observed_vs_model_cgs.png"
    summary_path = output_dir / "whole_homunculus_mcmc_summary.txt"
    samples_path = output_dir / "whole_homunculus_mcmc_samples.npz"
    plot_fit(
        plot_path,
        lam_all,
        flux_all_cgs,
        lam_model,
        model_p16,
        model_central,
        model_p84,
        dense_central,
        rare_central,
    )
    plot_direct_overlay(
        overlay_path,
        lam_all,
        flux_all_cgs,
        lam_model,
        model_p16,
        model_central,
        model_p84,
        dense_central,
        rare_central,
        keep_open=not args.no_show,
    )
    write_summary(
        summary_path,
        samples,
        sampler,
        args.area_arcsec2,
        len(lam_fit_data),
        len(lam_all),
        chi_square,
        degrees_of_freedom,
        reduced_chi_square,
        rms_fractional_ratio,
        args.seed,
    )
    np.savez_compressed(
        samples_path,
        samples=samples,
        parameter_names=np.asarray(PARAMETER_NAMES),
        wavelength_micron=lam_model,
        observed_wavelength_micron=lam_all,
        observed_flux_cgs=flux_all_cgs,
        model_p16_cgs=model_p16,
        model_at_median_parameters_cgs=model_central,
        model_p84_cgs=model_p84,
        dense_at_median_parameters_cgs=dense_central,
        rare_at_median_parameters_cgs=rare_central,
        descriptive_chi_square=chi_square,
        degrees_of_freedom=degrees_of_freedom,
        descriptive_reduced_chi_square=reduced_chi_square,
        rms_observed_over_model_minus_one=rms_fractional_ratio,
        fixed_dust_fractions=np.asarray(
            [FRACTION_SILICATE, FRACTION_CORUNDUM, FRACTION_IRON]
        ),
        area_arcsec2=args.area_arcsec2,
        solid_angle_sr=solid_angle_sr,
    )

    print_posterior_results(samples, sampler)
    print("\n=== Descriptive fit diagnostic ===")
    print(f"chi_square / dof = {chi_square:.3f} / {degrees_of_freedom}")
    print(f"reduced_chi_square = {reduced_chi_square:.3f}")
    print(f"RMS(Observed/Model - 1) = {rms_fractional_ratio:.3%}")
    print("Caveat: digitized trace points are correlated; aperture systematics are omitted.")
    print(f"Saved plot: {plot_path}")
    print(f"Saved direct overlay: {overlay_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved posterior: {samples_path}")
    if not args.no_show:
        print("Opening the final graph. Close its window to exit.")
        plt.show()


if __name__ == "__main__":
    main()
