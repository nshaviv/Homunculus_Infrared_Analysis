"""Identifiable two-phase model with one global calibration amplitude.

The first ten coordinates are the identifiable physical coordinates from
``two_phase_ratio_model``.  The eleventh is a positive linear amplitude ``A``
with prior ``Normal(1, 0.15**2)``, truncated only by ``A > 0``.

The user's phrase "multiplies everything" is implemented literally as

    F_model,reported(lambda, area) = A * F_model,physical(lambda, area)

for every wavelength in both areas.  In Area 2 the physical foreground and
attenuated-rear contributions are summed first; multiplying the complete
spectrum is algebraically equivalent to multiplying both displayed
components.  ``A`` does not enter any optical depth, temperature, grain-size,
column, LOS/radial conversion, or mass calculation.

The adopted likelihood is Gaussian in log10 flux.  Its linear flux
uncertainty follows the requested prescription

    sigma_F**2 = (0.05 * F_obs)**2 + (3 Jy)**2,

and is converted to the exact moment-matched lognormal width

    sigma_log10F = sqrt(log(1 + (sigma_F/F_obs)**2)) / ln(10).

This is the same convention used by the corresponding single-phase fit.
"""

from __future__ import annotations

import numpy as np

import two_phase_ratio_model as physical


base = physical.base
geometry = physical.geometry

FRACTIONAL_FLUX_ERROR = 0.05
BACKGROUND_NOISE_JY = 3.0
BACKGROUND_NOISE_CGS = BACKGROUND_NOISE_JY * 1.0e-23
CALIBRATION_PRIOR_MEAN = 1.0
CALIBRATION_PRIOR_SIGMA = 0.15

PARAMETER_NAMES = physical.PARAMETER_NAMES + ("global_calibration_amplitude",)
INITIAL_GUESS = np.concatenate([physical.INITIAL_GUESS, [1.0]])
WALKER_SCATTER = np.concatenate([physical.WALKER_SCATTER, [0.03]])


def load_flux_data(filename: str):
    """Load the adopted fluxes with the exact 5%-plus-3-Jy uncertainty."""
    table = np.loadtxt(base.resolve_input(filename), delimiter=",")
    wavelength = np.asarray(table[:, 0], dtype=float)
    flux = np.asarray(table[:, 1], dtype=float) * 1.0e-23
    keep = np.isfinite(wavelength) & np.isfinite(flux) & (flux > 0.0)
    wavelength = wavelength[keep]
    flux = flux[keep]
    uncertainty = np.sqrt(
        (FRACTIONAL_FLUX_ERROR * flux) ** 2 + BACKGROUND_NOISE_CGS**2
    )
    return wavelength, flux, uncertainty


def exact_sigma_log10(
    observed_flux: np.ndarray,
    linear_error: np.ndarray,
) -> np.ndarray:
    """Return the exact moment-matched lognormal width in dex."""
    observed_flux = np.asarray(observed_flux, dtype=float)
    linear_error = np.asarray(linear_error, dtype=float)
    if np.any(observed_flux <= 0.0) or np.any(linear_error < 0.0):
        raise ValueError("Fluxes must be positive and errors non-negative.")
    return np.sqrt(np.log1p((linear_error / observed_flux) ** 2)) / np.log(10.0)


def one_area_log_likelihood(
    model_flux: np.ndarray,
    observed_flux: np.ndarray,
    linear_error: np.ndarray,
) -> float:
    """Gaussian log-likelihood in log10 flux with exact lognormal widths."""
    if np.any(model_flux <= 0.0) or not np.all(np.isfinite(model_flux)):
        return -np.inf
    sigma_log10 = exact_sigma_log10(observed_flux, linear_error)
    residual = (
        np.log10(model_flux) - np.log10(observed_flux)
    ) / sigma_log10
    return -0.5 * float(np.sum(residual**2))


def derive_state(theta: np.ndarray) -> dict[str, object]:
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (len(PARAMETER_NAMES),):
        raise ValueError(f"Expected {len(PARAMETER_NAMES)} coordinates.")
    state = physical.derive_state(theta[:-1])
    state["global_calibration_amplitude"] = float(theta[-1])
    return state


def evaluate_models(theta, wavelength_area1, wavelength_area2):
    """Evaluate physical transfer, then globally scale both complete spectra."""
    theta = np.asarray(theta, dtype=float)
    amplitude = float(theta[-1])
    intrinsic_1, intrinsic_2, state, kappas = physical.evaluate_models(
        theta[:-1], wavelength_area1, wavelength_area2
    )

    # Keep explicit intrinsic copies for validation and audit.  The component
    # scaling below is only for decomposition plots; A is applied after the
    # physical foreground+rear transfer and never changes tau.
    state["intrinsic_flux_1"] = intrinsic_1.copy()
    state["intrinsic_flux_2"] = intrinsic_2.copy()
    state["intrinsic_front_flux"] = state["front_flux"].copy()
    state["intrinsic_back_seen_flux"] = state["back_seen_flux"].copy()
    state["global_calibration_amplitude"] = amplitude
    state["front_flux"] = amplitude * state["front_flux"]
    state["back_seen_flux"] = amplitude * state["back_seen_flux"]
    state["back_intrinsic_flux"] = amplitude * state["back_intrinsic_flux"]
    return amplitude * intrinsic_1, amplitude * intrinsic_2, state, kappas


def log_prior(
    theta: np.ndarray,
    log_ratio_max: float = physical.LOG_RATIO_DEFAULT_MAX,
) -> float:
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (len(PARAMETER_NAMES),):
        return -np.inf
    physical_prior = physical.log_prior(theta[:-1], log_ratio_max)
    if not np.isfinite(physical_prior):
        return -np.inf
    amplitude = float(theta[-1])
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        return -np.inf
    calibration_prior = -0.5 * (
        (amplitude - CALIBRATION_PRIOR_MEAN) / CALIBRATION_PRIOR_SIGMA
    ) ** 2
    return float(physical_prior + calibration_prior)


def log_likelihood_components(theta, area1_data, area2_data):
    model_1, model_2, _, _ = evaluate_models(
        theta, area1_data[0], area2_data[0]
    )
    return (
        one_area_log_likelihood(model_1, area1_data[1], area1_data[2]),
        one_area_log_likelihood(model_2, area2_data[1], area2_data[2]),
    )


def log_probability(
    theta,
    area1_data,
    area2_data,
    log_ratio_max: float = physical.LOG_RATIO_DEFAULT_MAX,
):
    prior = log_prior(theta, log_ratio_max)
    if not np.isfinite(prior):
        return -np.inf
    likelihood_1, likelihood_2 = log_likelihood_components(
        theta, area1_data, area2_data
    )
    if not np.isfinite(likelihood_1 + likelihood_2):
        return -np.inf
    return float(prior + likelihood_1 + likelihood_2)


def initialize_walkers(number_walkers, generator, log_ratio_max):
    positions = []
    attempts = 0
    while len(positions) < number_walkers:
        trial = INITIAL_GUESS + WALKER_SCATTER * generator.standard_normal(
            len(PARAMETER_NAMES)
        )
        attempts += 1
        if np.isfinite(log_prior(trial, log_ratio_max)):
            positions.append(trial)
        if attempts > 200000:
            raise RuntimeError("Could not initialize valid walkers.")
    return np.asarray(positions)


def calculate_mass_arrays(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Masses depend only on the ten physical coordinates, never on A."""
    samples = np.asarray(samples, dtype=float)
    return physical.calculate_mass_arrays(samples[:, :-1])


def mass_rows(samples: np.ndarray) -> list[tuple[object, ...]]:
    """Posterior mass intervals only; no MAP mass is reported."""
    arrays = calculate_mass_arrays(samples)
    factor = base.TOTAL_TO_DUST_FACTOR
    quantities = (
        ("area1_total_mass_without_LOS_correction", "dust_uncorrected_1"),
        ("area1_total_mass_with_LOS_correction", "dust_corrected_1"),
        (
            "area2_FRONT_ONLY_mass_without_LOS_correction",
            "dust_uncorrected_2_front",
        ),
        (
            "area2_FRONT_ONLY_mass_with_LOS_correction",
            "dust_corrected_2_front",
        ),
        (
            "area2_back_corrected_mass_CONSISTENCY_AUDIT_NOT_ADDED",
            "dust_corrected_2_back",
        ),
    )
    rows = []
    for label, key in quantities:
        values = factor * arrays[key]
        q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
        rows.append((label, q16, median, q84, "Msun"))
    return rows
