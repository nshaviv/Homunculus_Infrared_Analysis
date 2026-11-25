"""Single-phase dictated-tau model with a shared calibration amplitude.

This module is a non-destructive wrapper around :mod:`single_phase_fit`.
It preserves the archived model's five physical coordinates, fixed optical
depths, composition, opacity calculation, and grain-size prior.  A sixth
coordinate ``A`` applies one common multiplicative calibration to both areas
at every wavelength after the physical spectra have been calculated.

The adopted pointwise linear uncertainty is

    sigma_F = sqrt((0.05 F_obs)**2 + (3 Jy)**2).

Because the requested likelihood is multiplicative/logarithmic, its exact
moment-matched lognormal width is used rather than the first-order delta rule:

    sigma_lnF = sqrt(log(1 + (sigma_F/F_obs)**2)).

The likelihood is Gaussian in log10 flux with
``sigma_log10F = sigma_lnF / ln(10)``.  This choice treats equal flux ratios
symmetrically while retaining the 3-Jy floor in the supplied linear-error
budget.  The calibration prior is ``A ~ Normal(1, 0.15**2)``, restricted to
``A > 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import single_phase_fit as publication


FRACTIONAL_FLUX_ERROR = 0.05
BACKGROUND_NOISE_JY = 3.0
BACKGROUND_NOISE_CGS = BACKGROUND_NOISE_JY * 1.0e-23
CALIBRATION_PRIOR_MEAN = 1.0
CALIBRATION_PRIOR_SIGMA = 0.15

PARAMETER_NAMES = publication.PARAMETER_NAMES + (
    "global_calibration_amplitude",
)
TRANSFORMED_PARAMETER_NAMES = (
    "T_region1_K",
    "T_region2_K",
    "log10_a_small_micron",
    "log10_a_large_micron",
    "slope_q",
    "global_calibration_amplitude",
)
INITIAL_PHYSICAL = np.asarray([140.0, 250.0, 0.2, 4.0, 3.5, 1.0])
INITIAL_TRANSFORMED = np.asarray(
    [140.0, 250.0, np.log10(0.2), np.log10(4.0), 3.5, 1.0]
)
WALKER_SCATTER = np.asarray([5.0, 5.0, 0.035, 0.060, 0.10, 0.03])


def load_region_data(data_dir, filename: str, name: str):
    """Load one area with the exact 5%-plus-3-Jy linear error budget."""
    return publication.load_region_data(
        data_dir,
        filename,
        name,
        FRACTIONAL_FLUX_ERROR,
        BACKGROUND_NOISE_CGS,
    )


def exact_sigma_log10(flux: np.ndarray, sigma_flux: np.ndarray) -> np.ndarray:
    """Return the exact moment-matched lognormal standard deviation in dex."""
    flux = np.asarray(flux, dtype=float)
    sigma_flux = np.asarray(sigma_flux, dtype=float)
    if np.any(flux <= 0.0) or np.any(sigma_flux < 0.0):
        raise ValueError("Positive flux and non-negative uncertainty required.")
    fractional_variance = (sigma_flux / flux) ** 2
    return np.sqrt(np.log1p(fractional_variance)) / np.log(10.0)


def transformed_to_physical(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    result = theta.copy()
    result[..., 2] = 10.0 ** result[..., 2]
    result[..., 3] = 10.0 ** result[..., 3]
    return result


def physical_to_transformed(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    result = theta.copy()
    result[..., 2] = np.log10(result[..., 2])
    result[..., 3] = np.log10(result[..., 3])
    return result


@dataclass(frozen=True)
class PriorBounds:
    temperature_min: float = 50.0
    temperature_max: float = 800.0
    radius_min: float = 0.1
    radius_max: float = 10.0
    slope_min: float = 2.0
    slope_max: float = 5.0


class PreparedSinglePhaseModel:
    """Precomputed data-wavelength opacity evaluator for MCMC proposals."""

    def __init__(
        self,
        area1,
        area2,
        opacity,
        *,
        lambda_reference: float = 18.0,
        tau_area1: float = 0.3,
        tau_area2: float = 0.1,
        size_integration_points: int = 64,
        bounds: PriorBounds | None = None,
    ) -> None:
        self.area1 = area1
        self.area2 = area2
        self.opacity = opacity
        self.lambda_reference = float(lambda_reference)
        self.tau_area1 = float(tau_area1)
        self.tau_area2 = float(tau_area2)
        self.size_integration_points = int(size_integration_points)
        self.bounds = bounds or PriorBounds()
        self.evaluation_wavelength = np.unique(
            np.concatenate(
                [
                    area1.wavelength_micron,
                    area2.wavelength_micron,
                    np.asarray([self.lambda_reference]),
                ]
            )
        )
        self.mixture_evaluation_grid = publication.interpolate_wavelength_grid(
            opacity.mixture, self.evaluation_wavelength
        )
        self.sigma_log10_area1 = exact_sigma_log10(
            area1.flux_cgs, area1.error_cgs
        )
        self.sigma_log10_area2 = exact_sigma_log10(
            area2.flux_cgs, area2.error_cgs
        )

    def log_prior(self, theta_transformed: np.ndarray) -> float:
        theta = np.asarray(theta_transformed, dtype=float)
        if theta.shape != (len(PARAMETER_NAMES),):
            return -np.inf
        temperature1, temperature2, log_a_small, log_a_large, slope, amplitude = theta
        bounds = self.bounds
        if not (bounds.temperature_min <= temperature1 <= bounds.temperature_max):
            return -np.inf
        if not (bounds.temperature_min <= temperature2 <= bounds.temperature_max):
            return -np.inf
        if not (
            np.log10(bounds.radius_min)
            <= log_a_small
            < log_a_large
            <= np.log10(bounds.radius_max)
        ):
            return -np.inf
        if not (bounds.slope_min <= slope <= bounds.slope_max):
            return -np.inf
        if not np.isfinite(amplitude) or amplitude <= 0.0:
            return -np.inf
        return float(
            -0.5
            * ((amplitude - CALIBRATION_PRIOR_MEAN) / CALIBRATION_PRIOR_SIGMA) ** 2
        )

    def evaluate_transformed(
        self, theta_transformed: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | np.ndarray]]:
        physical = transformed_to_physical(theta_transformed)
        temperature1, temperature2, a_small, a_large, slope, amplitude = physical
        kappa_evaluation = publication.effective_kappa_powerlaw(
            a_small,
            a_large,
            slope,
            self.mixture_evaluation_grid,
            self.size_integration_points,
        )
        kappa_reference = float(
            np.interp(
                self.lambda_reference,
                self.evaluation_wavelength,
                kappa_evaluation,
            )
        )
        kappa_area1 = np.interp(
            self.area1.wavelength_micron,
            self.evaluation_wavelength,
            kappa_evaluation,
        )
        kappa_area2 = np.interp(
            self.area2.wavelength_micron,
            self.evaluation_wavelength,
            kappa_evaluation,
        )
        intrinsic1, tau1, sigma1 = publication.flux_from_dictated_tau(
            self.area1.wavelength_micron,
            temperature1,
            kappa_area1,
            kappa_reference,
            self.tau_area1,
        )
        intrinsic2, tau2, sigma2 = publication.flux_from_dictated_tau(
            self.area2.wavelength_micron,
            temperature2,
            kappa_area2,
            kappa_reference,
            self.tau_area2,
        )
        state: dict[str, float | np.ndarray] = {
            "intrinsic_flux_area1": intrinsic1,
            "intrinsic_flux_area2": intrinsic2,
            "tau_area1": tau1,
            "tau_area2": tau2,
            "sigma_dust_area1_g_cm2": sigma1,
            "sigma_dust_area2_g_cm2": sigma2,
            "kappa_reference_cm2_g": kappa_reference,
            "global_calibration_amplitude": amplitude,
        }
        return amplitude * intrinsic1, amplitude * intrinsic2, state

    @staticmethod
    def _one_area_log_likelihood(
        model: np.ndarray,
        observed: np.ndarray,
        sigma_log10: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        if (
            np.any(model <= 0.0)
            or not np.all(np.isfinite(model))
            or not np.all(np.isfinite(observed))
        ):
            return -np.inf, np.inf, np.full_like(observed, np.nan)
        standardized = (np.log10(model) - np.log10(observed)) / sigma_log10
        chi_square = float(np.sum(standardized**2))
        normalization = float(np.sum(np.log(2.0 * np.pi * sigma_log10**2)))
        return float(-0.5 * (chi_square + normalization)), chi_square, standardized

    def likelihood_components(
        self, theta_transformed: np.ndarray
    ) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
        model1, model2, _ = self.evaluate_transformed(theta_transformed)
        loglike1, chi1, residual1 = self._one_area_log_likelihood(
            model1, self.area1.flux_cgs, self.sigma_log10_area1
        )
        loglike2, chi2, residual2 = self._one_area_log_likelihood(
            model2, self.area2.flux_cgs, self.sigma_log10_area2
        )
        return loglike1, loglike2, chi1, chi2, residual1, residual2

    def log_probability(self, theta_transformed: np.ndarray) -> float:
        prior = self.log_prior(theta_transformed)
        if not np.isfinite(prior):
            return -np.inf
        loglike1, loglike2, _, _, _, _ = self.likelihood_components(
            theta_transformed
        )
        if not np.isfinite(loglike1 + loglike2):
            return -np.inf
        return float(prior + loglike1 + loglike2)

    def initialize_walkers(
        self, number_walkers: int, generator: np.random.Generator
    ) -> np.ndarray:
        positions: list[np.ndarray] = []
        attempts = 0
        while len(positions) < number_walkers:
            trial = INITIAL_TRANSFORMED + WALKER_SCATTER * generator.standard_normal(
                len(PARAMETER_NAMES)
            )
            attempts += 1
            if np.isfinite(self.log_prior(trial)):
                positions.append(trial)
            if attempts > 200000:
                raise RuntimeError("Could not initialize valid walkers.")
        return np.asarray(positions)


def evaluate_physical_on_grid(
    theta_physical: np.ndarray,
    wavelength_micron: np.ndarray,
    opacity,
    *,
    lambda_reference: float = 18.0,
    tau_area1: float = 0.3,
    tau_area2: float = 0.1,
    size_integration_points: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | np.ndarray]]:
    """Evaluate both calibrated spectra on one arbitrary wavelength grid."""
    theta = np.asarray(theta_physical, dtype=float)
    temperature1, temperature2, a_small, a_large, slope, amplitude = theta
    wavelengths = np.unique(
        np.concatenate([np.asarray(wavelength_micron), [lambda_reference]])
    )
    mixture = publication.interpolate_wavelength_grid(opacity.mixture, wavelengths)
    kappa = publication.effective_kappa_powerlaw(
        a_small,
        a_large,
        slope,
        mixture,
        size_integration_points,
    )
    kappa_reference = float(np.interp(lambda_reference, wavelengths, kappa))
    kappa_target = np.interp(wavelength_micron, wavelengths, kappa)
    intrinsic1, tau1, sigma1 = publication.flux_from_dictated_tau(
        wavelength_micron,
        temperature1,
        kappa_target,
        kappa_reference,
        tau_area1,
    )
    intrinsic2, tau2, sigma2 = publication.flux_from_dictated_tau(
        wavelength_micron,
        temperature2,
        kappa_target,
        kappa_reference,
        tau_area2,
    )
    state: dict[str, float | np.ndarray] = {
        "intrinsic_flux_area1": intrinsic1,
        "intrinsic_flux_area2": intrinsic2,
        "tau_area1": tau1,
        "tau_area2": tau2,
        "sigma_dust_area1_g_cm2": sigma1,
        "sigma_dust_area2_g_cm2": sigma2,
        "kappa_reference_cm2_g": kappa_reference,
        "global_calibration_amplitude": amplitude,
    }
    return amplitude * intrinsic1, amplitude * intrinsic2, state
