"""Identifiable ten-coordinate form of the publication two-phase model.

This module preserves the publication model's opacity tables, data/error
model, projected covering fractions, beta-controlled temperature scaling,
independent Area-2 foreground/rear overlap, and LOS/radial conventions.  It
changes only the unidentifiable Area-1 density coordinates.

Let ``r = rho_dense,1 / rho_rare,1`` and let ``f1`` be the projected dense
covering fraction.  The fitted total Area-1 LOS column is partitioned as

    w_dense = f1*r / (f1*r + 1 - f1)
    w_rare  = (1-f1) / (f1*r + 1 - f1).

The weighted phase columns are then ``w*Sigma_total``.  No absolute volume
density and no inferred path length are introduced.  Cross-area grain sizes
use ratios of filling-factor-weighted radial material columns, which are
algebraically identical to the density ratios in the publication code after
the common Area-1 density scale cancels.

The default density-contrast prior is explicit and scale-invariant: uniform
in ``log10(r)`` from 0 to 6, or equivalently log-uniform in ``r`` from 1 to
1e6.  The upper bound is an argument so a controlled prior-sensitivity run
can be made without changing this source file.
"""

from __future__ import annotations

import numpy as np

import two_phase_aligned as publication


base = publication.base
geometry = publication.geometry

A_MIN_MICRON = publication.A_MIN_MICRON
A_MAX_MICRON = publication.A_MAX_MICRON
P_MIN = publication.P_MIN
P_MAX = publication.P_MAX
Q_MIN = publication.Q_MIN
Q_MAX = publication.Q_MAX

LOG_RATIO_MIN = 0.0
LOG_RATIO_DEFAULT_MAX = 6.0

PARAMETER_NAMES = (
    "area1_T_dense_K",
    "area1_T_rare_K",
    "p_size_distribution_shared",
    "q_density_size_shared",
    "area1_a_dense_max_micron",
    "area1_log10_rho_dense_over_rare",
    "area1_log10_sigma_total_LOS_g_cm2",
    "area2_log10_sigma_dense_total_LOS_g_cm2",
    "area2_log10_sigma_rare_total_LOS_g_cm2",
    "area2_corundum_fraction",
)

INITIAL_GUESS = np.asarray(
    [160.0, 420.0, 3.5, 0.5, 5.0, 2.0, -4.0, -3.5, -5.5, 0.005],
    dtype=float,
)

WALKER_SCATTER = np.asarray(
    [5.0, 8.0, 0.08, 0.10, 0.50, 0.20, 0.15, 0.15, 0.15, 0.001],
    dtype=float,
)


def derive_state(theta: np.ndarray) -> dict[str, float | np.ndarray]:
    """Derive columns, relative densities, sizes, and temperatures.

    All density quantities returned here are dimensionless ratios.  The
    revised state intentionally contains neither an arbitrary absolute
    density nor the path length that compensated it in the 11-coordinate
    parameterization.
    """
    (
        temperature_dense_1,
        temperature_rare_1,
        p_size,
        q_density_size,
        a_dense_1,
        log10_density_ratio_1,
        log_sigma_total_1,
        log_sigma_dense_2_total,
        log_sigma_rare_2_total,
        corundum_2,
    ) = np.asarray(theta, dtype=float)

    f1 = base.AREA1_FILLING_FRACTION
    f2 = base.AREA2_FILLING_FRACTION
    density_ratio_1 = 10.0**log10_density_ratio_1
    weight_denominator = f1 * density_ratio_1 + (1.0 - f1)
    weight_dense_1 = f1 * density_ratio_1 / weight_denominator
    weight_rare_1 = (1.0 - f1) / weight_denominator

    sigma_total_1_los = 10.0**log_sigma_total_1
    sigma_dense_1_weighted_los = weight_dense_1 * sigma_total_1_los
    sigma_rare_1_weighted_los = weight_rare_1 * sigma_total_1_los
    sigma_dense_1_weighted_radial = (
        base.AREA1_LOS_TO_RADIAL * sigma_dense_1_weighted_los
    )
    sigma_rare_1_weighted_radial = (
        base.AREA1_LOS_TO_RADIAL * sigma_rare_1_weighted_los
    )

    # Area-2 parameters remain total observed LOS columns through the
    # foreground and rear crossings.  Smith fixes their radial ratio, and
    # each wall then receives its own LOS projection.
    sigma_dense_2_total_los = 10.0**log_sigma_dense_2_total
    sigma_rare_2_total_los = 10.0**log_sigma_rare_2_total
    sigma_dense_2_front_radial = (
        sigma_dense_2_total_los / geometry.AREA2_TOTAL_LOS_PER_FRONT_RADIAL
    )
    sigma_rare_2_front_radial = (
        sigma_rare_2_total_los / geometry.AREA2_TOTAL_LOS_PER_FRONT_RADIAL
    )
    sigma_dense_2_back_radial = (
        geometry.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO
        * sigma_dense_2_front_radial
    )
    sigma_rare_2_back_radial = (
        geometry.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO
        * sigma_rare_2_front_radial
    )
    sigma_dense_2_front_los = (
        sigma_dense_2_front_radial / geometry.AREA2_FRONT_LOS_TO_RADIAL
    )
    sigma_rare_2_front_los = (
        sigma_rare_2_front_radial / geometry.AREA2_FRONT_LOS_TO_RADIAL
    )
    sigma_dense_2_back_los = (
        sigma_dense_2_back_radial / geometry.AREA2_BACK_LOS_TO_RADIAL
    )
    sigma_rare_2_back_los = (
        sigma_rare_2_back_radial / geometry.AREA2_BACK_LOS_TO_RADIAL
    )

    # These are the exact publication density ratios after eliminating the
    # common Area-1 density scale and its compensating path length:
    # rho_phase,2/rho_phase,1 =
    #     weighted radial column_phase,2 / weighted radial column_phase,1.
    dense_2_front_over_dense_1 = (
        f2 * sigma_dense_2_front_radial / sigma_dense_1_weighted_radial
    )
    rare_2_front_over_rare_1 = (
        (1.0 - f2)
        * sigma_rare_2_front_radial
        / sigma_rare_1_weighted_radial
    )
    dense_2_back_over_dense_1 = (
        f2 * sigma_dense_2_back_radial / sigma_dense_1_weighted_radial
    )
    rare_2_back_over_rare_1 = (
        (1.0 - f2)
        * sigma_rare_2_back_radial
        / sigma_rare_1_weighted_radial
    )

    # Grain growth depends only on density ratios.  In Area 1,
    # rho_rare/rho_dense = 1/r by definition.
    a_rare_1 = a_dense_1 * 10.0 ** (
        -log10_density_ratio_1 * q_density_size
    )
    a_dense_2_front = a_dense_1 * (
        dense_2_front_over_dense_1**q_density_size
    )
    a_rare_2_front = a_rare_1 * (
        rare_2_front_over_rare_1**q_density_size
    )
    a_dense_2_back = a_dense_1 * (
        dense_2_back_over_dense_1**q_density_size
    )
    a_rare_2_back = a_rare_1 * (
        rare_2_back_over_rare_1**q_density_size
    )

    return {
        "T_dense_1": temperature_dense_1,
        "T_rare_1": temperature_rare_1,
        "T_dense_2_front": (
            geometry.AREA2_FRONT_TEMPERATURE_SCALE * temperature_dense_1
        ),
        "T_rare_2_front": (
            geometry.AREA2_FRONT_TEMPERATURE_SCALE * temperature_rare_1
        ),
        "T_dense_2_back": (
            geometry.AREA2_BACK_TEMPERATURE_SCALE * temperature_dense_1
        ),
        "T_rare_2_back": (
            geometry.AREA2_BACK_TEMPERATURE_SCALE * temperature_rare_1
        ),
        "p_size": p_size,
        "q_density_size": q_density_size,
        "a_dense_1": a_dense_1,
        "a_rare_1": a_rare_1,
        "a_dense_2_front": a_dense_2_front,
        "a_rare_2_front": a_rare_2_front,
        "a_dense_2_back": a_dense_2_back,
        "a_rare_2_back": a_rare_2_back,
        "log10_density_ratio_1": log10_density_ratio_1,
        "density_ratio_1": density_ratio_1,
        "rho_rare_1_over_rho_dense_1": 1.0 / density_ratio_1,
        "rho_dense_2_front_over_rho_dense_1": dense_2_front_over_dense_1,
        "rho_rare_2_front_over_rho_rare_1": rare_2_front_over_rare_1,
        "rho_dense_2_back_over_rho_dense_1": dense_2_back_over_dense_1,
        "rho_rare_2_back_over_rho_rare_1": rare_2_back_over_rare_1,
        "weight_dense_1": weight_dense_1,
        "weight_rare_1": weight_rare_1,
        "sigma_total_1_los": sigma_total_1_los,
        "sigma_dense_1_weighted_los": sigma_dense_1_weighted_los,
        "sigma_rare_1_weighted_los": sigma_rare_1_weighted_los,
        "sigma_dense_1_weighted_radial": sigma_dense_1_weighted_radial,
        "sigma_rare_1_weighted_radial": sigma_rare_1_weighted_radial,
        "sigma_dense_2_total_los": sigma_dense_2_total_los,
        "sigma_rare_2_total_los": sigma_rare_2_total_los,
        "sigma_dense_2_front_los": sigma_dense_2_front_los,
        "sigma_rare_2_front_los": sigma_rare_2_front_los,
        "sigma_dense_2_back_los": sigma_dense_2_back_los,
        "sigma_rare_2_back_los": sigma_rare_2_back_los,
        "sigma_dense_2_front_radial": sigma_dense_2_front_radial,
        "sigma_rare_2_front_radial": sigma_rare_2_front_radial,
        "sigma_dense_2_back_radial": sigma_dense_2_back_radial,
        "sigma_rare_2_back_radial": sigma_rare_2_back_radial,
        "corundum_2": corundum_2,
        "iron_2": 1.0 - base.SILICATE_FRACTION - corundum_2,
    }


def build_kappas(
    state: dict[str, float | np.ndarray],
    wavelength_area1: np.ndarray,
    wavelength_area2: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build the six publication opacity curves implied by one state."""
    p_value = float(state["p_size"])
    area1_corundum = base.AREA1_CORUNDUM_FRACTION
    return {
        "dense_1": publication.powerlaw_mixed_kappa(
            p_value,
            float(state["a_dense_1"]),
            wavelength_area1,
            area1_corundum,
        ),
        "rare_1": publication.powerlaw_mixed_kappa(
            p_value,
            float(state["a_rare_1"]),
            wavelength_area1,
            area1_corundum,
        ),
        "dense_2_front": publication.powerlaw_mixed_kappa(
            p_value,
            float(state["a_dense_2_front"]),
            wavelength_area2,
            float(state["corundum_2"]),
        ),
        "rare_2_front": publication.powerlaw_mixed_kappa(
            p_value,
            float(state["a_rare_2_front"]),
            wavelength_area2,
            float(state["corundum_2"]),
        ),
        "dense_2_back": publication.powerlaw_mixed_kappa(
            p_value,
            float(state["a_dense_2_back"]),
            wavelength_area2,
            float(state["corundum_2"]),
        ),
        "rare_2_back": publication.powerlaw_mixed_kappa(
            p_value,
            float(state["a_rare_2_back"]),
            wavelength_area2,
            float(state["corundum_2"]),
        ),
    }


def evaluate_models(
    theta: np.ndarray,
    wavelength_area1: np.ndarray,
    wavelength_area2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | np.ndarray], dict[str, np.ndarray]]:
    """Evaluate Area 1 and independent-overlap Area 2 transfer."""
    state = derive_state(theta)
    kappas = build_kappas(state, wavelength_area1, wavelength_area2)

    tau_1 = (
        kappas["dense_1"] * state["sigma_dense_1_weighted_los"]
        + kappas["rare_1"] * state["sigma_rare_1_weighted_los"]
    )
    source_integral_1 = (
        kappas["dense_1"]
        * state["sigma_dense_1_weighted_los"]
        * base.planck_nu_from_wavelength(wavelength_area1, state["T_dense_1"])
        + kappas["rare_1"]
        * state["sigma_rare_1_weighted_los"]
        * base.planck_nu_from_wavelength(wavelength_area1, state["T_rare_1"])
    )
    intensity_1 = np.divide(
        -np.expm1(-tau_1) * source_integral_1,
        tau_1,
        out=np.zeros_like(tau_1),
        where=tau_1 > 0.0,
    )
    flux_1 = intensity_1 * base.PIXEL_SOLID_ANGLE_SR

    tau_dense_front = (
        kappas["dense_2_front"] * state["sigma_dense_2_front_los"]
    )
    tau_rare_front = (
        kappas["rare_2_front"] * state["sigma_rare_2_front_los"]
    )
    tau_dense_back = (
        kappas["dense_2_back"] * state["sigma_dense_2_back_los"]
    )
    tau_rare_back = (
        kappas["rare_2_back"] * state["sigma_rare_2_back_los"]
    )

    dense_front = base.planck_nu_from_wavelength(
        wavelength_area2, state["T_dense_2_front"]
    ) * -np.expm1(-tau_dense_front)
    rare_front = base.planck_nu_from_wavelength(
        wavelength_area2, state["T_rare_2_front"]
    ) * -np.expm1(-tau_rare_front)
    dense_back_intrinsic = base.planck_nu_from_wavelength(
        wavelength_area2, state["T_dense_2_back"]
    ) * -np.expm1(-tau_dense_back)
    rare_back_intrinsic = base.planck_nu_from_wavelength(
        wavelength_area2, state["T_rare_2_back"]
    ) * -np.expm1(-tau_rare_back)

    f2 = base.AREA2_FILLING_FRACTION
    front_intensity = f2 * dense_front + (1.0 - f2) * rare_front
    mean_front_transmission = (
        f2 * np.exp(-tau_dense_front)
        + (1.0 - f2) * np.exp(-tau_rare_front)
    )
    back_intrinsic_intensity = (
        f2 * dense_back_intrinsic + (1.0 - f2) * rare_back_intrinsic
    )
    front_flux = front_intensity * base.PIXEL_SOLID_ANGLE_SR
    back_intrinsic_flux = (
        back_intrinsic_intensity * base.PIXEL_SOLID_ANGLE_SR
    )
    back_seen_flux = mean_front_transmission * back_intrinsic_flux
    flux_2 = front_flux + back_seen_flux

    state["front_flux"] = front_flux
    state["back_intrinsic_flux"] = back_intrinsic_flux
    state["mean_front_transmission"] = mean_front_transmission
    state["back_seen_flux"] = back_seen_flux
    state["front_flux_fraction"] = np.divide(
        front_flux, flux_2, out=np.zeros_like(front_flux), where=flux_2 > 0.0
    )
    state["back_flux_fraction"] = np.divide(
        back_seen_flux,
        flux_2,
        out=np.zeros_like(back_seen_flux),
        where=flux_2 > 0.0,
    )
    state["tau_dense_front"] = tau_dense_front
    state["tau_rare_front"] = tau_rare_front
    state["tau_dense_back"] = tau_dense_back
    state["tau_rare_back"] = tau_rare_back
    return flux_1, flux_2, state, kappas


def log_prior(theta: np.ndarray, log_ratio_max: float = LOG_RATIO_DEFAULT_MAX) -> float:
    """Publication bounds with an explicit uniform log-density-ratio prior."""
    (
        temperature_dense_1,
        temperature_rare_1,
        p_size,
        q_density_size,
        a_dense_1,
        log10_density_ratio_1,
        log_sigma_total_1,
        log_sigma_dense_2_total,
        log_sigma_rare_2_total,
        corundum_2,
    ) = np.asarray(theta, dtype=float)
    if not (50.0 <= temperature_dense_1 < temperature_rare_1 <= 800.0):
        return -np.inf
    if not (P_MIN < p_size < P_MAX):
        return -np.inf
    if not (Q_MIN <= q_density_size <= Q_MAX):
        return -np.inf
    if not (A_MIN_MICRON < a_dense_1 <= A_MAX_MICRON):
        return -np.inf
    if not (LOG_RATIO_MIN <= log10_density_ratio_1 <= log_ratio_max):
        return -np.inf
    if not (-6.0 <= log_sigma_total_1 <= -1.0):
        return -np.inf
    if not (-6.0 <= log_sigma_dense_2_total <= -1.0):
        return -np.inf
    if not (-6.0 <= log_sigma_rare_2_total <= -3.5):
        return -np.inf
    if not (log_sigma_dense_2_total > log_sigma_rare_2_total):
        return -np.inf
    if not (0.0 <= corundum_2 <= 0.010):
        return -np.inf

    state = derive_state(theta)
    for name in (
        "T_dense_2_front",
        "T_rare_2_front",
        "T_dense_2_back",
        "T_rare_2_back",
    ):
        if not (50.0 <= state[name] <= 800.0):
            return -np.inf
    sizes = np.asarray(
        [
            state["a_dense_1"],
            state["a_rare_1"],
            state["a_dense_2_front"],
            state["a_rare_2_front"],
            state["a_dense_2_back"],
            state["a_rare_2_back"],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(sizes)):
        return -np.inf
    if np.any(sizes < A_MIN_MICRON) or np.any(sizes > A_MAX_MICRON):
        return -np.inf
    return 0.0


def log_likelihood_components(
    theta: np.ndarray,
    area1_data: tuple[np.ndarray, np.ndarray, np.ndarray],
    area2_data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[float, float]:
    model_1, model_2, _, _ = evaluate_models(
        theta, area1_data[0], area2_data[0]
    )
    return (
        base.one_area_log_likelihood(model_1, area1_data[1], area1_data[2]),
        base.one_area_log_likelihood(model_2, area2_data[1], area2_data[2]),
    )


def log_probability(
    theta: np.ndarray,
    area1_data: tuple[np.ndarray, np.ndarray, np.ndarray],
    area2_data: tuple[np.ndarray, np.ndarray, np.ndarray],
    log_ratio_max: float = LOG_RATIO_DEFAULT_MAX,
) -> float:
    prior = log_prior(theta, log_ratio_max)
    if not np.isfinite(prior):
        return -np.inf
    likelihood_1, likelihood_2 = log_likelihood_components(
        theta, area1_data, area2_data
    )
    if not np.isfinite(likelihood_1 + likelihood_2):
        return -np.inf
    return prior + likelihood_1 + likelihood_2


def initialize_walkers(
    number_walkers: int,
    generator: np.random.Generator,
    log_ratio_max: float = LOG_RATIO_DEFAULT_MAX,
) -> np.ndarray:
    positions: list[np.ndarray] = []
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
    """Apply the unchanged publication LOS/radial mass conventions."""
    samples = np.asarray(samples, dtype=float)
    sigma_los_1 = 10.0 ** samples[:, 6]
    sigma_los_2_total = (
        base.AREA2_FILLING_FRACTION * 10.0 ** samples[:, 7]
        + (1.0 - base.AREA2_FILLING_FRACTION) * 10.0 ** samples[:, 8]
    )
    sigma_radial_2_front = (
        sigma_los_2_total / geometry.AREA2_TOTAL_LOS_PER_FRONT_RADIAL
    )
    sigma_radial_2_back = (
        geometry.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO
        * sigma_radial_2_front
    )
    sigma_los_2_front = (
        sigma_radial_2_front / geometry.AREA2_FRONT_LOS_TO_RADIAL
    )
    sigma_los_2_back = (
        sigma_radial_2_back / geometry.AREA2_BACK_LOS_TO_RADIAL
    )
    sigma_radial_1 = base.AREA1_LOS_TO_RADIAL * sigma_los_1

    dust_corrected_2_front = (
        sigma_radial_2_front
        / geometry.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN
    )
    dust_corrected_2_back = (
        sigma_radial_2_back
        / geometry.AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN
    )
    dust_from_summed_los = sigma_los_2_total / (
        geometry.AREA2_FRONT_K_LOS_G_CM2_PER_MSUN
        + geometry.AREA2_BACK_K_LOS_G_CM2_PER_MSUN
    )
    if not np.allclose(
        sigma_los_2_front + sigma_los_2_back,
        sigma_los_2_total,
        rtol=1.0e-13,
        atol=0.0,
    ):
        raise RuntimeError("Area-2 LOS partition failed.")
    if not np.allclose(
        dust_corrected_2_front,
        dust_corrected_2_back,
        rtol=1.0e-13,
        atol=0.0,
    ):
        raise RuntimeError("Front/back corrected mass identity failed.")
    if not np.allclose(
        dust_corrected_2_front,
        dust_from_summed_los,
        rtol=1.0e-13,
        atol=0.0,
    ):
        raise RuntimeError("Summed-LOS mass identity failed.")
    return {
        "sigma_los_1": sigma_los_1,
        "sigma_radial_1": sigma_radial_1,
        "dust_uncorrected_1": (
            sigma_los_1 / base.AREA1_K_RADIAL_G_CM2_PER_MSUN
        ),
        "dust_corrected_1": (
            sigma_radial_1 / base.AREA1_K_RADIAL_G_CM2_PER_MSUN
        ),
        "sigma_los_2_total": sigma_los_2_total,
        "sigma_los_2_front": sigma_los_2_front,
        "sigma_los_2_back": sigma_los_2_back,
        "sigma_radial_2_front": sigma_radial_2_front,
        "sigma_radial_2_back": sigma_radial_2_back,
        "dust_uncorrected_2_front": (
            sigma_los_2_front
            / geometry.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN
        ),
        "dust_corrected_2_front": dust_corrected_2_front,
        "dust_corrected_2_back": dust_corrected_2_back,
    }


def mass_rows(samples: np.ndarray, maximum: np.ndarray) -> list[tuple[object, ...]]:
    arrays = calculate_mass_arrays(samples)
    best = calculate_mass_arrays(np.asarray(maximum)[None, :])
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
    rows: list[tuple[object, ...]] = []
    for label, key in quantities:
        values = factor * arrays[key]
        q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
        rows.append(
            (label, q16, median, q84, factor * best[key][0], "Msun")
        )
    return rows


def old_to_ratio_theta(old_theta: np.ndarray) -> np.ndarray:
    """Map an archived 11-coordinate vector to its identifiable coordinates."""
    old_theta = np.asarray(old_theta, dtype=float)
    if old_theta.shape != (11,):
        raise ValueError("Expected one 11-coordinate publication vector.")
    return np.asarray(
        [
            old_theta[0],
            old_theta[1],
            old_theta[2],
            old_theta[3],
            old_theta[4],
            old_theta[5] - old_theta[6],
            old_theta[7],
            old_theta[8],
            old_theta[9],
            old_theta[10],
        ],
        dtype=float,
    )
