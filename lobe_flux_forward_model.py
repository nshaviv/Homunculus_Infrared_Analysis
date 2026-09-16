#!/usr/bin/env python3
"""Predict the integrated lobe spectrum without fitting the whole-nebula SED.

PURPOSE
-------
This is a forward calculation.  The two spatially resolved MCMC results are
treated as fixed anchors at absolute latitudes 60 and 80 degrees.  Parameters
are mapped over both lobes for |latitude| >= 10 degrees, the local emission is
integrated over projected sky area, and the result is compared with the cgs
Figure 8 digitization.  No parameter is optimized against Figure 8.

LATITUDE MAPPING AND PHYSICAL ASSUMPTIONS
-----------------------------------------
1. Latitude is measured from the equator.  Both lobes are axisymmetric and
   mirror-symmetric.  The equatorial |latitude| < 10 degree region is omitted.
2. The supplied dM/dOmega curve controls only RELATIVE column changes.  For
   each phase, Sigma(latitude) is the smoothly interpolated anchor column
   multiplied by dM/dOmega(latitude) divided by the correspondingly
   interpolated anchor dM/dOmega.  This reproduces both anchors exactly.
3. Area 1 reported sigma_d=f*rho_d*x and sigma_r=(1-f)*rho_r*x.  Those values
   already contain the fixed fractions.  They are divided by f and 1-f once
   to obtain phase columns before using any transfer equation.  This avoids
   multiplying by f twice.  Area 2 reported phase columns do not contain f.
4. A smoothstep weight changes from Area-1-like at 60 degrees to Area-2-like
   at 80 degrees.  It controls f, grain population, anchor columns, and the
   transition between the sideways mixed-slab and standard side-by-side
   transfer equations.  Values below 60 use the Area 1 regime; values above
   80 use Area 2.  This is an explicit heuristic, not a measurement.
5. Smith et al. (2003) Figure 3 is qualitative: it shows a warmer interior and
   cooler limb-brightened walls, but it contains no numerical f(latitude).
   It supports a smooth spatial transition only.  Figure 2, not Figure 3, is
   the quantitative color-temperature/optical-depth figure.
6. Dust temperatures are interpolated geometrically between the anchors.
   Away from them they are adjusted by T proportional to r^-0.4.  The exponent
   0.4 follows radiative equilibrium for emissivity proportional to lambda^-1.
   Radius is v(latitude) times a ballistic age of 152.9 years.  This makes
   material closer to the star hotter while preserving both anchor values.
7. Each latitude uses a linear mixture of the two fixed anchor opacity curves.
   This represents intermediate areas as mixtures of the two inferred grain
   populations.  The CSV also reports effective interpolated grain parameters.
8. Both opacity curves use fixed dust mass fractions: silicate=0.990,
   corundum=0.005, and iron=0.005.  Kappa is per gram of dust; all Sigma values
   used in the transfer equations are therefore dust columns in g cm^-2.
9. The supplied corundum table begins at 6.667 micron.  Its endpoint is held
   constant from 2 to 6.667 micron because no shorter-wave values are supplied.
10. Projected area per latitude comes from the velocity-derived axisymmetric
    shell viewed 41 degrees from its polar axis.  Its native calculated area is
    used by default.  A CLI override can instead impose an external total area;
    the previously used two-ellipse value was 76.092209932 arcsec^2.
11. Anchor columns are treated as effective observed-aperture columns, already
    containing the line-of-sight behavior present in those measurements.  The
    integration uses each unique projected sky area once; it does not add a
    second rear surface or apply an additional LOS correction.
12. Surface parameters are constant with azimuth at a given absolute latitude.
    Clumping, local illumination, mutual occultation, foreground extinction,
    scattering, emission lines, and the equatorial/core component are omitted.
13. Figure 8 is used only after the prediction is complete.  Its wavelength-
    dependent ISO aperture and digitization correlations are not modeled, so
    the residual is descriptive and is not assigned a formal significance.

LOCAL TRANSFER EQUATIONS
------------------------
Area 1 (mixed along the line of sight):

  Sigma_D,eff = f Sigma_D              Sigma_R,eff = (1-f) Sigma_R
  Sigma_tot   = Sigma_D,eff + Sigma_R,eff
  I_nu,side   = [1-exp(-kappa Sigma_tot)]
                [Sigma_D,eff B_nu(T_D)+Sigma_R,eff B_nu(T_R)]/Sigma_tot

Area 2 (side-by-side projected fractions):

  I_nu,std = f B_nu(T_D)[1-exp(-kappa Sigma_D)]
           +(1-f)B_nu(T_R)[1-exp(-kappa Sigma_R)]

The local intensity is (1-w2) I_nu,side + w2 I_nu,std.  Dense and rare terms
are retained separately, and F_nu is the sum of I_nu times projected dOmega.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import scipy.integrate

# PyMieScatt still imports scipy.integrate.trapz on some installations.
scipy.integrate.trapz = scipy.integrate.trapezoid

import matplotlib.pyplot as plt
import numpy as np
import PyMieScatt as ps
from scipy.interpolate import PchipInterpolator


# =============================================================================
# CONSTANTS AND FIXED ANCHORS
# =============================================================================

H_PLANCK = 6.626e-27                    # erg s
C_LIGHT = 3.0e10                       # cm s^-1
K_BOLTZMANN = 1.38e-16                 # erg K^-1
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
DISTANCE_CM = 7.1e21
BALLISTIC_AGE_YR = 152.9
AXIS_INCLINATION_FROM_LOS_DEG = 41.0
LATITUDE_CUTOFF_DEG = 10.0
REFERENCE_ELLIPSE_AREA_ARCSEC2 = 76.092209932

FRACTION_SILICATE = 0.990
FRACTION_CORUNDUM = 0.005
FRACTION_IRON = 0.005
RHO_G_CM3 = {"silicate": 3.2, "corundum": 3.9, "iron": 7.9}


@dataclass(frozen=True)
class Anchor:
    latitude_deg: float
    temperature_dense_k: float
    temperature_rare_k: float
    f_dense: float
    sigma_dense_phase_g_cm2: float
    sigma_rare_phase_g_cm2: float
    w_small: float
    a_small_micron: float
    a_large_micron: float


# Area 1 values already contain f in the reported component columns.  Convert
# them exactly once to phase columns for the unified equations above.
AREA1_F = 0.5000
AREA1 = Anchor(
    latitude_deg=60.0,
    temperature_dense_k=127.5,
    temperature_rare_k=461.0,
    f_dense=AREA1_F,
    sigma_dense_phase_g_cm2=5.2413e-4 / AREA1_F,
    sigma_rare_phase_g_cm2=1.1879e-6 / (1.0 - AREA1_F),
    w_small=0.511,
    a_small_micron=0.25,
    a_large_micron=4.84,
)

# Area 2 reported columns are already per-phase columns; f is outside the
# optical-depth terms in the standard transfer equation.
AREA2 = Anchor(
    latitude_deg=80.0,
    temperature_dense_k=118.5,
    temperature_rare_k=289.0,
    f_dense=0.4440,
    sigma_dense_phase_g_cm2=6.73e-3,
    sigma_rare_phase_g_cm2=2.83e-5,
    w_small=0.260,
    a_small_micron=0.27,
    a_large_micron=1.99,
)

LAM_GRID_MICRON = np.logspace(np.log10(2.0), np.log10(100.0), 600)


# =============================================================================
# INPUTS AND BASIC PHYSICS
# =============================================================================

def read_two_column_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a named two-column CSV and return sorted finite positive rows."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.dtype.names is None or len(data.dtype.names) != 2:
        raise ValueError(f"Expected exactly two named columns in {path}")
    x = np.asarray(data[data.dtype.names[0]], dtype=float)
    y = np.asarray(data[data.dtype.names[1]], dtype=float)
    keep = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y > 0.0)
    order = np.argsort(x[keep])
    return x[keep][order], y[keep][order]


def planck_nu(wavelength_micron: np.ndarray, temperature_k: np.ndarray) -> np.ndarray:
    """B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1 with broadcasting."""
    wavelength_micron = np.asarray(wavelength_micron, dtype=float)
    temperature_k = np.asarray(temperature_k, dtype=float)
    wavelength_cm = wavelength_micron * 1.0e-4
    exponent = H_PLANCK * C_LIGHT / (
        wavelength_cm * K_BOLTZMANN * temperature_k
    )
    b_lambda = np.where(
        exponent < 700.0,
        (2.0 * H_PLANCK * C_LIGHT**2 / wavelength_cm**5)
        / np.expm1(np.minimum(exponent, 700.0)),
        0.0,
    )
    return b_lambda * wavelength_cm**2 / C_LIGHT


def load_optical_constants(
    data_dir: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Interpolate n and k for the three species onto LAM_GRID_MICRON."""
    silicate_rows: list[tuple[float, float, float]] = []
    with (data_dir / "eps_Sil").open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                silicate_rows.append(
                    (float(parts[0]), float(parts[3]) + 1.0, float(parts[4]))
                )
            except ValueError:
                continue
    silicate = np.asarray(silicate_rows)
    silicate = silicate[np.argsort(silicate[:, 0])]

    corundum = np.loadtxt(data_dir / "corundumAl203data")
    corundum = corundum[np.argsort(corundum[:, 0])]
    iron = np.loadtxt(data_dir / "iron_ordaldata")
    iron = iron[np.argsort(iron[:, 0])]

    tables = {
        "silicate": silicate,
        "corundum": corundum,
        "iron": iron,
    }
    return {
        name: (
            np.interp(LAM_GRID_MICRON, table[:, 0], table[:, 1]),
            np.interp(LAM_GRID_MICRON, table[:, 0], table[:, 2]),
        )
        for name, table in tables.items()
    }


def kappa_from_nk(
    refractive_n: np.ndarray,
    refractive_k: np.ndarray,
    density_g_cm3: float,
    radius_micron: float,
) -> np.ndarray:
    """Mie absorption opacity in cm^2 g^-1 of dust."""
    radius_cm = radius_micron * 1.0e-4
    diameter_micron = 2.0 * radius_micron
    result = np.zeros_like(LAM_GRID_MICRON)
    for index, wavelength in enumerate(LAM_GRID_MICRON):
        refractive_index = refractive_n[index] + 1j * refractive_k[index]
        _, _, q_abs, _, _, _, _ = ps.MieQ(
            refractive_index, wavelength, diameter_micron
        )
        result[index] = 3.0 * q_abs / (4.0 * radius_cm * density_g_cm3)
    return result


def anchor_opacity(
    anchor: Anchor,
    optical_constants: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Return the fixed-composition opacity for one anchor grain population."""
    species_weight = {
        "silicate": FRACTION_SILICATE,
        "corundum": FRACTION_CORUNDUM,
        "iron": FRACTION_IRON,
    }
    total = np.zeros_like(LAM_GRID_MICRON)
    for species, mass_fraction in species_weight.items():
        n_value, k_value = optical_constants[species]
        small = kappa_from_nk(
            n_value, k_value, RHO_G_CM3[species], anchor.a_small_micron
        )
        large = kappa_from_nk(
            n_value, k_value, RHO_G_CM3[species], anchor.a_large_micron
        )
        species_kappa = anchor.w_small * small + (1.0 - anchor.w_small) * large
        total += mass_fraction * species_kappa
    return total


def load_or_calculate_anchor_opacities(
    data_dir: Path, cache_path: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Cache the two expensive Mie curves; validate their full signature."""
    signature = np.asarray(
        [
            AREA1.w_small,
            AREA1.a_small_micron,
            AREA1.a_large_micron,
            AREA2.w_small,
            AREA2.a_small_micron,
            AREA2.a_large_micron,
            FRACTION_SILICATE,
            FRACTION_CORUNDUM,
            FRACTION_IRON,
        ]
    )
    if cache_path.exists():
        cached = np.load(cache_path)
        if (
            np.array_equal(cached["wavelength_micron"], LAM_GRID_MICRON)
            and np.array_equal(cached["signature"], signature)
        ):
            print(f"Loaded cached anchor opacities: {cache_path}")
            return cached["kappa_area1"], cached["kappa_area2"]

    print("Calculating the two fixed Mie opacity curves...")
    optical_constants = load_optical_constants(data_dir)
    kappa_area1 = anchor_opacity(AREA1, optical_constants)
    kappa_area2 = anchor_opacity(AREA2, optical_constants)
    np.savez_compressed(
        cache_path,
        wavelength_micron=LAM_GRID_MICRON,
        signature=signature,
        kappa_area1=kappa_area1,
        kappa_area2=kappa_area2,
    )
    print(f"Saved opacity cache: {cache_path}")
    return kappa_area1, kappa_area2


# =============================================================================
# LATITUDE MAPPING
# =============================================================================

def smoothstep_area2_weight(latitude_deg: np.ndarray) -> np.ndarray:
    """Zero at/below 60 degrees, one at/above 80 degrees, smooth between."""
    x = np.clip(
        (latitude_deg - AREA1.latitude_deg)
        / (AREA2.latitude_deg - AREA1.latitude_deg),
        0.0,
        1.0,
    )
    return x * x * (3.0 - 2.0 * x)


def geometric_interpolation(a: float, b: float, weight: np.ndarray) -> np.ndarray:
    """Positive multiplicative interpolation."""
    return np.exp((1.0 - weight) * np.log(a) + weight * np.log(b))


def projected_area_by_latitude(
    latitude_centers_deg: np.ndarray,
    latitude_widths_deg: np.ndarray,
    velocity_curve: PchipInterpolator,
    target_area_arcsec2: float | None,
    phi_step_deg: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Integrate the front-facing projected shell area in each |latitude| bin.

    The surface is r(latitude)=v(latitude)*age.  Integrating only n dot LOS > 0
    assigns every sky area once.  The returned bins are then normalized to the
    optional adopted projected area; native_area_arcsec2 is also returned.
    """
    phi_deg = np.arange(phi_step_deg / 2.0, 360.0, phi_step_deg)
    phi = np.deg2rad(phi_deg)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    inclination = np.deg2rad(AXIS_INCLINATION_FROM_LOS_DEG)
    dphi = np.deg2rad(phi_step_deg)
    age_seconds = BALLISTIC_AGE_YR * SECONDS_PER_YEAR
    velocity_derivative = velocity_curve.derivative()
    projected_cm2 = np.zeros_like(latitude_centers_deg)

    for index, (latitude_abs, width_deg) in enumerate(
        zip(latitude_centers_deg, latitude_widths_deg)
    ):
        for hemisphere in (-1.0, 1.0):
            latitude = np.deg2rad(hemisphere * latitude_abs)
            radius = float(velocity_curve(latitude_abs)) * 1.0e5 * age_seconds
            # PCHIP derivative is per degree; convert to per radian and mirror.
            radius_prime = (
                hemisphere
                * float(velocity_derivative(latitude_abs))
                * 180.0
                / np.pi
                * 1.0e5
                * age_seconds
            )
            cos_lat = np.cos(latitude)
            sin_lat = np.sin(latitude)
            a_term = radius_prime * cos_lat - radius * sin_lat
            b_term = radius_prime * sin_lat + radius * cos_lat

            # Outward vector area density dR/dphi cross dR/dlatitude.
            area_x = radius * cos_lat * cos_phi * b_term
            area_z = -radius * cos_lat * a_term
            normal_dot_los_area = (
                area_x * np.sin(inclination) + area_z * np.cos(inclination)
            )
            projected_cm2[index] += np.sum(np.maximum(normal_dot_los_area, 0.0)) \
                * np.deg2rad(width_deg) * dphi

    native_solid_angle = projected_cm2 / DISTANCE_CM**2
    native_area_arcsec2 = float(np.sum(native_solid_angle) / ARCSEC_TO_RAD**2)
    if native_area_arcsec2 <= 0.0:
        raise RuntimeError("Projected-area integration returned zero area.")
    if target_area_arcsec2 is None:
        normalized_area_arcsec2 = native_solid_angle / ARCSEC_TO_RAD**2
    else:
        normalized_area_arcsec2 = (
            projected_cm2 / np.sum(projected_cm2) * target_area_arcsec2
        )
    return normalized_area_arcsec2, native_area_arcsec2


def build_latitude_model(
    latitude_deg: np.ndarray,
    mass_curve: PchipInterpolator,
    velocity_curve: PchipInterpolator,
    temperature_exponent: float,
) -> dict[str, np.ndarray]:
    """Map both anchors into fixed physical parameters at every latitude."""
    weight_area2 = smoothstep_area2_weight(latitude_deg)
    dmdomega = mass_curve(latitude_deg)
    dmdomega_area1 = float(mass_curve(AREA1.latitude_deg))
    dmdomega_area2 = float(mass_curve(AREA2.latitude_deg))
    reference_dmdomega = geometric_interpolation(
        dmdomega_area1, dmdomega_area2, weight_area2
    )

    velocity_kms = velocity_curve(latitude_deg)
    velocity_area1 = float(velocity_curve(AREA1.latitude_deg))
    velocity_area2 = float(velocity_curve(AREA2.latitude_deg))
    radius_cm = velocity_kms * 1.0e5 * BALLISTIC_AGE_YR * SECONDS_PER_YEAR
    reference_radius_cm = geometric_interpolation(
        velocity_area1, velocity_area2, weight_area2
    ) * 1.0e5 * BALLISTIC_AGE_YR * SECONDS_PER_YEAR

    temperature_dense_anchor = geometric_interpolation(
        AREA1.temperature_dense_k, AREA2.temperature_dense_k, weight_area2
    )
    temperature_rare_anchor = geometric_interpolation(
        AREA1.temperature_rare_k, AREA2.temperature_rare_k, weight_area2
    )
    radial_temperature_factor = (reference_radius_cm / radius_cm) ** temperature_exponent

    sigma_dense_anchor = geometric_interpolation(
        AREA1.sigma_dense_phase_g_cm2,
        AREA2.sigma_dense_phase_g_cm2,
        weight_area2,
    )
    sigma_rare_anchor = geometric_interpolation(
        AREA1.sigma_rare_phase_g_cm2,
        AREA2.sigma_rare_phase_g_cm2,
        weight_area2,
    )
    mass_scale = dmdomega / reference_dmdomega

    return {
        "weight_area2": weight_area2,
        "dmdomega": dmdomega,
        "velocity_kms": velocity_kms,
        "radius_cm": radius_cm,
        "f_dense": (1.0 - weight_area2) * AREA1.f_dense
        + weight_area2 * AREA2.f_dense,
        "temperature_dense_k": temperature_dense_anchor * radial_temperature_factor,
        "temperature_rare_k": temperature_rare_anchor * radial_temperature_factor,
        "sigma_dense_phase_g_cm2": sigma_dense_anchor * mass_scale,
        "sigma_rare_phase_g_cm2": sigma_rare_anchor * mass_scale,
        "w_small_effective": (1.0 - weight_area2) * AREA1.w_small
        + weight_area2 * AREA2.w_small,
        "a_small_effective_micron": geometric_interpolation(
            AREA1.a_small_micron, AREA2.a_small_micron, weight_area2
        ),
        "a_large_effective_micron": geometric_interpolation(
            AREA1.a_large_micron, AREA2.a_large_micron, weight_area2
        ),
    }


# =============================================================================
# FORWARD SPECTRUM
# =============================================================================

def integrate_lobe_spectrum(
    latitude_model: dict[str, np.ndarray],
    projected_area_arcsec2: np.ndarray,
    kappa_area1: np.ndarray,
    kappa_area2: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calculate latitude-resolved intensity and integrate over both lobes."""
    weight2 = latitude_model["weight_area2"][:, None]
    f_dense = latitude_model["f_dense"][:, None]
    sigma_dense = latitude_model["sigma_dense_phase_g_cm2"][:, None]
    sigma_rare = latitude_model["sigma_rare_phase_g_cm2"][:, None]
    temperature_dense = latitude_model["temperature_dense_k"][:, None]
    temperature_rare = latitude_model["temperature_rare_k"][:, None]
    wavelength = LAM_GRID_MICRON[None, :]

    kappa = (1.0 - weight2) * kappa_area1[None, :] + weight2 * kappa_area2[None, :]
    b_dense = planck_nu(wavelength, temperature_dense)
    b_rare = planck_nu(wavelength, temperature_rare)

    # Area-1-like mixed-slab equation, split by phase for auditability.
    sigma_dense_effective = f_dense * sigma_dense
    sigma_rare_effective = (1.0 - f_dense) * sigma_rare
    sigma_total_effective = sigma_dense_effective + sigma_rare_effective
    attenuation = -np.expm1(-kappa * sigma_total_effective)
    side_dense = attenuation * (
        sigma_dense_effective * b_dense / sigma_total_effective
    )
    side_rare = attenuation * (
        sigma_rare_effective * b_rare / sigma_total_effective
    )

    # Area-2-like side-by-side projected-fraction equation.
    standard_dense = f_dense * b_dense * (-np.expm1(-kappa * sigma_dense))
    standard_rare = (1.0 - f_dense) * b_rare * (
        -np.expm1(-kappa * sigma_rare)
    )

    intensity_dense = (1.0 - weight2) * side_dense + weight2 * standard_dense
    intensity_rare = (1.0 - weight2) * side_rare + weight2 * standard_rare
    intensity_total = intensity_dense + intensity_rare
    solid_angle_bin = projected_area_arcsec2[:, None] * ARCSEC_TO_RAD**2

    flux_dense_by_latitude = intensity_dense * solid_angle_bin
    flux_rare_by_latitude = intensity_rare * solid_angle_bin
    flux_total_by_latitude = intensity_total * solid_angle_bin
    return {
        "flux_total_cgs": np.sum(flux_total_by_latitude, axis=0),
        "flux_dense_cgs": np.sum(flux_dense_by_latitude, axis=0),
        "flux_rare_cgs": np.sum(flux_rare_by_latitude, axis=0),
        "flux_area1_like_cgs": np.sum(
            (1.0 - weight2) * (side_dense + side_rare) * solid_angle_bin,
            axis=0,
        ),
        "flux_area2_like_cgs": np.sum(
            weight2 * (standard_dense + standard_rare) * solid_angle_bin,
            axis=0,
        ),
        # Frequency decreases as wavelength increases, hence the leading minus.
        "flux_bolometric_proxy_by_latitude": -np.trapezoid(
            flux_total_by_latitude,
            C_LIGHT / (LAM_GRID_MICRON[None, :] * 1.0e-4),
            axis=1,
        ),
    }


def compare_to_observation(
    observed_wavelength: np.ndarray,
    observed_flux_cgs: np.ndarray,
    model_flux_cgs: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Interpolate the fixed prediction onto observed wavelengths and compare."""
    overlap = (
        (observed_wavelength >= LAM_GRID_MICRON.min())
        & (observed_wavelength <= LAM_GRID_MICRON.max())
    )
    model_at_observed = np.full_like(observed_flux_cgs, np.nan)
    model_at_observed[overlap] = np.interp(
        observed_wavelength[overlap], LAM_GRID_MICRON, model_flux_cgs
    )
    residual = observed_flux_cgs - model_at_observed
    ratio = observed_flux_cgs / model_at_observed

    wavelength_overlap = observed_wavelength[overlap]
    observed_overlap = observed_flux_cgs[overlap]
    model_overlap = model_at_observed[overlap]
    frequency = C_LIGHT / (wavelength_overlap * 1.0e-4)
    order = np.argsort(frequency)
    observed_band = np.trapezoid(observed_overlap[order], frequency[order])
    model_band = np.trapezoid(model_overlap[order], frequency[order])
    positive_excess_band = np.trapezoid(
        np.maximum(observed_overlap[order] - model_overlap[order], 0.0),
        frequency[order],
    )
    return {
        "overlap": overlap,
        "model_at_observed_cgs": model_at_observed,
        "residual_cgs": residual,
        "ratio_observed_to_lobes": ratio,
        "observed_band_flux": float(observed_band),
        "model_band_flux": float(model_band),
        "net_excess_fraction": float((observed_band - model_band) / observed_band),
        "positive_excess_fraction": float(positive_excess_band / observed_band),
        "minimum_ratio": float(np.nanmin(ratio)),
        "median_ratio": float(np.nanmedian(ratio)),
        "maximum_ratio": float(np.nanmax(ratio)),
        "fraction_points_above": float(np.mean(ratio[overlap] > 1.0)),
    }


# =============================================================================
# OUTPUTS
# =============================================================================

def plot_flux_comparison(
    path: Path,
    observed_wavelength: np.ndarray,
    observed_flux_cgs: np.ndarray,
    spectra: dict[str, np.ndarray],
    comparison: dict[str, np.ndarray | float],
    keep_open: bool,
) -> None:
    """Plot the fixed lobe prediction with the whole-nebula observation."""
    overlap = np.asarray(comparison["overlap"], dtype=bool)
    ratio = np.asarray(comparison["ratio_observed_to_lobes"], dtype=float)
    fig, (ax_sed, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(8.5, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.06},
    )
    ax_sed.scatter(
        observed_wavelength[overlap],
        observed_flux_cgs[overlap],
        s=18,
        color="#171717",
        label="Observed whole nebula",
        zorder=5,
    )
    if np.any(~overlap):
        ax_sed.scatter(
            observed_wavelength[~overlap],
            observed_flux_cgs[~overlap],
            s=18,
            facecolors="none",
            edgecolors="#777777",
            label="Observed outside model range",
        )
    ax_sed.plot(
        LAM_GRID_MICRON,
        spectra["flux_total_cgs"],
        color="#a62326",
        linewidth=2.4,
        label="Predicted lobes only; no fit",
    )
    ax_sed.plot(
        LAM_GRID_MICRON,
        spectra["flux_dense_cgs"],
        color="#d37728",
        linestyle="--",
        linewidth=1.5,
        label="Dense contribution",
    )
    ax_sed.plot(
        LAM_GRID_MICRON,
        spectra["flux_rare_cgs"],
        color="#2a648f",
        linestyle=":",
        linewidth=1.8,
        label="Rare contribution",
    )
    ax_sed.set_xscale("log")
    ax_sed.set_yscale("log")
    ax_sed.set_ylabel(r"$F_\nu$ (erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$)")
    ax_sed.set_title("Whole-nebula observation vs fixed lobe prediction")
    ax_sed.text(
        0.02,
        0.03,
        r"No fit; both lobes; $|\mathrm{latitude}|\geq10^\circ$",
        transform=ax_sed.transAxes,
        fontsize=9,
    )
    ax_sed.grid(True, which="both", alpha=0.18)
    ax_sed.legend(frameon=False, fontsize=9)

    ax_ratio.scatter(
        observed_wavelength[overlap], ratio[overlap], s=18, color="#171717"
    )
    ax_ratio.axhline(1.0, color="#a62326", linewidth=1.4)
    ax_ratio.fill_between(
        observed_wavelength[overlap],
        1.0,
        ratio[overlap],
        where=ratio[overlap] > 1.0,
        color="#d37728",
        alpha=0.20,
        interpolate=True,
    )
    ax_ratio.set_xscale("log")
    ax_ratio.set_yscale("log")
    ax_ratio.set_xlabel(r"Wavelength ($\mu$m)")
    ax_ratio.set_ylabel("Observed/lobes")
    ax_ratio.grid(True, which="both", alpha=0.18)
    ax_ratio.set_xlim(
        min(observed_wavelength.min(), LAM_GRID_MICRON.min()) * 0.95,
        max(observed_wavelength.max(), LAM_GRID_MICRON.max()) * 1.05,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight")
    if not keep_open:
        plt.close(fig)


def plot_latitude_mapping(
    path: Path,
    latitude: np.ndarray,
    latitude_model: dict[str, np.ndarray],
    projected_area_arcsec2: np.ndarray,
) -> None:
    """Plot the assumed parameter mapping so it can be audited visually."""
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0), sharex=True)
    ax_temp, ax_frac, ax_sigma, ax_weight = axes.flat

    ax_temp.plot(latitude, latitude_model["temperature_dense_k"], label="Dense")
    ax_temp.plot(latitude, latitude_model["temperature_rare_k"], label="Rare")
    ax_temp.scatter(
        [AREA1.latitude_deg, AREA2.latitude_deg],
        [AREA1.temperature_dense_k, AREA2.temperature_dense_k],
        color="#171717",
        s=24,
        zorder=4,
    )
    ax_temp.set_ylabel("Temperature (K)")
    ax_temp.legend(frameon=False)

    ax_frac.plot(latitude, latitude_model["f_dense"], label="Dense fraction f")
    ax_frac.plot(
        latitude,
        latitude_model["weight_area2"],
        linestyle="--",
        label="Area 2 similarity",
    )
    ax_frac.set_ylabel("Fraction")
    ax_frac.set_ylim(0.0, 1.05)
    ax_frac.legend(frameon=False)

    ax_sigma.plot(
        latitude,
        latitude_model["sigma_dense_phase_g_cm2"],
        label=r"$\Sigma_D$",
    )
    ax_sigma.plot(
        latitude,
        latitude_model["sigma_rare_phase_g_cm2"],
        label=r"$\Sigma_R$",
    )
    ax_sigma.set_yscale("log")
    ax_sigma.set_ylabel(r"Phase column (g cm$^{-2}$)")
    ax_sigma.set_xlabel("Absolute latitude (deg)")
    ax_sigma.legend(frameon=False)

    normalized_mass = latitude_model["dmdomega"] / np.max(
        latitude_model["dmdomega"]
    )
    normalized_area = projected_area_arcsec2 / np.max(projected_area_arcsec2)
    ax_weight.plot(latitude, normalized_mass, label=r"Relative $dM/d\Omega$")
    ax_weight.plot(latitude, normalized_area, label="Relative projected area")
    ax_weight.set_ylabel("Normalized weight")
    ax_weight.set_xlabel("Absolute latitude (deg)")
    ax_weight.legend(frameon=False)

    for axis in axes.flat:
        axis.axvline(AREA1.latitude_deg, color="#777777", alpha=0.5, linewidth=1)
        axis.axvline(AREA2.latitude_deg, color="#777777", alpha=0.5, linewidth=1)
        axis.grid(True, alpha=0.18)
        axis.set_xlim(LATITUDE_CUTOFF_DEG, 90.0)
    fig.suptitle("Assumed latitude mapping for the lobe-only prediction")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_numeric_outputs(
    output_dir: Path,
    latitude: np.ndarray,
    latitude_widths: np.ndarray,
    latitude_model: dict[str, np.ndarray],
    projected_area_arcsec2: np.ndarray,
    spectra: dict[str, np.ndarray],
    observed_wavelength: np.ndarray,
    observed_flux_cgs: np.ndarray,
    comparison: dict[str, np.ndarray | float],
) -> tuple[Path, Path, Path]:
    """Save the complete latitude mapping, prediction, and observed residual."""
    f_dense = latitude_model["f_dense"]
    sigma_dense = latitude_model["sigma_dense_phase_g_cm2"]
    sigma_rare = latitude_model["sigma_rare_phase_g_cm2"]
    mapping_path = output_dir / "latitude_parameter_mapping.csv"
    mapping_columns = np.column_stack(
        [
            latitude,
            latitude_widths,
            latitude_model["dmdomega"],
            latitude_model["weight_area2"],
            f_dense,
            1.0 - f_dense,
            latitude_model["temperature_dense_k"],
            latitude_model["temperature_rare_k"],
            sigma_dense,
            sigma_rare,
            f_dense * sigma_dense,
            (1.0 - f_dense) * sigma_rare,
            latitude_model["w_small_effective"],
            latitude_model["a_small_effective_micron"],
            latitude_model["a_large_effective_micron"],
            latitude_model["velocity_kms"],
            latitude_model["radius_cm"],
            projected_area_arcsec2,
            projected_area_arcsec2 * ARCSEC_TO_RAD**2,
        ]
    )
    np.savetxt(
        mapping_path,
        mapping_columns,
        delimiter=",",
        header=(
            "latitude_deg,latitude_bin_width_deg,dMdOmega_input,area2_similarity,"
            "f_dense,f_rare,T_dense_K,T_rare_K,Sigma_dense_phase_g_cm-2,"
            "Sigma_rare_phase_g_cm-2,Sigma_dense_area_weighted_g_cm-2,"
            "Sigma_rare_area_weighted_g_cm-2,w_small_effective,"
            "a_small_effective_micron,a_large_effective_micron,velocity_km_s-1,"
            "radius_cm,projected_area_arcsec2,projected_solid_angle_sr"
        ),
        comments="",
    )

    spectrum_path = output_dir / "lobe_forward_spectrum_cgs.csv"
    np.savetxt(
        spectrum_path,
        np.column_stack(
            [
                LAM_GRID_MICRON,
                spectra["flux_total_cgs"],
                spectra["flux_dense_cgs"],
                spectra["flux_rare_cgs"],
                spectra["flux_area1_like_cgs"],
                spectra["flux_area2_like_cgs"],
            ]
        ),
        delimiter=",",
        header=(
            "wavelength_micron,Fnu_lobes_total_cgs,Fnu_dense_cgs,Fnu_rare_cgs,"
            "Fnu_area1_like_cgs,Fnu_area2_like_cgs"
        ),
        comments="",
    )

    comparison_path = output_dir / "observed_minus_lobes_cgs.csv"
    np.savetxt(
        comparison_path,
        np.column_stack(
            [
                observed_wavelength,
                observed_flux_cgs,
                comparison["model_at_observed_cgs"],
                comparison["residual_cgs"],
                comparison["ratio_observed_to_lobes"],
            ]
        ),
        delimiter=",",
        header=(
            "wavelength_micron,Fnu_observed_whole_nebula_cgs,"
            "Fnu_predicted_lobes_cgs,Fnu_observed_minus_lobes_cgs,"
            "ratio_observed_to_lobes"
        ),
        comments="",
    )
    return mapping_path, spectrum_path, comparison_path


def write_summary(
    path: Path,
    native_area_arcsec2: float,
    target_area_arcsec2: float,
    mass_integral_all: float,
    mass_integral_lobes: float,
    latitude_model: dict[str, np.ndarray],
    spectra: dict[str, np.ndarray],
    comparison: dict[str, np.ndarray | float],
    temperature_exponent: float,
) -> None:
    """Write compact numerical results and the most important caveats."""
    peak_index = int(np.argmax(spectra["flux_total_cgs"]))
    lines = [
        "Fixed latitude-integrated lobe forward model; no Figure 8 fitting",
        f"latitude_cutoff_deg = {LATITUDE_CUTOFF_DEG}",
        f"temperature_radius_exponent = {temperature_exponent}",
        f"native_velocity_shell_projected_area_arcsec2 = {native_area_arcsec2:.9g}",
        f"adopted_projected_area_arcsec2 = {target_area_arcsec2:.9g}",
        f"input_mass_curve_integral_0_to_90 = {mass_integral_all:.9g}",
        f"input_mass_curve_integral_10_to_90 = {mass_integral_lobes:.9g}",
        f"lobe_mass_fraction_above_10deg = {mass_integral_lobes / mass_integral_all:.9g}",
        "mass_integral_note = input dMdOmega units are not stated in the CSV; only ratios are used",
        "fixed_dust_mass_fractions = silicate:0.990,corundum:0.005,iron:0.005",
        f"T_dense_range_K = {np.min(latitude_model['temperature_dense_k']):.6g},{np.max(latitude_model['temperature_dense_k']):.6g}",
        f"T_rare_range_K = {np.min(latitude_model['temperature_rare_k']):.6g},{np.max(latitude_model['temperature_rare_k']):.6g}",
        f"f_dense_range = {np.min(latitude_model['f_dense']):.6g},{np.max(latitude_model['f_dense']):.6g}",
        f"predicted_lobe_Fnu_peak_wavelength_micron = {LAM_GRID_MICRON[peak_index]:.6g}",
        f"predicted_lobe_Fnu_peak_cgs = {spectra['flux_total_cgs'][peak_index]:.9g}",
        f"overlap_observed_band_flux_erg_s-1_cm-2 = {comparison['observed_band_flux']:.9g}",
        f"overlap_lobe_band_flux_erg_s-1_cm-2 = {comparison['model_band_flux']:.9g}",
        f"net_observed_minus_lobes_fraction = {comparison['net_excess_fraction']:.9g}",
        f"positive_only_excess_fraction = {comparison['positive_excess_fraction']:.9g}",
        f"minimum_observed_to_lobes_ratio = {comparison['minimum_ratio']:.9g}",
        f"median_observed_to_lobes_ratio = {comparison['median_ratio']:.9g}",
        f"maximum_observed_to_lobes_ratio = {comparison['maximum_ratio']:.9g}",
        f"fraction_of_overlap_points_observed_above_lobes = {comparison['fraction_points_above']:.9g}",
        "",
        "Interpretation caveat:",
        "Figure 3 does not measure f(latitude). The 60-to-80-degree transition is a stated heuristic.",
        "The Figure 8 residual is descriptive; ISO aperture variation and model uncertainty are omitted.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mass-distribution",
        type=Path,
        default=Path(
            "/Users/maggi/Downloads/homunculus-IR-smith/Mass-per-SolidAngle.csv"
        ),
    )
    parser.add_argument(
        "--velocity-curve",
        type=Path,
        default=Path("/Users/maggi/Downloads/homunculus-IR-smith/v_vs_theta.csv"),
    )
    parser.add_argument(
        "--observations",
        type=Path,
        default=Path(__file__).resolve().parent / "homunculus_obs_flux_cgs.csv",
    )
    parser.add_argument(
        "--optical-data-dir", type=Path, default=Path("/Users/maggi/ηCar ")
    )
    parser.add_argument(
        "--projected-area-arcsec2",
        type=float,
        default=None,
        help=(
            "Optional total projected-area override. By default the velocity-"
            "shell geometry supplies the area. The earlier ellipse value was "
            f"{REFERENCE_ELLIPSE_AREA_ARCSEC2:.9f} arcsec^2."
        ),
    )
    parser.add_argument("--latitude-step-deg", type=float, default=0.5)
    parser.add_argument("--temperature-exponent", type=float, default=0.4)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("lobe_flux_forward_output")
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening the comparison graph at the end.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.latitude_step_deg <= 0.0 or args.latitude_step_deg > 5.0:
        raise ValueError("--latitude-step-deg must be in (0, 5].")
    if args.projected_area_arcsec2 is not None and args.projected_area_arcsec2 <= 0.0:
        raise ValueError("--projected-area-arcsec2 must be positive.")
    if args.temperature_exponent < 0.0:
        raise ValueError("--temperature-exponent must be nonnegative.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mass_latitude, dmdomega = read_two_column_csv(
        args.mass_distribution.expanduser().resolve()
    )
    velocity_latitude, velocity_kms = read_two_column_csv(
        args.velocity_curve.expanduser().resolve()
    )
    observed_wavelength, observed_flux_cgs = read_two_column_csv(
        args.observations.expanduser().resolve()
    )
    mass_curve = PchipInterpolator(mass_latitude, dmdomega, extrapolate=False)
    velocity_curve = PchipInterpolator(
        velocity_latitude, velocity_kms, extrapolate=False
    )

    # Use bin centers so each output row represents a finite latitude interval.
    latitude_edges = np.arange(
        LATITUDE_CUTOFF_DEG, 90.0, args.latitude_step_deg
    )
    latitude_edges = np.append(latitude_edges, 90.0)
    latitude_centers = 0.5 * (latitude_edges[:-1] + latitude_edges[1:])
    latitude_widths = np.diff(latitude_edges)

    projected_area_arcsec2, native_area_arcsec2 = projected_area_by_latitude(
        latitude_centers,
        latitude_widths,
        velocity_curve,
        args.projected_area_arcsec2,
    )
    adopted_area_arcsec2 = float(np.sum(projected_area_arcsec2))
    latitude_model = build_latitude_model(
        latitude_centers,
        mass_curve,
        velocity_curve,
        args.temperature_exponent,
    )
    opacity_cache = output_dir / "fixed_anchor_opacities.npz"
    kappa_area1, kappa_area2 = load_or_calculate_anchor_opacities(
        args.optical_data_dir.expanduser().resolve(), opacity_cache
    )
    spectra = integrate_lobe_spectrum(
        latitude_model,
        projected_area_arcsec2,
        kappa_area1,
        kappa_area2,
    )
    comparison = compare_to_observation(
        observed_wavelength,
        observed_flux_cgs,
        spectra["flux_total_cgs"],
    )

    # The input curve numerically integrates to about the known Homunculus mass;
    # this is a sanity check only.  The spectral columns use relative scaling.
    fine_latitude = np.linspace(0.0, 90.0, 10001)
    fine_mass = mass_curve(fine_latitude)
    mass_integral_all = 4.0 * np.pi * np.trapezoid(
        fine_mass * np.cos(np.deg2rad(fine_latitude)),
        np.deg2rad(fine_latitude),
    )
    lobe_mask = fine_latitude >= LATITUDE_CUTOFF_DEG
    mass_integral_lobes = 4.0 * np.pi * np.trapezoid(
        fine_mass[lobe_mask] * np.cos(np.deg2rad(fine_latitude[lobe_mask])),
        np.deg2rad(fine_latitude[lobe_mask]),
    )

    mapping_path, spectrum_path, residual_path = save_numeric_outputs(
        output_dir,
        latitude_centers,
        latitude_widths,
        latitude_model,
        projected_area_arcsec2,
        spectra,
        observed_wavelength,
        observed_flux_cgs,
        comparison,
    )
    plot_path = output_dir / "observed_vs_fixed_lobes_cgs.png"
    mapping_plot_path = output_dir / "latitude_parameter_mapping.png"
    plot_latitude_mapping(
        mapping_plot_path,
        latitude_centers,
        latitude_model,
        projected_area_arcsec2,
    )
    plot_flux_comparison(
        plot_path,
        observed_wavelength,
        observed_flux_cgs,
        spectra,
        comparison,
        keep_open=not args.no_show,
    )
    summary_path = output_dir / "lobe_forward_summary.txt"
    write_summary(
        summary_path,
        native_area_arcsec2,
        adopted_area_arcsec2,
        mass_integral_all,
        mass_integral_lobes,
        latitude_model,
        spectra,
        comparison,
        args.temperature_exponent,
    )

    print("\n=== Fixed lobe prediction; no fit to Figure 8 ===")
    print(f"Latitude range: {LATITUDE_CUTOFF_DEG:.0f}-90 deg in both lobes")
    print(
        f"Projected area: {adopted_area_arcsec2:.6f} arcsec^2 "
        f"(native velocity-shell value {native_area_arcsec2:.6f})"
    )
    print(
        f"Mass-curve fraction above 10 deg: "
        f"{mass_integral_lobes / mass_integral_all:.2%} "
        "(only relative dM/dOmega is used)"
    )
    print(
        f"Temperature ranges: dense "
        f"{np.min(latitude_model['temperature_dense_k']):.1f}-"
        f"{np.max(latitude_model['temperature_dense_k']):.1f} K; rare "
        f"{np.min(latitude_model['temperature_rare_k']):.1f}-"
        f"{np.max(latitude_model['temperature_rare_k']):.1f} K"
    )
    print(
        f"Observed/lobes ratio: {comparison['minimum_ratio']:.4g}-"
        f"{comparison['maximum_ratio']:.4g} (median {comparison['median_ratio']:.4g}); "
        f"observed is higher at {comparison['fraction_points_above']:.1%} "
        "of overlapping wavelengths"
    )
    print(
        f"Net observed-minus-lobes fraction over overlap: "
        f"{comparison['net_excess_fraction']:.2%}"
    )
    print(f"Saved comparison plot: {plot_path}")
    print(f"Saved latitude assumptions: {mapping_path}")
    print(f"Saved latitude plot: {mapping_plot_path}")
    print(f"Saved spectrum: {spectrum_path}")
    print(f"Saved residual: {residual_path}")
    print(f"Saved summary: {summary_path}")
    if not args.no_show:
        print("Opening the final comparison graph. Close it to exit.")
        plt.show()


if __name__ == "__main__":
    main()
