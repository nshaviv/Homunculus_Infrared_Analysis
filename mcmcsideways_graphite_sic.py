#!/usr/bin/env python3
"""Compare the original two-region dust fits with graphite and SiC mixtures.

This file preserves the two radiative-transfer calculations, data conversion,
priors, fixed filling fractions, wavelength range, and default MCMC settings in
``mcmcsideways.py``.  The only fitted additions are dust mass fractions:

    baseline       : original silicate + corundum + iron mixture
    graphite       : baseline + a fitted graphite fraction
    graphite_sic   : baseline + fitted graphite and alpha-SiC fractions

Graphite and SiC are taken out of the silicate fraction.  Consequently every
composition sums to one and adding a species does not silently add dust mass.
The original Area-1 composition is

    silicate=0.990, corundum=0.005, iron=0.005.

The original Area-2 code fixes silicate at 0.990 and fits how the remaining
0.010 is divided between corundum and iron.  That convention is retained here.

The supplied Gra_21.gz and SiC_21.gz files contain Q_abs calculated by
B. T. Draine for 21 grain radii, rather than refractive indices.  They are read
directly; Q_abs is converted to mass absorption opacity with

    kappa = 3 Q_abs / (4 a rho_material).

The adopted material densities are 2.24 g/cm^3 for graphite and 3.22 g/cm^3
for alpha-SiC.  Both are command-line options so the assumptions are explicit.
The graphite table already uses Draine's random-orientation 1/3-2/3
approximation.  Cite Draine & Lee (1984) and Laor & Draine (1993) when using
these optical-property tables.

To isolate composition, all species share the same fitted two-size grain
population and the same dense/rare temperatures.  A species-dependent grain
temperature would be a different, more highly parameterized experiment.

Raw chi-square can only improve (or stay unchanged) after adding parameters.
The script therefore prints chi-square, reduced chi-square, AIC, and BIC for
each model.  A lower AIC/BIC is better; these criteria penalize the added
composition parameters.  It also prints acceptance fraction and an estimated
autocorrelation time so an apparent improvement is not reported from an
obviously unconverged chain.

Default execution performs, in order, baseline, graphite, and graphite+SiC
fits for both regions, saves a comparison plot and CSV, then shows the plot.
Use ``--models graphite`` for the first test alone, or
``--models graphite graphite_sic`` to skip rerunning the baseline.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import scipy.integrate

# PyMieScatt imports the retired scipy.integrate.trapz name.
scipy.integrate.trapz = scipy.integrate.trapezoid

import emcee as mc
import matplotlib

# Headless verification and batch runs must not initialize the macOS GUI.
# Normal execution keeps the interactive backend so the final plot appears.
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PyMieScatt as ps
from scipy.interpolate import interp1d


# =============================================================================
# CONSTANTS AND UNCHANGED MODEL SETTINGS
# =============================================================================

H = 6.626e-27
C = 3.0e10
K_B = 1.38e-16

LAM_MIN_MICRON = 2.0
LAM_MAX_MICRON = 100.0
LAM_GRID = np.logspace(np.log10(LAM_MIN_MICRON), np.log10(LAM_MAX_MICRON), 1000)
A_GRID = np.logspace(np.log10(0.1), np.log10(10.0), 50)

BASE_SILICATE_FRACTION = 0.990
TRACE_FRACTION = 0.010
AREA1_CORUNDUM_FRACTION = 0.005
AREA1_IRON_FRACTION = 0.005

RHO_SILICATE = 3.2
RHO_CORUNDUM = 3.9
RHO_IRON = 7.9

BACKGROUND_NOISE = 5e-23
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
ONE_ARCSEC2_SR = ARCSEC_TO_RAD**2

VALID_MODES = ("baseline", "graphite", "graphite_sic")
MODE_LABELS = {
    "baseline": "Baseline",
    "graphite": "Baseline + graphite",
    "graphite_sic": "Baseline + graphite + SiC",
}


@dataclass(frozen=True)
class FitResult:
    region: str
    mode: str
    parameter_names: tuple[str, ...]
    median: np.ndarray
    q16: np.ndarray
    q84: np.ndarray
    maximum_likelihood: np.ndarray
    wavelength_data: np.ndarray
    flux_data: np.ndarray
    flux_error: np.ndarray
    wavelength_model: np.ndarray
    flux_model: np.ndarray
    composition: dict[str, float]
    n_data: int
    n_parameters: int
    degrees_of_freedom: int
    chi2: float
    reduced_chi2: float
    aic: float
    bic: float
    acceptance_fraction: float
    tau_max: float
    converged_50tau: bool


# =============================================================================
# INPUTS AND OPACITY TABLES
# =============================================================================

def file_digest(paths: list[Path], graphite_density: float, sic_density: float) -> str:
    """Hash all opacity inputs and numerical grids for safe cache reuse."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.resolve()).encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    digest.update(LAM_GRID.tobytes())
    digest.update(A_GRID.tobytes())
    digest.update(repr((graphite_density, sic_density)).encode("ascii"))
    return digest.hexdigest()


def load_refractive_indices(data_dir: Path) -> dict[str, tuple[np.ndarray, ...]]:
    """Load the three refractive-index inputs exactly as in the original file."""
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

    lam_cor, n_cor, k_cor = np.loadtxt(
        data_dir / "corundumAl203data", unpack=True
    )
    lam_fe, n_fe, k_fe = np.loadtxt(data_dir / "iron_ordaldata", unpack=True)

    result: dict[str, tuple[np.ndarray, ...]] = {}
    for name, lam, n_value, k_value in (
        ("silicate", lam_sil, n_sil, k_sil),
        ("corundum", lam_cor, n_cor, k_cor),
        ("iron", lam_fe, n_fe, k_fe),
    ):
        order = np.argsort(lam)
        result[name] = (
            np.asarray(lam)[order],
            np.asarray(n_value)[order],
            np.asarray(k_value)[order],
        )
    return result


def kappa_from_nk(
    wavelength_micron: np.ndarray,
    n_value: np.ndarray,
    k_value: np.ndarray,
    density_g_cm3: float,
    radius_micron: float,
) -> np.ndarray:
    """Mie absorption opacity in cm^2/g, unchanged from mcmcsideways.py."""
    kappa = np.zeros_like(wavelength_micron)
    radius_cm = radius_micron * 1.0e-4
    diameter_micron = 2.0 * radius_micron
    for index, wavelength in enumerate(wavelength_micron):
        refractive_index = n_value[index] + 1j * k_value[index]
        _, _, q_abs, _, _, _, _ = ps.MieQ(
            refractive_index, wavelength, diameter_micron
        )
        kappa[index] = 3.0 * q_abs / (4.0 * radius_cm * density_g_cm3)
    return kappa


def parse_draine_qabs(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a Draine *_21.gz file into radius, wavelength, and Q_abs arrays."""
    radius_pattern = re.compile(
        r"^\s*([0-9.+\-Ee]+)\s*=\s*radius\(micron\)", re.IGNORECASE
    )
    radii: list[float] = []
    wavelength_blocks: list[np.ndarray] = []
    qabs_blocks: list[np.ndarray] = []
    current_wavelength: list[float] = []
    current_qabs: list[float] = []

    def finish_block() -> None:
        if not current_wavelength:
            return
        wavelength_blocks.append(np.asarray(current_wavelength, dtype=float))
        qabs_blocks.append(np.asarray(current_qabs, dtype=float))
        current_wavelength.clear()
        current_qabs.clear()

    with gzip.open(path, "rt", encoding="ascii", errors="strict") as stream:
        for line in stream:
            radius_match = radius_pattern.match(line)
            if radius_match:
                finish_block()
                radii.append(float(radius_match.group(1)))
                continue
            if not radii:
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            try:
                wavelength = float(parts[0])
                q_abs = float(parts[1])
            except ValueError:
                continue
            current_wavelength.append(wavelength)
            current_qabs.append(q_abs)
    finish_block()

    if len(radii) != len(wavelength_blocks) or not radii:
        raise ValueError(f"Could not parse radius blocks from {path}")
    lengths = {len(values) for values in wavelength_blocks}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent wavelength-block lengths in {path}: {lengths}")

    radii_array = np.asarray(radii, dtype=float)
    order_radius = np.argsort(radii_array)
    radii_array = radii_array[order_radius]
    wavelengths = np.vstack(wavelength_blocks)[order_radius]
    qabs = np.vstack(qabs_blocks)[order_radius]

    # Every radius block should contain the same wavelengths.  Sort each block
    # because the supplied files run from long to short wavelength.
    wavelength_sorted = np.empty_like(wavelengths)
    qabs_sorted = np.empty_like(qabs)
    for index in range(len(radii_array)):
        order_wavelength = np.argsort(wavelengths[index])
        wavelength_sorted[index] = wavelengths[index, order_wavelength]
        qabs_sorted[index] = qabs[index, order_wavelength]
    if not np.allclose(wavelength_sorted, wavelength_sorted[0], rtol=0, atol=0):
        raise ValueError(f"Wavelength grids differ between radius blocks in {path}")
    if np.any(qabs_sorted <= 0):
        raise ValueError(f"Non-positive Q_abs encountered in {path}")
    return radii_array, wavelength_sorted[0], qabs_sorted


def draine_kappa_grid(
    path: Path,
    material_density_g_cm3: float,
) -> np.ndarray:
    """Convert tabulated Q_abs to kappa on the common radius/wavelength grid."""
    native_radius, native_wavelength, native_qabs = parse_draine_qabs(path)
    native_kappa = np.empty((len(native_radius), len(LAM_GRID)))
    for index, radius_micron in enumerate(native_radius):
        qabs_at_wavelength = np.interp(
            LAM_GRID, native_wavelength, native_qabs[index]
        )
        native_kappa[index] = (
            3.0
            * qabs_at_wavelength
            / (4.0 * radius_micron * 1.0e-4 * material_density_g_cm3)
        )
    # Linear interpolation in radius matches the interpolation convention used
    # by the original Mie grids.
    return interp1d(
        native_radius,
        native_kappa,
        axis=0,
        kind="linear",
        bounds_error=True,
    )(A_GRID)


def build_or_load_opacities(
    data_dir: Path,
    output_dir: Path,
    graphite_density: float,
    sic_density: float,
    rebuild_cache: bool,
) -> dict[str, Callable[[float], np.ndarray]]:
    """Create all five kappa(a, lambda) grids and return radius interpolators."""
    input_paths = [
        data_dir / "eps_Sil",
        data_dir / "corundumAl203data",
        data_dir / "iron_ordaldata",
        data_dir / "Gra_21.gz",
        data_dir / "SiC_21.gz",
    ]
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    signature = file_digest(input_paths, graphite_density, sic_density)
    cache_path = output_dir / "composition_opacity_cache.npz"
    species = ("silicate", "corundum", "iron", "graphite", "sic")
    grids: dict[str, np.ndarray] = {}

    if cache_path.exists() and not rebuild_cache:
        cached = np.load(cache_path)
        cached_signature = str(cached["signature"].item())
        if cached_signature == signature:
            grids = {name: np.asarray(cached[f"kappa_{name}"]) for name in species}
            print(f"Loaded verified opacity cache: {cache_path}")

    if not grids:
        print("Building silicate/corundum/iron Mie opacity grids...")
        optical_constants = load_refractive_indices(data_dir)
        for name, density in (
            ("silicate", RHO_SILICATE),
            ("corundum", RHO_CORUNDUM),
            ("iron", RHO_IRON),
        ):
            lam_native, n_native, k_native = optical_constants[name]
            n_on_grid = np.interp(LAM_GRID, lam_native, n_native)
            k_on_grid = np.interp(LAM_GRID, lam_native, k_native)
            grids[name] = np.vstack(
                [
                    kappa_from_nk(
                        LAM_GRID, n_on_grid, k_on_grid, density, radius
                    )
                    for radius in A_GRID
                ]
            )

        print("Reading graphite and SiC Q_abs tables...")
        grids["graphite"] = draine_kappa_grid(
            data_dir / "Gra_21.gz", graphite_density
        )
        grids["sic"] = draine_kappa_grid(data_dir / "SiC_21.gz", sic_density)
        np.savez_compressed(
            cache_path,
            signature=np.asarray(signature),
            **{f"kappa_{name}": grids[name] for name in species},
        )
        print(f"Saved opacity cache: {cache_path}")

    for name, grid in grids.items():
        if grid.shape != (len(A_GRID), len(LAM_GRID)):
            raise ValueError(f"Unexpected {name} opacity-grid shape: {grid.shape}")
        if not np.all(np.isfinite(grid)) or np.any(grid <= 0):
            raise ValueError(f"Invalid values in {name} opacity grid")

    return {
        name: interp1d(
            A_GRID,
            grid,
            axis=0,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
        )
        for name, grid in grids.items()
    }


# =============================================================================
# UNCHANGED RADIATIVE TRANSFER
# =============================================================================

def planck_nu(wavelength_micron: np.ndarray, temperature_k: float) -> np.ndarray:
    wavelength_cm = 1.0e-4 * wavelength_micron
    exponent = H * C / (wavelength_cm * K_B * temperature_k)
    result = np.zeros_like(wavelength_micron)
    safe = exponent < 700.0
    result[safe] = (
        2.0 * H * C**2 / wavelength_cm[safe] ** 5
    ) / np.expm1(exponent[safe])
    return result * wavelength_cm**2 / C


def model_sideways(
    kappa_mix: np.ndarray,
    rho_dense: float,
    rho_rare: float,
    temperature_dense: float,
    temperature_rare: float,
    filling_fraction: float,
    sigma_total: float,
    wavelength: np.ndarray,
) -> np.ndarray:
    kappa = np.interp(wavelength, LAM_GRID, kappa_mix)
    effective_density = (
        filling_fraction * rho_dense + (1.0 - filling_fraction) * rho_rare
    )
    path_length = sigma_total / effective_density
    chi_effective = kappa * effective_density
    source = kappa * (
        filling_fraction * rho_dense * planck_nu(wavelength, temperature_dense)
        + (1.0 - filling_fraction)
        * rho_rare
        * planck_nu(wavelength, temperature_rare)
    )
    intensity = -np.expm1(-chi_effective * path_length) * source / chi_effective
    return intensity * ONE_ARCSEC2_SR


def model_standard(
    kappa_mix: np.ndarray,
    temperature_dense: float,
    temperature_rare: float,
    filling_fraction: float,
    sigma_dense: float,
    sigma_rare: float,
    wavelength: np.ndarray,
) -> np.ndarray:
    kappa = np.interp(wavelength, LAM_GRID, kappa_mix)
    intensity = (
        filling_fraction
        * planck_nu(wavelength, temperature_dense)
        * (-np.expm1(-kappa * sigma_dense))
        + (1.0 - filling_fraction)
        * planck_nu(wavelength, temperature_rare)
        * (-np.expm1(-kappa * sigma_rare))
    )
    return intensity * ONE_ARCSEC2_SR


def added_species(mode: str, theta: np.ndarray, base_parameter_count: int) -> tuple[float, float]:
    if mode == "baseline":
        return 0.0, 0.0
    graphite = float(theta[base_parameter_count])
    if mode == "graphite":
        return graphite, 0.0
    return graphite, float(theta[base_parameter_count + 1])


def composition_for(
    region: str,
    mode: str,
    theta: np.ndarray,
) -> dict[str, float]:
    base_parameter_count = 8
    graphite, sic = added_species(mode, theta, base_parameter_count)
    if region == "area1":
        corundum = AREA1_CORUNDUM_FRACTION
        iron = AREA1_IRON_FRACTION
    else:
        corundum = float(theta[4])
        iron = TRACE_FRACTION - corundum
    silicate = BASE_SILICATE_FRACTION - graphite - sic
    return {
        "silicate": silicate,
        "corundum": corundum,
        "iron": iron,
        "graphite": graphite,
        "sic": sic,
    }


def mixture_kappa(
    opacity: dict[str, Callable[[float], np.ndarray]],
    composition: dict[str, float],
    small_weight: float,
    small_radius: float,
    large_radius: float,
) -> np.ndarray:
    result = np.zeros_like(LAM_GRID)
    for species, mass_fraction in composition.items():
        if mass_fraction == 0.0:
            continue
        species_kappa = (
            small_weight * opacity[species](small_radius)
            + (1.0 - small_weight) * opacity[species](large_radius)
        )
        result += mass_fraction * species_kappa
    return result


# =============================================================================
# MCMC DEFINITIONS
# =============================================================================

def parameter_names(region: str, mode: str) -> tuple[str, ...]:
    if region == "area1":
        names = [
            "log10_rho_dense",
            "log10_rho_rare",
            "T_dense_K",
            "T_rare_K",
            "w_small",
            "a_small_micron",
            "a_large_micron",
            "log10_sigma_total",
        ]
    else:
        names = [
            "T_dense_K",
            "T_rare_K",
            "log10_sigma_dense",
            "log10_sigma_rare",
            "corundum_fraction",
            "w_small",
            "a_small_micron",
            "a_large_micron",
        ]
    if mode in ("graphite", "graphite_sic"):
        names.append("graphite_fraction")
    if mode == "graphite_sic":
        names.append("sic_fraction")
    return tuple(names)


def initial_guess_and_noise(region: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if region == "area1":
        initial = [-16.0, -18.0, 130.0, 480.0, 0.6, 0.2, 3.8, -4.0]
        noise = [0.3, 0.3, 5.0, 5.0, 0.05, 0.05, 0.5, 0.2]
    else:
        # d_corundum=0.005 starts inside the original [0, 0.01] trace pool.
        initial = [150.0, 250.0, -2.5, -4.5, 0.005, 0.5, 0.1, 4.0]
        noise = [5.0, 5.0, 0.2, 0.2, 0.001, 0.05, 0.05, 0.5]
    if mode in ("graphite", "graphite_sic"):
        initial.append(0.02)
        noise.append(0.01)
    if mode == "graphite_sic":
        initial.append(0.01)
        noise.append(0.008)
    return np.asarray(initial), np.asarray(noise)


def log_prior(region: str, mode: str, theta: np.ndarray) -> float:
    if region == "area1":
        (
            log_rho_dense,
            log_rho_rare,
            temperature_dense,
            temperature_rare,
            small_weight,
            small_radius,
            large_radius,
            log_sigma_total,
        ) = theta[:8]
        valid = (
            -20.0 <= log_rho_dense <= -14.0
            and -22.0 <= log_rho_rare <= -16.0
            and 50.0 <= temperature_dense <= 800.0
            and 50.0 <= temperature_rare <= 800.0
            and temperature_dense <= temperature_rare
            and 0.2 <= small_weight <= 1.0
            and 0.1 <= small_radius <= 0.4
            and 0.1 <= large_radius <= 7.0
            and small_radius < large_radius
            and -6.0 <= log_sigma_total <= -1.0
            and log_rho_dense > log_rho_rare
        )
    else:
        (
            temperature_dense,
            temperature_rare,
            log_sigma_dense,
            log_sigma_rare,
            corundum,
            small_weight,
            small_radius,
            large_radius,
        ) = theta[:8]
        valid = (
            50.0 <= temperature_dense <= 800.0
            and 50.0 <= temperature_rare <= 800.0
            and temperature_dense <= temperature_rare
            and -3.0 <= log_sigma_dense <= -1.0
            and -6.0 <= log_sigma_rare <= -3.5
            and 0.0 <= corundum <= TRACE_FRACTION
            and 0.2 <= small_weight <= 1.0
            and 0.1 <= small_radius <= 0.4
            and 0.1 <= large_radius <= 7.0
            and small_radius < large_radius
        )
    if not valid:
        return -np.inf

    graphite, sic = added_species(mode, theta, 8)
    if graphite < 0.0 or sic < 0.0:
        return -np.inf
    if graphite + sic > BASE_SILICATE_FRACTION:
        return -np.inf
    return 0.0


def unpack_and_model(
    region: str,
    mode: str,
    theta: np.ndarray,
    opacity: dict[str, Callable[[float], np.ndarray]],
    wavelength: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    composition = composition_for(region, mode, theta)
    if region == "area1":
        (
            log_rho_dense,
            log_rho_rare,
            temperature_dense,
            temperature_rare,
            small_weight,
            small_radius,
            large_radius,
            log_sigma_total,
        ) = theta[:8]
        kappa = mixture_kappa(
            opacity, composition, small_weight, small_radius, large_radius
        )
        flux = model_sideways(
            kappa,
            10.0**log_rho_dense,
            10.0**log_rho_rare,
            temperature_dense,
            temperature_rare,
            0.500,
            10.0**log_sigma_total,
            wavelength,
        )
    else:
        (
            temperature_dense,
            temperature_rare,
            log_sigma_dense,
            log_sigma_rare,
            _,
            small_weight,
            small_radius,
            large_radius,
        ) = theta[:8]
        kappa = mixture_kappa(
            opacity, composition, small_weight, small_radius, large_radius
        )
        flux = model_standard(
            kappa,
            temperature_dense,
            temperature_rare,
            0.444,
            10.0**log_sigma_dense,
            10.0**log_sigma_rare,
            wavelength,
        )
    return flux, composition


def chi_square(
    region: str,
    mode: str,
    theta: np.ndarray,
    opacity: dict[str, Callable[[float], np.ndarray]],
    wavelength: np.ndarray,
    observed_flux: np.ndarray,
    flux_error: np.ndarray,
) -> float:
    model_flux, _ = unpack_and_model(region, mode, theta, opacity, wavelength)
    if not np.all(np.isfinite(model_flux)) or np.any(model_flux <= 0.0):
        return np.inf
    error_log10 = flux_error / (observed_flux * np.log(10.0))
    return float(
        np.sum(((np.log10(model_flux) - np.log10(observed_flux)) / error_log10) ** 2)
    )


def initialize_walkers(
    region: str,
    mode: str,
    walkers: int,
    random_generator: np.random.Generator,
) -> np.ndarray:
    initial, noise = initial_guess_and_noise(region, mode)
    positions: list[np.ndarray] = []
    attempts = 0
    while len(positions) < walkers:
        trial = initial + noise * random_generator.standard_normal(len(initial))
        attempts += 1
        if np.isfinite(log_prior(region, mode, trial)):
            positions.append(trial)
        if attempts > 100000:
            raise RuntimeError(f"Could not initialize walkers for {region}/{mode}")
    return np.vstack(positions)


def load_region_data(data_dir: Path, region: str) -> tuple[np.ndarray, ...]:
    filename = "lobe.edge.data" if region == "area1" else "lobeedgedata2"
    data = np.loadtxt(data_dir / filename, delimiter=",")
    wavelength = data[:, 0]
    observed_flux = data[:, 1] * 1.0e-23
    keep = np.isfinite(wavelength) & np.isfinite(observed_flux) & (observed_flux > 0)
    wavelength = wavelength[keep]
    observed_flux = observed_flux[keep]
    flux_error = np.sqrt((0.05 * observed_flux) ** 2 + BACKGROUND_NOISE**2)
    return wavelength, observed_flux, flux_error


def run_fit(
    data_dir: Path,
    opacity: dict[str, Callable[[float], np.ndarray]],
    region: str,
    mode: str,
    walkers: int,
    steps: int,
    burn: int,
    thin: int,
    seed: int,
    progress: bool,
) -> FitResult:
    names = parameter_names(region, mode)
    ndim = len(names)
    if walkers < 2 * ndim:
        raise ValueError(f"Need at least {2 * ndim} walkers for {region}/{mode}")

    wavelength, observed_flux, flux_error = load_region_data(data_dir, region)
    generator = np.random.default_rng(seed)
    np.random.seed(seed)
    positions = initialize_walkers(region, mode, walkers, generator)

    def log_probability(theta: np.ndarray) -> float:
        prior = log_prior(region, mode, theta)
        if not np.isfinite(prior):
            return -np.inf
        value = chi_square(
            region,
            mode,
            theta,
            opacity,
            wavelength,
            observed_flux,
            flux_error,
        )
        if not np.isfinite(value):
            return -np.inf
        return prior - 0.5 * value

    print(f"\nRunning {region}: {MODE_LABELS[mode]} ({steps} steps)...")
    sampler = mc.EnsembleSampler(walkers, ndim, log_probability)
    sampler.run_mcmc(positions, steps, progress=progress)

    samples = sampler.get_chain(discard=burn, thin=thin, flat=True)
    log_probabilities = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    if len(samples) == 0:
        raise RuntimeError("No post-burn samples; decrease --burn or --thin")
    q16, median, q84 = np.percentile(samples, [16, 50, 84], axis=0)
    maximum_likelihood = samples[int(np.argmax(log_probabilities))]

    best_chi2 = chi_square(
        region,
        mode,
        maximum_likelihood,
        opacity,
        wavelength,
        observed_flux,
        flux_error,
    )
    n_data = len(wavelength)
    n_parameters = ndim
    degrees_of_freedom = n_data - n_parameters
    reduced_chi2 = best_chi2 / degrees_of_freedom if degrees_of_freedom > 0 else np.nan
    aic = best_chi2 + 2.0 * n_parameters
    bic = best_chi2 + n_parameters * np.log(n_data)

    try:
        tau = sampler.get_autocorr_time(tol=0)
        tau_max = float(np.max(tau))
        converged = bool(steps >= 50.0 * tau_max)
    except (mc.autocorr.AutocorrError, ValueError):
        tau_max = np.nan
        converged = False

    wavelength_model = np.logspace(
        np.log10(LAM_MIN_MICRON), np.log10(LAM_MAX_MICRON), 1000
    )
    flux_model, composition = unpack_and_model(
        region, mode, median, opacity, wavelength_model
    )
    result = FitResult(
        region=region,
        mode=mode,
        parameter_names=names,
        median=median,
        q16=q16,
        q84=q84,
        maximum_likelihood=maximum_likelihood,
        wavelength_data=wavelength,
        flux_data=observed_flux,
        flux_error=flux_error,
        wavelength_model=wavelength_model,
        flux_model=flux_model,
        composition=composition,
        n_data=n_data,
        n_parameters=n_parameters,
        degrees_of_freedom=degrees_of_freedom,
        chi2=best_chi2,
        reduced_chi2=reduced_chi2,
        aic=aic,
        bic=bic,
        acceptance_fraction=float(np.mean(sampler.acceptance_fraction)),
        tau_max=tau_max,
        converged_50tau=converged,
    )
    print_result(result)
    return result


# =============================================================================
# REPORTING
# =============================================================================

def print_result(result: FitResult) -> None:
    print(f"--- {result.region} | {MODE_LABELS[result.mode]} ---")
    for name, q16, median, q84 in zip(
        result.parameter_names, result.q16, result.median, result.q84
    ):
        print(
            f"{name:24s}: {median:.6g} "
            f"(-{median - q16:.3g}, +{q84 - median:.3g})"
        )
    print("Composition mass fractions at posterior median:")
    for species, fraction in result.composition.items():
        print(f"  {species:10s}: {fraction:.6f}")
    print(f"data points / parameters : {result.n_data} / {result.n_parameters}")
    if result.degrees_of_freedom <= 0:
        print(
            "WARNING: parameters >= data points; the model is underdetermined. "
            "Composition detection is not statistically identifiable from this fit alone."
        )
    print(f"chi2 (maximum likelihood): {result.chi2:.6g}")
    print(f"reduced chi2             : {result.reduced_chi2:.6g}")
    print(f"AIC                      : {result.aic:.6g}")
    print(f"BIC                      : {result.bic:.6g}")
    print(f"mean acceptance fraction : {result.acceptance_fraction:.4f}")
    if np.isfinite(result.tau_max):
        print(f"maximum autocorr. time   : {result.tau_max:.2f} steps")
    else:
        print("maximum autocorr. time   : unavailable")
    print(f"chain >= 50 tau          : {result.converged_50tau}")


def print_comparison(results: list[FitResult]) -> None:
    print("\n================ MODEL COMPARISON ================")
    for region in ("area1", "area2"):
        region_results = [result for result in results if result.region == region]
        if not region_results:
            continue
        baseline = next(
            (result for result in region_results if result.mode == "baseline"), None
        )
        print(f"\n{region}")
        print("model                       chi2       red.chi2       AIC         BIC")
        for result in region_results:
            suffix = ""
            if baseline is not None:
                suffix = (
                    f"   DeltaAIC={result.aic - baseline.aic:+.3f}"
                    f" DeltaBIC={result.bic - baseline.bic:+.3f}"
                )
            print(
                f"{result.mode:24s} {result.chi2:10.3f} "
                f"{result.reduced_chi2:12.3f} {result.aic:11.3f} "
                f"{result.bic:11.3f}{suffix}"
            )
        print("Lower AIC/BIC is preferred; negative deltas favor the added species.")
        if any(result.n_parameters >= result.n_data for result in region_results):
            print(
                "CAUTION: k >= n here. AIC/BIC are only descriptive and do not "
                "establish a species detection."
            )


def save_results(results: list[FitResult], output_dir: Path) -> None:
    csv_path = output_dir / "composition_model_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "region",
                "model",
                "chi2",
                "reduced_chi2",
                "AIC",
                "BIC",
                "acceptance_fraction",
                "tau_max_steps",
                "chain_ge_50tau",
                "n_data",
                "n_parameters",
                "degrees_of_freedom",
                "silicate_fraction",
                "corundum_fraction",
                "iron_fraction",
                "graphite_fraction",
                "sic_fraction",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.region,
                    result.mode,
                    result.chi2,
                    result.reduced_chi2,
                    result.aic,
                    result.bic,
                    result.acceptance_fraction,
                    result.tau_max,
                    result.converged_50tau,
                    result.n_data,
                    result.n_parameters,
                    result.degrees_of_freedom,
                    result.composition["silicate"],
                    result.composition["corundum"],
                    result.composition["iron"],
                    result.composition["graphite"],
                    result.composition["sic"],
                ]
            )

    json_path = output_dir / "composition_fit_parameters.json"
    serializable: list[dict[str, object]] = []
    for result in results:
        serializable.append(
            {
                "region": result.region,
                "model": result.mode,
                "parameters": {
                    name: {
                        "q16": float(q16),
                        "median": float(median),
                        "q84": float(q84),
                    }
                    for name, q16, median, q84 in zip(
                        result.parameter_names,
                        result.q16,
                        result.median,
                        result.q84,
                    )
                },
                "composition_at_median": result.composition,
                "fit_statistics_at_maximum_likelihood": {
                    "n_data": result.n_data,
                    "n_parameters": result.n_parameters,
                    "degrees_of_freedom": result.degrees_of_freedom,
                    "chi2": result.chi2,
                    "reduced_chi2": result.reduced_chi2,
                    "AIC": result.aic,
                    "BIC": result.bic,
                },
                "chain": {
                    "acceptance_fraction": result.acceptance_fraction,
                    "tau_max_steps": result.tau_max,
                    "chain_ge_50tau": result.converged_50tau,
                },
            }
        )
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(serializable, stream, indent=2)
    print(f"Saved comparison: {csv_path}")
    print(f"Saved parameters: {json_path}")


def make_comparison_plot(results: list[FitResult], output_dir: Path) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    colors = {
        "baseline": "#222222",
        "graphite": "#1f77b4",
        "graphite_sic": "#b22222",
    }
    for axis, region in zip(axes, ("area1", "area2")):
        region_results = [result for result in results if result.region == region]
        if not region_results:
            axis.set_visible(False)
            continue
        reference = region_results[0]
        axis.errorbar(
            reference.wavelength_data,
            reference.flux_data,
            yerr=reference.flux_error,
            fmt="o",
            color="black",
            markersize=5,
            label="Data",
            zorder=5,
        )
        for result in region_results:
            axis.plot(
                result.wavelength_model,
                result.flux_model,
                color=colors[result.mode],
                linewidth=2,
                label=(
                    f"{MODE_LABELS[result.mode]} "
                    f"(BIC={result.bic:.1f})"
                ),
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(LAM_MIN_MICRON, LAM_MAX_MICRON)
        axis.set_ylim(1e-26, 1e-19)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.set_title("Area 1: sideways slab" if region == "area1" else "Area 2: standard")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylabel(r"$F_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
    figure.suptitle("Dust-composition MCMC comparison")
    figure.tight_layout()
    path = output_dir / "graphite_sic_fit_comparison.png"
    figure.savefig(path, dpi=220, bbox_inches="tight")
    print(f"Saved plot: {path}")
    return path


# =============================================================================
# COMMAND LINE
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/maggi/ηCar "),
        help="Folder containing the original data and opacity files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "mcmc_composition_output",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=VALID_MODES,
        default=list(VALID_MODES),
        help="Models to run, in the requested order.",
    )
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument("--thin", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--rho-graphite", type=float, default=2.24)
    parser.add_argument("--rho-sic", type=float, default=3.22)
    parser.add_argument("--rebuild-opacity-cache", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.steps <= 1:
        raise ValueError("--steps must exceed 1")
    if not (0 <= args.burn < args.steps):
        raise ValueError("Require 0 <= --burn < --steps")
    if args.thin < 1:
        raise ValueError("--thin must be at least 1")
    if args.rho_graphite <= 0 or args.rho_sic <= 0:
        raise ValueError("Material densities must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    opacity = build_or_load_opacities(
        args.data_dir,
        args.output_dir,
        args.rho_graphite,
        args.rho_sic,
        args.rebuild_opacity_cache,
    )

    results: list[FitResult] = []
    fit_number = 0
    for region in ("area1", "area2"):
        for mode in args.models:
            fit_number += 1
            results.append(
                run_fit(
                    args.data_dir,
                    opacity,
                    region,
                    mode,
                    args.walkers,
                    args.steps,
                    args.burn,
                    args.thin,
                    args.seed + fit_number,
                    not args.no_progress,
                )
            )

    print_comparison(results)
    save_results(results, args.output_dir)
    make_comparison_plot(results, args.output_dir)
    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
