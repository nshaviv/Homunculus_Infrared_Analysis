#!/usr/bin/env python3
"""Build 18-micron 2-D emission maps from manuscript Figure 2, with NO rescaling.

Claude (Anthropic), 2026-11-16: copy of GPT's
build_figure2_flux_anchored_2d_emission.py with every post-fit factor removed.
The emission map is exactly the radiative-transfer result for the
Figure-2-distributed MCMC columns.  There is no column multiplier s and no
aperture-flux normalization (the former 0.64 / 0.70 factors).  The ratio of
the mapped aperture brightness to the local posterior-predictive brightness is
only reported as a diagnostic.

Original description follows.

Figure 2 supplies the relative projected total LOS-column field
K_LOS(x,y).  For each aperture independently, its mean Figure-2 column
normalizes that field to the phase-resolved LOS columns fitted by the MCMC:

    R_i(x,y) = K_LOS(x,y) / <K_LOS>_aperture_i,
    Sigma_phase,i(x,y) = Sigma_phase,i,MCMC R_i(x,y).

The posterior-representative phase temperatures, dense covering fraction,
phase mass ratio, grain-size law, Mie opacity, and shared calibration
amplitude are retained.  The Figure-2 column is split into foreground and
rear contributions using the Smith two-wall geometry, with the split forced
to sum exactly to K_LOS in every occupied pixel.  Finite-duration pixels just
outside the central-age surface inherit the nearest central-surface geometry.

No mass is solved or recalculated.  [Removed in this version: the flux normalization of the final map.]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.path import Path as PolygonPath
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter

import build_universal_fraction_whole_nebula_flux as universal
from build_area_flux_per_column_2d_maps import angular_grid
from build_smith_surface_effective_temperature_2d import (
    apertures_in_sky_coordinates,
    read_velocity_curve,
)
import two_phase_ratio_global_calibration_model as calibrated

from project_paths import (
    FIGURE2_COLUMN_MAP,
    FIGURE2_PROFILE,
    FIGURE_DIR,
    OBSERVED_DATA_DIR,
    RESULTS_ROOT,
    SMITH_GEOMETRY_DIR,
    WHOLE_NEBULA_GEOMETRY,
)


WAVELENGTH_MICRON = 18.0
POSITION_ANGLE_DEG = 132.0
DISTANCE_PC = 2300.0
PARSEC_CM = 3.0856775814913673e18
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
MSUN_G = 1.98847e33
REPRESENTATIVE_POSTERIOR_INDEX = 38803


def parse_arguments() -> argparse.Namespace:
    package = Path(__file__).resolve().parents[1]
    posterior = (
        package
        / "results"
        / "two_phase_ratio_global_calibration_3jy"
        / "exact_lognormal"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--posterior-samples", type=Path, default=posterior / "posterior_samples.npz"
    )
    parser.add_argument(
        "--posterior-predictive-observed",
        type=Path,
        default=posterior / "posterior_predictive_at_observed_wavelengths.csv",
    )
    parser.add_argument("--figure2-column", type=Path, default=FIGURE2_COLUMN_MAP)
    parser.add_argument("--figure2-profile", type=Path, default=FIGURE2_PROFILE)
    parser.add_argument("--geometry", type=Path, default=WHOLE_NEBULA_GEOMETRY)
    parser.add_argument(
        "--velocity-curve",
        type=Path,
        default=SMITH_GEOMETRY_DIR / "v_vs_theta.csv",
    )
    parser.add_argument(
        "--observed-map", type=Path, default=OBSERVED_DATA_DIR / "i18_map.npz"
    )
    parser.add_argument(
        "--observed-decisions",
        type=Path,
        default=OBSERVED_DATA_DIR / "i18_map_decisions.json",
    )
    parser.add_argument(
        "--representative-index", type=int, default=REPRESENTATIVE_POSTERIOR_INDEX
    )
    parser.add_argument(
        "--anchor-source",
        choices=("posterior_predictive", "observed"),
        default="posterior_predictive",
        help="Brightness used to close each extraction-region normalization.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_ROOT / "whole_nebula" / "figure2_beta0_no_rescaling",
    )
    parser.add_argument(
        "--figure-stem", default="figure2_2d_emission_no_rescaling"
    )
    return parser.parse_args()


def load_anchor_fluxes(path: Path) -> dict[str, dict[str, float]]:
    with path.expanduser().resolve().open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    output: dict[str, dict[str, float]] = {}
    for key, label in (("area1", "Area 1"), ("area2", "Area 2")):
        candidates = [row for row in rows if row["area"] == label]
        row = min(
            candidates,
            key=lambda item: abs(float(item["wavelength_micron"]) - WAVELENGTH_MICRON),
        )
        output[key] = {
            "wavelength_micron": float(row["wavelength_micron"]),
            "observed_jy_arcsec2": float(row["observed_flux_cgs"]) / 1.0e-23,
            "posterior_predictive_jy_arcsec2": (
                float(row["latent_flux_median_cgs"]) / 1.0e-23
            ),
            "posterior_predictive_q16_jy_arcsec2": (
                float(row["latent_flux_q16_cgs"]) / 1.0e-23
            ),
            "posterior_predictive_q84_jy_arcsec2": (
                float(row["latent_flux_q84_cgs"]) / 1.0e-23
            ),
        }
    return output


def load_figure2(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path.expanduser().resolve(), allow_pickle=False) as product:
        column = np.asarray(product["column_g_cm2_per_msun"], dtype=float)
        edges = np.asarray(product["edges_arcsec"], dtype=float)
    if column.shape != (len(edges) - 1, len(edges) - 1):
        raise ValueError("Figure-2 column grid and edge array are inconsistent.")
    centers = 0.5 * (edges[:-1] + edges[1:])
    return column, centers, edges


def read_figure2_profiles(
    path: Path,
) -> tuple[PchipInterpolator, PchipInterpolator]:
    table = np.genfromtxt(path.expanduser().resolve(), delimiter=",", names=True)
    latitude = np.asarray(table["theta_deg"], dtype=float)
    velocity = np.asarray(table["velocity_kms"], dtype=float)
    mass_per_sr = np.asarray(
        table["mass_per_solid_angle_fraction_per_sr"], dtype=float
    )
    return (
        PchipInterpolator(latitude, velocity, extrapolate=True),
        PchipInterpolator(latitude, mass_per_sr, extrapolate=True),
    )


def fill_nearest(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not np.any(valid):
        raise ValueError("Cannot extend an empty geometry map.")
    indices = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    return np.where(valid, array, array[tuple(indices)])


def resample_geometry_to_figure2(
    geometry: dict[str, np.ndarray],
    observed_x: np.ndarray,
    observed_y: np.ndarray,
    transverse: np.ndarray,
    polar: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    pa = np.deg2rad(POSITION_ANGLE_DEG)
    sky_x = transverse * np.cos(pa) - polar * np.sin(pa)
    sky_y = transverse * np.sin(pa) + polar * np.cos(pa)
    points = np.column_stack([sky_y.ravel(), sky_x.ravel()])
    result: dict[str, np.ndarray] = {}
    central_surface_support: dict[str, np.ndarray] = {}
    for side in ("front", "back"):
        latitude_key = f"{side}_abs_latitude_deg"
        valid = np.isfinite(geometry[latitude_key])
        central_surface_support[side] = RegularGridInterpolator(
            (observed_y, observed_x),
            valid.astype(float),
            method="nearest",
            bounds_error=False,
            fill_value=0.0,
        )(points).reshape(transverse.shape) > 0.5
        for suffix in ("abs_latitude_deg", "radius_cm", "los_per_radial"):
            key = f"{side}_{suffix}"
            source = fill_nearest(np.asarray(geometry[key], dtype=float), valid)
            interpolator = RegularGridInterpolator(
                (observed_y, observed_x),
                source,
                method="linear",
                bounds_error=False,
                fill_value=None,
            )
            result[key] = interpolator(points).reshape(transverse.shape)
    return result, central_surface_support


def reproject_observed_map(
    path: Path,
    decisions_path: Path,
    transverse: np.ndarray,
    polar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path.expanduser().resolve(), allow_pickle=True) as product:
        observed_original = np.asarray(product["i18_map"], dtype=float)
        footprint_original = np.asarray(product["footprint"], dtype=bool)
    decisions = json.loads(
        decisions_path.expanduser().resolve().read_text(encoding="utf-8")
    )
    x, y, _, _ = angular_grid(observed_original.shape, decisions)
    observed = np.flipud(observed_original)
    footprint = np.flipud(footprint_original)
    pa = np.deg2rad(POSITION_ANGLE_DEG)
    sky_x = transverse * np.cos(pa) - polar * np.sin(pa)
    sky_y = transverse * np.sin(pa) + polar * np.cos(pa)
    points = np.column_stack([sky_y.ravel(), sky_x.ravel()])
    observed_reprojected = RegularGridInterpolator(
        (y, x), observed, bounds_error=False, fill_value=np.nan
    )(points).reshape(transverse.shape)
    footprint_reprojected = RegularGridInterpolator(
        (y, x),
        footprint.astype(float),
        method="nearest",
        bounds_error=False,
        fill_value=0.0,
    )(points).reshape(transverse.shape) > 0.5
    return observed_reprojected, footprint_reprojected, x, y


def transformed_apertures(velocity_curve: PchipInterpolator) -> dict[str, np.ndarray]:
    sky = apertures_in_sky_coordinates(velocity_curve)
    pa = np.deg2rad(POSITION_ANGLE_DEG)
    result: dict[str, np.ndarray] = {}
    for name, polygon in sky.items():
        x = polygon[:, 0]
        y = polygon[:, 1]
        transverse = x * np.cos(pa) + y * np.sin(pa)
        polar = -x * np.sin(pa) + y * np.cos(pa)
        result[name] = np.column_stack([transverse, polar])
    return result


def polygon_mask(
    polygon: np.ndarray, transverse: np.ndarray, polar: np.ndarray
) -> np.ndarray:
    points = np.column_stack([transverse.ravel(), polar.ravel()])
    return PolygonPath(polygon).contains_points(points).reshape(transverse.shape)


def split_figure2_column(
    total_column: np.ndarray,
    geometry: dict[str, np.ndarray],
    mass_curve: PchipInterpolator,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    front_lat = np.clip(geometry["front_abs_latitude_deg"], 0.0, 90.0)
    back_lat = np.clip(geometry["back_abs_latitude_deg"], 0.0, 90.0)
    front_shape = np.asarray(mass_curve(front_lat), dtype=float) / (
        geometry["front_radius_cm"] ** 2
    )
    back_shape = np.asarray(mass_curve(back_lat), dtype=float) / (
        geometry["back_radius_cm"] ** 2
    )
    front_weight = front_shape * geometry["front_los_per_radial"]
    back_weight = back_shape * geometry["back_los_per_radial"]
    denominator = front_weight + back_weight
    if np.any(~np.isfinite(denominator[total_column > 0.0])) or np.any(
        denominator[total_column > 0.0] <= 0.0
    ):
        raise ValueError("Foreground/rear Figure-2 split is not finite and positive.")
    fraction_front = np.divide(
        front_weight,
        denominator,
        out=np.full_like(denominator, 0.5),
        where=denominator > 0.0,
    )
    front = total_column * fraction_front
    back = total_column - front
    error = float(np.max(np.abs(front + back - total_column)))
    return front, back, {
        "maximum_component_sum_error_g_cm2_per_msun": error,
        "figure2_column_weighted_front_fraction": float(
            np.sum(front) / np.sum(total_column)
        ),
        "figure2_column_weighted_back_fraction": float(
            np.sum(back) / np.sum(total_column)
        ),
    }


def prepare_area_fields(
    config: dict[str, float | str],
    temperature_reference: dict[str, float | str],
    state: dict[str, object],
    geometry: dict[str, np.ndarray],
    total_column_per_msun: np.ndarray,
    front_column_per_msun: np.ndarray,
    back_column_per_msun: np.ndarray,
    aperture: np.ndarray,
    velocity_curve: PchipInterpolator,
    mass_curve: PchipInterpolator,
) -> tuple[dict[str, np.ndarray | float], dict[str, float]]:
    latitude_grid = np.arange(0.0, 90.0001, 0.05)
    central_age_seconds = 152.9 * 365.25 * 24.0 * 3600.0
    radius_grid = (
        np.asarray(velocity_curve(latitude_grid), dtype=float)
        * 1.0e5
        * central_age_seconds
    )
    radius_curve = PchipInterpolator(latitude_grid, radius_grid, extrapolate=True)
    dense_kappa_grid, rare_kappa_grid, clipping = universal.kappa_latitude_curve(
        latitude_grid,
        mass_curve,
        radius_curve,
        float(config["anchor_latitude_deg"]),
        float(config["a_dense_anchor_micron"]),
        float(config["a_rare_anchor_micron"]),
        float(state["p_size"]),
        float(state["q_density_size"]),
        float(config["corundum_fraction"]),
    )
    front_lat = np.clip(geometry["front_abs_latitude_deg"], 0.0, 90.0)
    back_lat = np.clip(geometry["back_abs_latitude_deg"], 0.0, 90.0)
    kappa_dense_front = universal.interpolate_map(
        front_lat, latitude_grid, dense_kappa_grid
    )
    kappa_dense_back = universal.interpolate_map(
        back_lat, latitude_grid, dense_kappa_grid
    )
    kappa_rare_front = universal.interpolate_map(
        front_lat, latitude_grid, rare_kappa_grid
    )
    kappa_rare_back = universal.interpolate_map(
        back_lat, latitude_grid, rare_kappa_grid
    )

    anchor_radius = float(
        radius_curve(float(temperature_reference["anchor_latitude_deg"]))
    )
    exponent = 0.5
    temperature_dense_front = float(temperature_reference["T_dense_anchor_K"]) * (
        anchor_radius / geometry["front_radius_cm"]
    ) ** exponent
    temperature_dense_back = float(temperature_reference["T_dense_anchor_K"]) * (
        anchor_radius / geometry["back_radius_cm"]
    ) ** exponent
    temperature_rare_front = float(temperature_reference["T_rare_anchor_K"]) * (
        anchor_radius / geometry["front_radius_cm"]
    ) ** exponent
    temperature_rare_back = float(temperature_reference["T_rare_anchor_K"]) * (
        anchor_radius / geometry["back_radius_cm"]
    ) ** exponent

    f = float(config["fraction"])
    anchor_column = float(np.mean(total_column_per_msun[aperture]))
    if not np.isfinite(anchor_column) or anchor_column <= 0.0:
        raise ValueError("The Figure-2 anchor column is not positive and finite.")
    column_ratio = total_column_per_msun / anchor_column
    front_fraction = np.divide(
        front_column_per_msun,
        total_column_per_msun,
        out=np.zeros_like(total_column_per_msun),
        where=total_column_per_msun > 0.0,
    )
    back_fraction = np.divide(
        back_column_per_msun,
        total_column_per_msun,
        out=np.zeros_like(total_column_per_msun),
        where=total_column_per_msun > 0.0,
    )
    sigma_dense_total = float(config["sigma_dense_total_LOS_g_cm2"])
    sigma_rare_total = float(config["sigma_rare_total_LOS_g_cm2"])
    fields: dict[str, np.ndarray | float] = {
        "column_ratio": column_ratio,
        "front_fraction": front_fraction,
        "back_fraction": back_fraction,
        "kappa_dense_front": kappa_dense_front,
        "kappa_dense_back": kappa_dense_back,
        "kappa_rare_front": kappa_rare_front,
        "kappa_rare_back": kappa_rare_back,
        "temperature_dense_front": temperature_dense_front,
        "temperature_dense_back": temperature_dense_back,
        "temperature_rare_front": temperature_rare_front,
        "temperature_rare_back": temperature_rare_back,
        "covering_fraction": f,
        "sigma_dense_total_LOS_g_cm2": sigma_dense_total,
        "sigma_rare_total_LOS_g_cm2": sigma_rare_total,
        "global_calibration_amplitude": float(
            state["global_calibration_amplitude"]
        ),
    }
    diagnostics = {
        "figure2_anchor_mean_column_g_cm2_per_msun": anchor_column,
        "fitted_sigma_dense_total_LOS_g_cm2": sigma_dense_total,
        "fitted_sigma_rare_total_LOS_g_cm2": sigma_rare_total,
        "recovered_aperture_mean_sigma_dense_total_LOS_g_cm2": float(
            np.mean((sigma_dense_total * column_ratio)[aperture])
        ),
        "recovered_aperture_mean_sigma_rare_total_LOS_g_cm2": float(
            np.mean((sigma_rare_total * column_ratio)[aperture])
        ),
        "covering_fraction": f,
        "temperature_reference": "Area 1",
        "temperature_reference_latitude_deg": float(
            temperature_reference["anchor_latitude_deg"]
        ),
        "temperature_reference_dense_K": float(
            temperature_reference["T_dense_anchor_K"]
        ),
        "temperature_reference_rare_K": float(
            temperature_reference["T_rare_anchor_K"]
        ),
        **clipping,
    }
    return fields, diagnostics


def evaluate_surface_brightness(
    fields: dict[str, np.ndarray | float],
    selection: np.ndarray | None = None,
) -> np.ndarray:
    def selected(name: str) -> np.ndarray:
        value = np.asarray(fields[name], dtype=float)
        return value if selection is None else value[selection]

    f = float(fields["covering_fraction"])
    column_ratio = selected("column_ratio")
    front_fraction = selected("front_fraction")
    back_fraction = selected("back_fraction")
    sigma_dense_total = (
        float(fields["sigma_dense_total_LOS_g_cm2"]) * column_ratio
    )
    sigma_rare_total = (
        float(fields["sigma_rare_total_LOS_g_cm2"]) * column_ratio
    )
    sigma_dense_front = sigma_dense_total * front_fraction
    sigma_dense_back = sigma_dense_total * back_fraction
    sigma_rare_front = sigma_rare_total * front_fraction
    sigma_rare_back = sigma_rare_total * back_fraction
    tau_dense_front = selected("kappa_dense_front") * sigma_dense_front
    tau_dense_back = selected("kappa_dense_back") * sigma_dense_back
    tau_rare_front = selected("kappa_rare_front") * sigma_rare_front
    tau_rare_back = selected("kappa_rare_back") * sigma_rare_back
    emission_front = (
        f
        * universal.planck_nu(
            WAVELENGTH_MICRON, selected("temperature_dense_front")
        )
        * -np.expm1(-tau_dense_front)
        + (1.0 - f)
        * universal.planck_nu(
            WAVELENGTH_MICRON, selected("temperature_rare_front")
        )
        * -np.expm1(-tau_rare_front)
    )
    transmission_front = f * np.exp(-tau_dense_front) + (1.0 - f) * np.exp(
        -tau_rare_front
    )
    emission_back = (
        f
        * universal.planck_nu(
            WAVELENGTH_MICRON, selected("temperature_dense_back")
        )
        * -np.expm1(-tau_dense_back)
        + (1.0 - f)
        * universal.planck_nu(
            WAVELENGTH_MICRON, selected("temperature_rare_back")
        )
        * -np.expm1(-tau_rare_back)
    )
    physical = emission_front + transmission_front * emission_back
    reported = float(fields["global_calibration_amplitude"]) * physical
    return reported * universal.ARCSEC2_SR / universal.JY_CGS


def draw_figure(
    output_png: Path,
    output_pdf: Path,
    centers: np.ndarray,
    observed: np.ndarray,
    footprint: np.ndarray,
    area1: np.ndarray,
    area2: np.ndarray,
    apertures: dict[str, np.ndarray],
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )
    model_support = (area1 > 0.0) | (area2 > 0.0)
    observed_display = np.where(footprint & model_support, observed, np.nan)
    # Very light display smoothing; fill outside the cut with the median so
    # the mask edge does not acquire a dark zero-fill rim.
    fill_value = float(np.nanmedian(observed_display))
    observed_filled = np.where(
        np.isfinite(observed_display), observed_display, fill_value
    )
    observed_smoothed = gaussian_filter(observed_filled, sigma=1.0)
    observed_display = np.where(
        np.isfinite(observed_display), observed_smoothed, np.nan
    )
    area1_display = np.where(area1 > 0.0, area1, np.nan)
    area2_display = np.where(area2 > 0.0, area2, np.nan)
    positive = np.concatenate(
        [
            item[np.isfinite(item) & (item > 0.0)]
            for item in (observed_display, area1_display, area2_display)
        ]
    )
    vmin = max(float(np.percentile(positive, 2.0)), 0.5)
    vmax = float(np.percentile(positive, 99.5))
    cmap = mpl.colormaps["magma"].copy()
    cmap.set_bad("white")
    norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
    extent = [centers[0], centers[-1], centers[0], centers[-1]]
    figure, axes = plt.subplots(
        1, 3, figsize=(12.2, 4.45), sharex=True, sharey=True, constrained_layout=True
    )
    panels = (
        (observed_display, r"Observed 18 $\mu$m", None),
        (area2_display, r"Area 2 normalization", "Area 2"),
        (area1_display, r"Area 1 normalization", "Area 1"),
    )
    image = None
    for axis, (data, title, aperture_name) in zip(axes, panels, strict=True):
        image = axis.imshow(
            data,
            origin="lower",
            extent=extent,
            interpolation="bilinear",
            cmap=cmap,
            norm=norm,
            aspect="equal",
            rasterized=True,
        )
        axis.plot(0.0, 0.0, "+", color="#202020", ms=7.0, mew=1.6)
        axis.plot(0.0, 0.0, "+", color="white", ms=7.0, mew=0.7)
        if aperture_name is not None:
            polygon = apertures[aperture_name]
            closed = np.vstack([polygon, polygon[0]])
            axis.plot(closed[:, 0], closed[:, 1], color="#202020", lw=1.8)
            axis.plot(closed[:, 0], closed[:, 1], color="white", lw=0.75)
        axis.set_title(title)
        axis.set_xlabel("Transverse offset (arcsec)")
        axis.tick_params(top=True, right=True, direction="in")
        axis.minorticks_on()
    axes[0].set_ylabel("Projected polar-axis offset (arcsec)")
    colorbar = figure.colorbar(
        image, ax=axes, orientation="horizontal", shrink=0.72, pad=0.05
    )
    colorbar.set_label(r"18-$\mu$m surface brightness (Jy arcsec$^{-2}$)")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=400, facecolor="white")
    figure.savefig(output_pdf, facecolor="white")
    plt.close(figure)


def main() -> None:
    args = parse_arguments()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    figure_png = FIGURE_DIR / f"{args.figure_stem}.png"
    figure_pdf = FIGURE_DIR / f"{args.figure_stem}.pdf"

    total_column, centers, edges = load_figure2(args.figure2_column)
    transverse, polar = np.meshgrid(centers, centers)
    observed, footprint, observed_x, observed_y = reproject_observed_map(
        args.observed_map, args.observed_decisions, transverse, polar
    )
    native_geometry = universal.load_geometry(args.geometry.expanduser().resolve())
    geometry, central_surface_support = resample_geometry_to_figure2(
        native_geometry, observed_x, observed_y, transverse, polar
    )
    velocity_curve, mass_curve = read_figure2_profiles(args.figure2_profile)
    front_column, back_column, split_diagnostics = split_figure2_column(
        total_column, geometry, mass_curve
    )

    aperture_velocity = read_velocity_curve(args.velocity_curve.expanduser().resolve())
    apertures = transformed_apertures(aperture_velocity)
    aperture_masks = {
        "area1": polygon_mask(apertures["Area 1"], transverse, polar),
        "area2": polygon_mask(apertures["Area 2"], transverse, polar),
    }

    with np.load(
        args.posterior_samples.expanduser().resolve(), allow_pickle=False
    ) as product:
        samples = np.asarray(product["samples"], dtype=float)
    if not 0 <= args.representative_index < len(samples):
        raise IndexError("Representative posterior index is outside the saved chain.")
    theta = samples[args.representative_index]
    state = calibrated.derive_state(theta)
    universal.configure_temperature_beta(0.0)
    configs = {
        area: universal.area_configuration(area, state)
        for area in ("area1", "area2")
    }
    anchors = load_anchor_fluxes(args.posterior_predictive_observed)

    models: dict[str, np.ndarray] = {}
    raw_models: dict[str, np.ndarray] = {}
    area_fields: dict[str, dict[str, np.ndarray | float]] = {}
    diagnostics: dict[str, dict[str, object]] = {}
    pixel_arcsec = float(edges[1] - edges[0])
    pixel_area_arcsec2 = pixel_arcsec**2
    for area in ("area1", "area2"):
        fields, phase_diagnostics = prepare_area_fields(
            configs[area],
            configs["area1"],
            state,
            geometry,
            total_column,
            front_column,
            back_column,
            aperture_masks[area],
            velocity_curve,
            mass_curve,
        )
        target_key = (
            "posterior_predictive_jy_arcsec2"
            if args.anchor_source == "posterior_predictive"
            else "observed_jy_arcsec2"
        )
        target = float(anchors[area][target_key])
        raw_model = evaluate_surface_brightness(fields)
        if np.any(~np.isfinite(raw_model)) or np.any(raw_model < 0.0):
            raise ValueError(f"{area} emission map is not finite and non-negative.")
        model = raw_model  # no rescaling of any kind
        mapped_aperture = float(np.mean(model[aperture_masks[area]]))
        raw_models[area] = raw_model
        models[area] = model
        area_fields[area] = fields
        diagnostics[area] = {
            "whole_map_integrated_flux_jy": float(
                np.sum(model) * pixel_area_arcsec2
            ),
            "anchor": anchors[area],
            "local_flux_reference": args.anchor_source,
            "local_flux_reference_jy_arcsec2": target,
            "mapped_aperture_mean_jy_arcsec2": mapped_aperture,
            "diagnostic_mapped_to_local_flux_ratio": mapped_aperture / target,
            "aperture_pixel_count": int(np.count_nonzero(aperture_masks[area])),
            "aperture_pixelized_area_arcsec2": float(
                np.count_nonzero(aperture_masks[area]) * pixel_area_arcsec2
            ),
            **phase_diagnostics,
        }

    distance_cm = DISTANCE_PC * PARSEC_CM
    physical_pixel_area = (pixel_arcsec * ARCSEC_TO_RAD * distance_cm) ** 2
    recovered_mass = float(np.sum(total_column) * physical_pixel_area / MSUN_G)
    component_sum_error = float(
        np.max(np.abs(front_column + back_column - total_column))
    )
    if not np.isclose(recovered_mass, 1.0, rtol=3.0e-3, atol=0.0):
        raise ValueError(f"Figure-2 map recovers {recovered_mass:.8f} Msun, not 1.")
    if component_sum_error > 1.0e-14:
        raise ValueError("Figure-2 foreground and rear columns do not sum exactly.")
    temperature_keys = (
        "temperature_dense_front",
        "temperature_dense_back",
        "temperature_rare_front",
        "temperature_rare_back",
    )
    temperature_difference = max(
        float(
            np.max(
                np.abs(
                    np.asarray(area_fields["area1"][key])
                    - np.asarray(area_fields["area2"][key])
                )
            )
        )
        for key in temperature_keys
    )
    if temperature_difference > 1.0e-10:
        raise ValueError("Area-1 and Area-2 spatial temperature fields differ.")
    for area in ("area1", "area2"):
        for phase in ("dense", "rare"):
            fitted = diagnostics[area][f"fitted_sigma_{phase}_total_LOS_g_cm2"]
            recovered = diagnostics[area][
                f"recovered_aperture_mean_sigma_{phase}_total_LOS_g_cm2"
            ]
            if not np.isclose(recovered, fitted, rtol=1.0e-12, atol=0.0):
                raise ValueError(f"{area} {phase} LOS-column normalization failed.")

    draw_figure(
        figure_png,
        figure_pdf,
        centers,
        observed,
        footprint,
        models["area1"],
        models["area2"],
        apertures,
    )
    arrays = output / "figure2_2d_emission.npz"
    np.savez_compressed(
        arrays,
        transverse_arcsec=centers,
        projected_polar_arcsec=centers,
        figure2_total_column_g_cm2_per_msun=total_column,
        figure2_front_column_g_cm2_per_msun=front_column,
        figure2_back_column_g_cm2_per_msun=back_column,
        observed_reprojected_jy_arcsec2=observed,
        observed_footprint=footprint,
        area1_jy_arcsec2=models["area1"],
        area2_jy_arcsec2=models["area2"],
        area1_aperture_mask=aperture_masks["area1"],
        area2_aperture_mask=aperture_masks["area2"],
        shared_temperature_dense_front_K=area_fields["area1"][
            "temperature_dense_front"
        ],
        shared_temperature_dense_back_K=area_fields["area1"][
            "temperature_dense_back"
        ],
        shared_temperature_rare_front_K=area_fields["area1"][
            "temperature_rare_front"
        ],
        shared_temperature_rare_back_K=area_fields["area1"][
            "temperature_rare_back"
        ],
    )
    summary = {
        "method": (
            "MCMC phase LOS columns multiplied by the relative manuscript "
            "Figure-2 field K_LOS(x,y)/mean_aperture[K_LOS]; the emission map "
            "is the transfer result itself, with no column or flux rescaling"
        ),
        "wavelength_micron": WAVELENGTH_MICRON,
        "temperature_emissivity_beta": 0.0,
        "temperature_distance_exponent": 0.5,
        "mass_recalculated": False,
        "any_post_fit_rescaling": False,
        "representative_posterior_index": args.representative_index,
        "global_calibration_amplitude": float(
            state["global_calibration_amplitude"]
        ),
        "figure2_mass_recovered_msun": recovered_mass,
        "figure2_component_sum_error_g_cm2_per_msun": component_sum_error,
        "maximum_area1_area2_temperature_field_difference_K": (
            temperature_difference
        ),
        "figure2_front_rear_split": split_diagnostics,
        "finite_duration_geometry_extension": {
            "method": (
                "Figure-2 pixels outside the central-age two-wall raster inherit "
                "the nearest central-surface latitude, radius, and LOS factor"
            ),
            "figure2_column_fraction_outside_front_central_surface": float(
                np.sum(total_column[~central_surface_support["front"]])
                / np.sum(total_column)
            ),
            "figure2_column_fraction_outside_back_central_surface": float(
                np.sum(total_column[~central_surface_support["back"]])
                / np.sum(total_column)
            ),
        },
        "area1": diagnostics["area1"],
        "area2": diagnostics["area2"],
        "files": {
            "figure_png": str(figure_png),
            "figure_pdf": str(figure_pdf),
            "arrays": str(arrays),
        },
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
