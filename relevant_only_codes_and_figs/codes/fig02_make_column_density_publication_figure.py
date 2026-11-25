#!/usr/bin/env python3
"""Build a publication-quality projected Homunculus column-density map.

The input profile supplies the smoothed Smith-style latitude dependences of
the expansion velocity and mass per solid angle.  The map represents a total
Homunculus mass of one solar mass, distributed uniformly over a 20-year
ejection and projected at an inclination of 41 degrees from the line of
sight.  All projected surface crossings are added.

This script changes only the presentation of the calculation.  The output
grid is also saved so the plotted values remain reproducible.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


MSUN_G = 1.98847e33
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
KM_TO_CM = 1.0e5
KPC_TO_CM = 3.0856775814913673e21
ARCSEC_PER_RADIAN = 206264.80624709636


def read_profiles(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    latitude_deg = np.array([float(row["theta_deg"]) for row in rows])
    velocity_kms = np.array([float(row["velocity_kms"]) for row in rows])
    mass_per_sr = np.array(
        [float(row["mass_per_solid_angle_fraction_per_sr"]) for row in rows]
    )
    if not (
        np.all(np.diff(latitude_deg) > 0)
        and latitude_deg[0] == 0.0
        and latitude_deg[-1] == 90.0
    ):
        raise ValueError("The latitude grid must increase from 0 to 90 degrees.")
    return latitude_deg, velocity_kms, mass_per_sr


def bilinear_deposit(
    image_mass: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mass: np.ndarray,
    extent_cm: float,
) -> None:
    """Deposit point masses onto the projected grid with cloud-in-cell weights."""

    pixels = image_mass.shape[0]
    col_float = (x + extent_cm) / (2.0 * extent_cm) * pixels - 0.5
    row_float = (y + extent_cm) / (2.0 * extent_cm) * pixels - 0.5
    col0 = np.floor(col_float).astype(np.int64)
    row0 = np.floor(row_float).astype(np.int64)
    fx = col_float - col0
    fy = row_float - row0

    for dc, dr, weight in (
        (0, 0, (1.0 - fx) * (1.0 - fy)),
        (1, 0, fx * (1.0 - fy)),
        (0, 1, (1.0 - fx) * fy),
        (1, 1, fx * fy),
    ):
        col = col0 + dc
        row = row0 + dr
        valid = (col >= 0) & (col < pixels) & (row >= 0) & (row < pixels)
        index = row[valid] * pixels + col[valid]
        image_mass += np.bincount(
            index,
            weights=mass[valid] * weight[valid],
            minlength=pixels * pixels,
        ).reshape(pixels, pixels)


def build_projected_column(
    latitude_profile_deg: np.ndarray,
    velocity_profile_kms: np.ndarray,
    mass_profile_per_sr: np.ndarray,
    *,
    pixels: int = 650,
    latitude_step_deg: float = 0.25,
    azimuth_samples: int = 1440,
    layers: int = 101,
    inclination_deg: float = 41.0,
    image_epoch: float = 2000.0,
    ejection_epoch: float = 1847.1,
    ejection_duration_years: float = 20.0,
    distance_kpc: float = 2.3,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Project the finite-duration axisymmetric shell onto the plane of sky."""

    latitude_edges_deg = np.arange(
        -90.0, 90.0 + latitude_step_deg, latitude_step_deg
    )
    latitude_deg = 0.5 * (latitude_edges_deg[:-1] + latitude_edges_deg[1:])
    latitude = np.deg2rad(latitude_deg)
    dlatitude = np.deg2rad(latitude_step_deg)

    phi_edges = np.linspace(0.0, 2.0 * np.pi, azimuth_samples + 1)
    phi = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    dphi = 2.0 * np.pi / azimuth_samples

    absolute_latitude = np.abs(latitude_deg)
    velocity = np.interp(
        absolute_latitude, latitude_profile_deg, velocity_profile_kms
    )
    mass_per_sr = np.interp(
        absolute_latitude, latitude_profile_deg, mass_profile_per_sr
    )

    # One angular cell carries q(latitude) dOmega.  Renormalization removes
    # only the sub-grid midpoint integration error; it does not change the
    # supplied latitude dependence.
    latitude_weights = mass_per_sr * np.cos(latitude) * dlatitude * dphi
    angular_mass = np.repeat(latitude_weights, azimuth_samples)
    angular_mass /= angular_mass.sum()

    latitude_flat = np.repeat(latitude, azimuth_samples)
    phi_flat = np.tile(phi, latitude.size)
    velocity_flat = np.repeat(velocity, azimuth_samples)

    cos_latitude = np.cos(latitude_flat)
    unit_x = cos_latitude * np.cos(phi_flat)
    unit_y = cos_latitude * np.sin(phi_flat)
    unit_z = np.sin(latitude_flat)

    inclination = np.deg2rad(inclination_deg)
    # The horizontal screen axis is perpendicular to the projected symmetry
    # axis; the vertical screen axis follows the projected polar direction.
    screen_x_unit = unit_y
    screen_y_unit = -np.cos(inclination) * unit_x + np.sin(inclination) * unit_z

    mean_age_years = image_epoch - ejection_epoch
    maximum_age_years = mean_age_years + ejection_duration_years / 2.0
    maximum_radius_cm = (
        velocity_profile_kms.max()
        * KM_TO_CM
        * maximum_age_years
        * SECONDS_PER_YEAR
    )
    extent_cm = 1.045 * maximum_radius_cm
    image_mass = np.zeros((pixels, pixels), dtype=np.float64)

    for layer_index in range(layers):
        launch_offset_years = (
            (layer_index + 0.5) / layers - 0.5
        ) * ejection_duration_years
        age_years = mean_age_years - launch_offset_years
        radius_cm = velocity_flat * KM_TO_CM * age_years * SECONDS_PER_YEAR
        x = radius_cm * screen_x_unit
        y = radius_cm * screen_y_unit
        cell_mass = angular_mass * (MSUN_G / layers)
        bilinear_deposit(image_mass, x, y, cell_mass, extent_cm)

    pixel_size_cm = 2.0 * extent_cm / pixels
    column = image_mass / pixel_size_cm**2
    recovered_mass_msun = column.sum() * pixel_size_cm**2 / MSUN_G

    distance_cm = distance_kpc * KPC_TO_CM
    extent_arcsec = extent_cm / distance_cm * ARCSEC_PER_RADIAN
    edges_arcsec = np.linspace(-extent_arcsec, extent_arcsec, pixels + 1)
    metadata = {
        "total_mass_msun": 1.0,
        "recovered_mass_msun": float(recovered_mass_msun),
        "inclination_deg": inclination_deg,
        "image_epoch": image_epoch,
        "ejection_epoch": ejection_epoch,
        "ejection_duration_years": ejection_duration_years,
        "finite_duration_layers": layers,
        "distance_kpc": distance_kpc,
        "pixel_size_arcsec": float(2.0 * extent_arcsec / pixels),
        "map_half_width_arcsec": float(extent_arcsec),
        "profile_solid_angle_integral": float(
            4.0
            * np.pi
            * np.trapezoid(
                mass_profile_per_sr
                * np.cos(np.deg2rad(latitude_profile_deg)),
                np.deg2rad(latitude_profile_deg),
            )
        ),
    }
    return column, edges_arcsec, metadata


def plot_publication_map(
    column: np.ndarray,
    edges_arcsec: np.ndarray,
    output_png: Path,
    output_pdf: Path,
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
        }
    )

    positive = column[column > 0.0]
    # Fixed physical limits reproduce the visual hierarchy of Figure 7:
    # ordinary lobe columns remain purple while only limb-brightened columns
    # reach the fire-orange end of the scale.
    vmin = 3.0e-3
    vmax = 1.2e-1

    # Keep the paper's magma color language but trim its pale-yellow endpoint.
    # This retains a luminous orange rim without making the panel dominantly
    # orange/yellow or pushing the lobe interiors into pink.
    magma = mpl.colormaps["magma"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "paper_magma_fireglow", magma(np.linspace(0.0, 0.94, 512)), N=512
    )
    cmap.set_bad("white")
    masked = np.ma.masked_where(column <= 0.0, column)

    fig = plt.figure(figsize=(4.55, 7.15), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=(1.0, 0.028), hspace=0.045)
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[1, 0])

    mesh = ax.imshow(
        masked,
        origin="lower",
        extent=(
            edges_arcsec[0],
            edges_arcsec[-1],
            edges_arcsec[0],
            edges_arcsec[-1],
        ),
        cmap=cmap,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        interpolation="bilinear",
        interpolation_stage="rgba",
        rasterized=True,
    )

    centers = 0.5 * (edges_arcsec[:-1] + edges_arcsec[1:])
    occupied_rows, occupied_columns = np.nonzero(column > 0.0)
    x_limit = max(abs(centers[occupied_columns])) + 0.35
    y_limit = max(abs(centers[occupied_rows])) + 0.35

    # The stellar position is useful geometrically, but it is deliberately
    # understated so it does not compete with the measured quantity.
    ax.scatter(
        [0.0],
        [0.0],
        marker="+",
        s=34,
        linewidths=0.9,
        color="white",
        zorder=10,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_title(
        "Homunculus total column per unit mass",
        fontsize=11.0,
        fontweight="normal",
        pad=7.0,
    )
    ax.set_xlabel("Transverse offset (arcsec)")
    ax.set_ylabel("Projected polar-axis offset (arcsec)")
    ax.minorticks_on()

    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    colorbar.set_label(
        r"$\Sigma_{\rm LOS}/M_{\rm Hom}$ "
        r"(g cm$^{-2}\,M_\odot^{-1}$)",
        labelpad=3,
    )
    colorbar.ax.tick_params(which="both", direction="out", top=False)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=450, facecolor="white")
    fig.savefig(output_pdf, facecolor="white")
    plt.close(fig)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path, help="Smoothed profiles CSV")
    parser.add_argument("output_directory", type=Path, help="Output directory")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    latitude, velocity, mass_per_sr = read_profiles(arguments.profiles)
    column, edges, metadata = build_projected_column(
        latitude, velocity, mass_per_sr
    )

    output_directory = arguments.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    stem = "homunculus_column_per_unit_mass_fireglow"
    np.savez_compressed(
        output_directory / f"{stem}.npz",
        column_g_cm2_per_msun=column,
        edges_arcsec=edges,
    )
    (output_directory / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    plot_publication_map(
        column,
        edges,
        output_directory / f"{stem}.png",
        output_directory / f"{stem}.pdf",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
