#!/usr/bin/env python3
"""Build the lightweight browser assets used by the Homunculus LOS GUI."""

from __future__ import annotations

import base64
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


SOURCE_CENTER = np.array([350.0, 350.0])
MODEL_CENTER = np.array([327.3333333333333, 306.6666666666667])
REGISTRATION_SCALE = 0.7422857142857143
REGISTRATION_ANGLE_DEG = -54.5
MAP_HALF_WIDTH_CM = 3.540156843069356e17
MSUN_G = 1.98847e33

APERTURES = {
    "1": (0.19, 0.58, 0.25, 0.65),
    "2": (0.20, 0.33, 0.30, 0.44),
}


def aperture_polygon(bounds: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    points = np.array(
        [
            [700 * x0, 700 * (1 - y0)],
            [700 * x1, 700 * (1 - y0)],
            [700 * x1, 700 * (1 - y1)],
            [700 * x0, 700 * (1 - y1)],
        ]
    )
    angle = np.deg2rad(REGISTRATION_ANGLE_DEG)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return (
        (points - SOURCE_CENTER) @ rotation.T * REGISTRATION_SCALE + MODEL_CENTER
    )


def points_in_polygon(x: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    inside = np.zeros_like(x, dtype=bool)
    previous = len(polygon) - 1
    for current in range(len(polygon)):
        xi, yi = polygon[current]
        xj, yj = polygon[previous]
        crosses = (yi > y) != (yj > y)
        intersection_x = (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi
        inside ^= crosses & (x < intersection_x)
        previous = current
    return inside


def make_contour_overlay(source_image: Path, destination: Path) -> None:
    image = np.asarray(Image.open(source_image).convert("RGB"))
    gray = np.mean(image, axis=2)
    y, x = np.indices(gray.shape)
    candidate = (
        (gray < 245)
        & (x > 30)
        & (x < 655)
        & (y > 35)
        & (y < 625)
    )
    labels, _ = ndimage.label(candidate)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    nebula = labels == counts.argmax()

    rgba = np.zeros((*gray.shape, 4), dtype=np.uint8)
    rgba[..., :3] = 25
    darkness = np.clip((250 - gray) * 2.8, 0, 210)
    rgba[..., 3] = np.where(nebula, darkness, 0).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(destination, optimize=True)


def make_grid_script(grid: np.ndarray, destination: Path) -> None:
    positive = grid > 0
    logs = np.log10(grid[positive])
    log_min = float(logs.min())
    log_max = float(logs.max())
    display_log_low, display_log_high = np.log10(
        np.quantile(grid[positive], [0.02, 0.995])
    )
    codes = np.zeros(grid.shape, dtype="<u2")
    codes[positive] = 1 + np.rint(
        (np.log10(grid[positive]) - log_min) / (log_max - log_min) * 65534
    ).astype(np.uint16)
    encoded = base64.b64encode(codes.tobytes(order="C")).decode("ascii")
    destination.write_text(
        "window.HOMUNCULUS_DATA = Object.freeze({\n"
        f"  width: {grid.shape[1]},\n"
        f"  height: {grid.shape[0]},\n"
        f"  logMin: {log_min:.15g},\n"
        f"  logMax: {log_max:.15g},\n"
        f"  displayLogLow: {display_log_low:.15g},\n"
        f"  displayLogHigh: {display_log_high:.15g},\n"
        f"  mapHalfWidthCm: {MAP_HALF_WIDTH_CM:.15g},\n"
        f"  base64: \"{encoded}\"\n"
        "});\n",
        encoding="ascii",
    )


def make_initial_statistics(grid: np.ndarray, destination: Path) -> None:
    y, x = np.indices(grid.shape)
    pixel_area = (2 * MAP_HALF_WIDTH_CM / (grid.shape[0] - 1)) ** 2
    rows = []
    for name, bounds in APERTURES.items():
        polygon = aperture_polygon(bounds)
        mask = points_in_polygon(x + 0.5, y + 0.5, polygon)
        values = grid[mask]
        positive = values[values > 0]
        rows.append(
            {
                "region": name,
                "pixels": values.size,
                "model_coverage_percent": 100 * positive.size / values.size,
                "mean_sigma_los_including_zero_g_cm2": values.mean(),
                "mean_sigma_los_on_shell_g_cm2": positive.mean(),
                "median_sigma_los_on_shell_g_cm2": np.median(positive),
                "p16_sigma_los_on_shell_g_cm2": np.percentile(positive, 16),
                "p84_sigma_los_on_shell_g_cm2": np.percentile(positive, 84),
                "projected_column_integral_msun": values.sum()
                * pixel_area
                / MSUN_G,
            }
        )
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: build_assets.py /path/to/homunculus-IR-smith")
    source = Path(sys.argv[1]).expanduser().resolve()
    project = Path(__file__).resolve().parents[1]
    assets = project / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    grid = np.loadtxt(
        source / "output/finite_duration_column_density_g_cm2.csv",
        delimiter=",",
    )
    shutil.copy2(
        source / "output/finite_duration_column_density.png",
        assets / "finite-duration-column-density.png",
    )
    make_contour_overlay(
        source / "output/smith_2003_fig2d.png",
        assets / "smith-2003-fig2d-contours.png",
    )
    make_grid_script(grid, assets / "column-density-data.js")
    make_initial_statistics(grid, project / "initial-region-statistics.csv")


if __name__ == "__main__":
    main()
