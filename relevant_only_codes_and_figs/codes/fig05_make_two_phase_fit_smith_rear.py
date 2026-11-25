#!/usr/bin/env python3
"""Make the calibrated single- and two-phase posterior-predictive figures.

The displayed curves and bands are read directly from the saved predictive
tables.  No MAP vector and no vector of coordinate-wise parameter medians is
evaluated here.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

import sys; sys.path.insert(0, "/Users/maggi/Documents/ChatGPT/eta carinae and the homunculus nebula/publication_code/src")
from project_paths import FIGURE_DIR, RESULTS_ROOT  # good run copy: rear label 46.4 deg (Claude, 2026-11-23)


CGS_TO_JY = 1.0e23


def read_grouped(path: Path, group_column: str) -> dict[str, dict[str, np.ndarray]]:
    groups: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row[group_column], []).append(row)
    output: dict[str, dict[str, np.ndarray]] = {}
    for name, rows in groups.items():
        columns = {
            key: np.asarray([float(row[key]) for row in rows], dtype=float)
            for key in rows[0]
            if key != group_column
        }
        order = np.argsort(columns["wavelength_micron"])
        output[name] = {key: values[order] for key, values in columns.items()}
    return output


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.7,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def finish_axes(axes: np.ndarray) -> None:
    for axis in axes:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(4.0, 32.0)
        axis.set_ylim(1.0e-2, 2.0e3)
        axis.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0)))
        axis.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(3.0, 10.0)))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.yaxis.set_major_locator(LogLocator(base=10.0))
        axis.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0)))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel(r"Wavelength, $\lambda$ [$\mu$m]")
    axes[0].set_ylabel(r"$F_\nu$ [Jy arcsec$^{-2}$]")


def plot_observed(axis, observed, marker: str) -> None:
    axis.plot(
        observed["wavelength_micron"],
        observed["observed_flux_cgs"] * CGS_TO_JY,
        marker=marker,
        linestyle="none",
        markersize=4.6,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.9,
        label="Observed flux",
        zorder=5,
    )


def plot_predictive(axis, predictive) -> None:
    wavelength = predictive["wavelength_micron"]
    axis.fill_between(
        wavelength,
        predictive["flux_q16_cgs"] * CGS_TO_JY,
        predictive["flux_q84_cgs"] * CGS_TO_JY,
        color="0.80",
        linewidth=0,
        label="68% predictive interval",
        zorder=1,
    )
    axis.plot(
        wavelength,
        predictive["flux_median_cgs"] * CGS_TO_JY,
        color="black",
        linewidth=1.35,
        label="Predictive median",
        zorder=3,
    )


def panel_label(axis, letter: str, name: str) -> None:
    axis.text(
        0.045,
        0.945,
        rf"$\mathbf{{({letter})}}$ {name}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
    )


def save_figure(figure, pdf_path: Path, png_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(png_path, dpi=350, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)


def make_single_phase(result_dir: Path, figure_dir: Path) -> tuple[Path, Path]:
    spectra = read_grouped(result_dir / "posterior_predictive_spectra.csv", "area")
    observed = read_grouped(
        result_dir / "posterior_predictive_at_observed_wavelengths.csv", "area"
    )
    configure_style()
    figure, axes = plt.subplots(
        1, 2, figsize=(7.25, 3.35), sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.06},
    )
    for axis, area, letter, marker in zip(
        axes, ("Area 1", "Area 2"), ("a", "b"), ("o", "s")
    ):
        plot_predictive(axis, spectra[area])
        plot_observed(axis, observed[area], marker)
        panel_label(axis, letter, area)
    finish_axes(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles[::-1], labels[::-1], loc="upper center",
        bbox_to_anchor=(0.5, 1.005), ncol=3, handlelength=2.2,
        columnspacing=1.6, borderaxespad=0.0,
    )
    figure.subplots_adjust(top=0.87, bottom=0.16, left=0.10, right=0.99)
    pdf = figure_dir / "single_phase_joint_fit_calibrated_pp_bw.pdf"
    png = figure_dir / "single_phase_joint_fit_calibrated_pp_bw.png"
    save_figure(figure, pdf, png)
    return pdf, png


def make_two_phase(result_dir: Path, figure_dir: Path) -> tuple[Path, Path]:
    spectra = read_grouped(result_dir / "posterior_predictive_spectra.csv", "area")
    observed = read_grouped(
        result_dir / "posterior_predictive_at_observed_wavelengths.csv", "area"
    )
    components = read_grouped(
        result_dir / "posterior_predictive_area2_components.csv", "component"
    )
    configure_style()
    figure, axes = plt.subplots(
        1, 2, figsize=(7.25, 3.35), sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.06},
    )
    for axis, area, letter, marker in zip(
        axes, ("Area 1", "Area 2"), ("a", "b"), ("o", "s")
    ):
        plot_predictive(axis, spectra[area])
        plot_observed(axis, observed[area], marker)
        panel_label(axis, letter, area)
    foreground = components["foreground_80deg"]
    rear = components["attenuated_rear_28p43deg"]
    foreground_line, = axes[1].plot(
        foreground["wavelength_micron"],
        foreground["flux_median_cgs"] * CGS_TO_JY,
        color="0.35", linewidth=1.0, linestyle=(0, (5, 2.5)),
        label=r"$80^\circ$ foreground", zorder=2,
    )
    rear_line, = axes[1].plot(
        rear["wavelength_micron"],
        rear["flux_median_cgs"] * CGS_TO_JY,
        color="0.52", linewidth=1.0, linestyle=(0, (1.2, 2.0)),
        label=r"Attenuated $46.4^\circ$ rear", zorder=2,
    )
    finish_axes(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles[::-1], labels[::-1], loc="upper center",
        bbox_to_anchor=(0.5, 1.005), ncol=3, handlelength=2.2,
        columnspacing=1.6, borderaxespad=0.0,
    )
    axes[1].legend(
        handles=[foreground_line, rear_line], loc="lower right",
        fontsize=7.1, handlelength=2.5,
    )
    figure.subplots_adjust(top=0.87, bottom=0.16, left=0.10, right=0.99)
    pdf = figure_dir / "two_phase_joint_fit_ratio_calibrated_pp_bw.pdf"
    png = figure_dir / "two_phase_joint_fit_ratio_calibrated_pp_bw.png"
    save_figure(figure, pdf, png)
    return pdf, png


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--single-results",
        type=Path,
        default=RESULTS_ROOT / "single_phase_global_calibration_3jy" / "primary",
    )
    parser.add_argument(
        "--two-results",
        type=Path,
        default=(
            RESULTS_ROOT / "two_phase_ratio_global_calibration_3jy" / "exact_lognormal"
        ),
    )
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    outputs = (
        *make_single_phase(args.single_results.resolve(), args.figure_dir.resolve()),
        *make_two_phase(args.two_results.resolve(), args.figure_dir.resolve()),
    )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
