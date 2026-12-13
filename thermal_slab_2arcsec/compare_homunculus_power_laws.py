"""Compare the whole-nebula and registered aperture SEDs for each stored mass."""

import argparse
import json
from pathlib import Path

import numpy as np

from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT, SMITH_DATA, SMITH_REGION_FILES, extract
from homunculus_shell import SmithShell
from model_homunculus import OBSERVED, PROFILES
from solve_slab import plt

EXPONENT_COLORS = {1.5: "tab:purple", 2.: "tab:red", 2.5: "tab:blue",
                   3.: "tab:orange", 3.5: "tab:green"}


def exponent_tag(exponent):
    return f"p{exponent:g}".replace(".", "p")


def interpolate(wave, table_wave, table_flux):
    return np.exp(np.interp(np.log(wave), np.log(table_wave), np.log(table_flux)))


def save_comparison(directory, total, wave, curves, exponents, observations, limits):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.5), layout="constrained", sharex=True)
    handles = []
    for j, ax in enumerate(axes):
        for i, (style, label) in enumerate((("--", "Small only"), (":", "Half at 1 μm"))):
            line, = ax.loglog(wave, curves[i, j], color=str(.2+.25*i), ls=style, label=label)
            if j == 0:
                handles.append(line)
        for values, p in zip(curves[2:], exponents):
            line, = ax.loglog(wave, values[j], color=EXPONENT_COLORS.get(p), label=f"$p={p:g}$")
            if j == 0:
                handles.append(line)
        points = ax.scatter(*observations[j].T, edgecolor="black", facecolor="white", s=14,
                            linewidth=.7, label="Observed", zorder=4)
        if j == 0:
            handles.append(points)
        if j == 1:
            ax.scatter(*AREA1_UPPER_LIMIT, color="black", marker="v", s=17, zorder=4)
        ax.set(xlim=(4.5, 200), ylim=limits[:, j], xlabel="Wavelength (μm)",
               ylabel="Flux density (Jy)" if not j else "Mean intensity (Jy arcsec⁻²)")
        ax.text(.96, .95, ["Whole nebula", "Area 1", "Area 2"][j],
                ha="right", va="top", transform=ax.transAxes)
        ax.grid(alpha=.2)
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
               title=f"{total:g} $M_\\odot$")
    fig.savefig(directory/"grain_power_law_comparison.png", dpi=190)
    plt.close(fig)
    headers, columns = ["wavelength_um"], [wave]
    labels = ["small", "half_1um", *(exponent_tag(p) for p in exponents)]
    for label, values in zip(labels, curves):
        for name, values_in_aperture in zip(("nominal_iso_Jy", "area1_Jy_arcsec2", "area2_Jy_arcsec2"), values):
            headers.append(f"{label}_{name}")
            columns.append(values_in_aperture)
    np.savetxt(directory/"grain_power_law_comparison.csv", np.column_stack(columns), delimiter=",",
               header=",".join(headers), comments="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference-root", type=Path, help="workspace directory containing the previous runs")
    parser.add_argument("--exponents", type=float, nargs="+", default=[2.5, 3., 3.5])
    parser.add_argument("--output", type=Path, help="plot and table output directory")
    args = parser.parse_args()
    root = args.directory
    output = args.output or root
    output.mkdir(parents=True, exist_ok=True)
    reference = args.reference_root or root.parent
    shell = SmithShell(PROFILES)
    areas = abs(np.linalg.det(APERTURES[:, [1, 3]] - APERTURES[:, :1]))
    folders = [root/exponent_tag(p) for p in args.exponents]
    metadata = [json.loads((folder/"summary.json").read_text()) for folder in folders]
    exponents = [info["grain_number_power_index"] for info in metadata]
    if exponents != args.exponents:
        raise ValueError("The saved grain exponents do not match the requested run directories.")
    masses = metadata[0]["masses_msun"]
    if any(info["masses_msun"] != masses for info in metadata[1:]):
        raise ValueError("All distributions must have the same masses in the same order.")
    regional_baseline = np.genfromtxt(reference/"homunculus_region_spectra/smith_region_spectra.csv",
                                     names=True, delimiter=",")
    observed = np.loadtxt(OBSERVED, delimiter=",", skiprows=1)
    observed[:, 1] *= 1e23
    observations = [observed, *(np.loadtxt(SMITH_DATA/name, delimiter=",") for name in SMITH_REGION_FILES)]
    wave = np.loadtxt(folders[0]/"integrated_ir_spectrum.csv", delimiter=",", skiprows=1)[:, 0]
    cases, qa = [], []
    for kind, name in (("small", "small_grains"), ("mixed", "mixed_grains")):
        folder = reference/f"homunculus_{name}"
        old = np.genfromtxt(folder/"integrated_ir_spectrum.csv", names=True, delimiter=",")
        ordered = []
        for total in masses:
            label = f"{total:g}Msun_Jy"
            full = interpolate(wave, old["wavelength_um"], old[f"nominal_{label}"])
            local = [interpolate(wave, regional_baseline["wavelength_um"],
                                 regional_baseline[f"{kind}_area{i+1}_{label}"])/areas[i] for i in range(2)]
            ordered.append(np.stack([full, *local]))
        cases.append(np.stack(ordered))
    for folder, info in zip(folders, metadata):
        full = np.loadtxt(folder/"integrated_ir_spectrum.csv", delimiter=",", skiprows=1)
        np.testing.assert_array_equal(full[:, 0], wave)
        region_masses, region, checks = extract(folder, shell, wave, 30)
        np.testing.assert_array_equal(region_masses, masses)
        cases.append(np.concatenate([full[:, 1:1+len(masses)].T[:, None, :],
                                     (region/areas[:, None, None]).transpose(2, 0, 1)], axis=1))
        qa.append({"p": info["grain_number_power_index"], **checks})

    curves = np.stack(cases)
    low = np.minimum(curves.min(axis=(0, 1, 3)), [d[:, 1].min() for d in observations])
    high = np.maximum(curves.max(axis=(0, 1, 3)), [d[:, 1].max() for d in observations])
    limits = np.stack([low/1.35, high*1.35])
    for i, total in enumerate(masses):
        directory = output if len(masses) == 1 else output/f"{total:g}Msun"
        directory.mkdir(exist_ok=True)
        save_comparison(directory, total, wave, curves[:, i], exponents, observations, limits)
    (output/"aperture_checks.json").write_text(json.dumps(qa, indent=2)+"\n")


if __name__ == "__main__":
    main()
