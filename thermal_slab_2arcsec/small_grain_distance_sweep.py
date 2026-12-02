"""Solve the small-grain slab over separations of 0.5–5 arcsec and depths up to 50."""

import json

import numpy as np
from matplotlib.ticker import FixedLocator, ScalarFormatter

from small_grain_column_sweep import CHANNELS, DEPTHS, SPECTRAL_MARKERS, opacity_grid, sweep
from solve_slab import HERE, compare, plt

DISTANCES = (0.5, 1, 2, 3, 4, 5)
EXTENDED_DEPTHS = (*DEPTHS, 20, 50)


def main():
    coarse_grid = opacity_grid(620)
    fine_grid = opacity_grid(1240)
    thick_grid = opacity_grid(850)
    reference = json.loads((HERE / "small_grain_column_summary.json").read_text())
    summary = {
        "stellar_separations_arcsec": DISTANCES, "stellar_separations_AU": [2300 * d for d in DISTANCES],
        "grain_radius_um": [0.1, 0.2], "tau40_definition": "normal absorption optical depth",
        "cases_by_distance_arcsec": {},
    }
    spectra, profiles = [], []
    fig, axes = plt.subplots(4, 3, sharex="row", sharey="row", figsize=(12, 11.2), layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.89, len(EXTENDED_DEPTHS)))
    for index, distance in enumerate(DISTANCES):
        coarse = sweep(coarse_grid, 240, distance)
        fine = sweep(fine_grid, 480, distance)
        coarse.update(sweep(thick_grid, 480, distance, (20, 50), warm_cases={20: fine[10]}))
        fine.update(sweep(thick_grid, 960, distance, (20, 50), warm_cases=coarse))
        case_summary = {}
        summary["cases_by_distance_arcsec"][str(distance)] = case_summary
        row = index // 3 * 2
        column = index % 3
        temperature_ax, spectrum_ax = axes[row:row+2, column]
        for tau40, color in zip(EXTENDED_DEPTHS, colors):
            slab, state = fine[tau40]
            coarse_slab, coarse_state = coarse[tau40]
            t = state["temperature"]
            fractional_depth = slab.centers / slab.column
            thermal_out = state["thermal_outer"]
            thermal_inner = state["thermal_inner"]
            peak = float(slab.wave[np.argmax(slab.nu * thermal_out)])
            fractions = state["power"] / state["incident"]
            temperatures = [float(t[0]), float(np.interp(.5, fractional_depth, t)), float(t[-1])]
            if distance == 2 and tau40 in DEPTHS:
                archived = reference["cases"][str(tau40)]
                np.testing.assert_allclose(temperatures, archived["temperature_inner_mid_outer_K"], rtol=1e-8)
                np.testing.assert_allclose(fractions[1], archived["fraction_incident_power"]["thermal_outer"], rtol=1e-8)
            case_summary[str(tau40)] = {
                "sigma_dust_g_cm2": slab.column,
                "temperature_inner_mid_outer_K": temperatures,
                "outer_thermal_peak_nuFnu_um": peak,
                "incident_flux_erg_s_cm2": state["incident"],
                "fraction_incident_power": dict(zip(CHANNELS, map(float, fractions))),
                "outer_thermal_nuFnu_erg_s_cm2": {
                    str(w): float((slab.nu * thermal_out)[slab.wave == w].item()) for w in SPECTRAL_MARKERS
                },
                "relative_bolometric_residual": state["closure"],
                "maximum_local_equilibrium_residual": state["local_equilibrium_error"],
                "coarse_to_fine": compare(coarse_slab, slab, coarse_state, state),
                "coarse_fine_depth_cells": [len(coarse_slab.dm), len(slab.dm)],
            }
            spectra.append(np.column_stack([
                np.full(len(slab.wave), distance), np.full(len(slab.wave), tau40),
                slab.wave, slab.nu, thermal_inner, thermal_out, state["stellar_reflected"],
                state["stellar_scattered_outer"], slab.beam_out,
            ])[::-1])
            profiles.append(np.column_stack([
                np.full(len(t), distance), np.full(len(t), tau40), fractional_depth,
                slab.centers, tau40 * fractional_depth, t, state["stellar_heating"],
                state["thermal_heating"],
            ]))
            temperature_ax.plot(fractional_depth, t, color=color, label=f"{tau40:g}", lw=1.7)
            spectrum_ax.loglog(slab.wave, slab.nu * thermal_out, color=color, lw=1.7)
        temperature_ax.text(.94, .95, f"{distance}″", transform=temperature_ax.transAxes,
                            ha="right", va="top")
        temperature_ax.set(xlim=(0, 1), ylim=(30, 1020), xlabel=r"Dust column $m/\Sigma$")
        spectrum_ax.set(xlim=(5, 500), ylim=(1e-5, 1.3e6), xlabel="Wavelength (μm)")
        spectrum_ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 40, 100, 200, 500]))
        spectrum_ax.xaxis.set_major_formatter(ScalarFormatter())
        for w in (9.7, 40):
            spectrum_ax.axvline(w, color="0.6", lw=.8, zorder=0, ls=":")
        for panel in (temperature_ax, spectrum_ax):
            panel.set_axisbelow(True)
            panel.grid(alpha=.22)
        print(distance, "arcsec:", [(tau, round(case_summary[str(tau)]["temperature_inner_mid_outer_K"][-1], 1),
                                    round(case_summary[str(tau)]["outer_thermal_peak_nuFnu_um"], 1))
                                   for tau in EXTENDED_DEPTHS], flush=True)
        del coarse, fine
    for row in (0, 2):
        axes[row, 0].set_ylabel("Dust temperature (K)")
        axes[row + 1, 0].set_ylabel(r"Outer thermal $\nu F_\nu$ (erg s$^{-1}$ cm$^{-2}$)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=len(EXTENDED_DEPTHS), frameon=False, title=r"Normal absorption optical depth at 40 μm")
    fig.savefig(HERE / "small_grain_distance_sweep.png", dpi=180)
    np.savetxt(
        HERE / "small_grain_distance_profiles.csv", np.vstack(profiles), delimiter=",", comments="",
        header=("distance_arcsec,tau40_abs,m_over_sigma,m_g_dust_cm2,tau40_abs_from_inner,"
                "temperature_K,stellar_heating_erg_s_g_dust,thermal_reabsorption_erg_s_g_dust"),
    )
    np.savetxt(
        HERE / "small_grain_distance_spectra.csv", np.vstack(spectra), delimiter=",", comments="",
        header=("distance_arcsec,tau40_abs,wavelength_um,frequency_Hz,thermal_inner_Fnu,thermal_outer_Fnu,"
                "stellar_reflected_Fnu,stellar_scattered_outer_Fnu,stellar_direct_outer_Fnu"),
    )
    (HERE / "small_grain_distance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
