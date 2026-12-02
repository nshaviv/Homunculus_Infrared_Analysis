"""Solve the 2 arcsec small-grain slab across five normal 40 μm depths."""

import json

import numpy as np
from matplotlib.ticker import FixedLocator, ScalarFormatter

from solve_slab import HERE, SAMPLE_WAVE, Slab, compare, opacity, plt

DEPTHS = (0.5, 1, 2, 5, 10)
SPECTRAL_MARKERS = (5, 7, 8, 9.7, 13, 18, 24, 40, 100, 200, 500)
CHANNELS = ("thermal_inner", "thermal_outer", "reflected_starlight",
            "scattered_starlight_outer", "direct_starlight_outer")


def opacity_grid(points):
    wave = np.unique(np.r_[np.geomspace(0.06, 1000, points), SAMPLE_WAVE, SPECTRAL_MARKERS])[::-1]
    absorption, scattering, _ = opacity(wave, 0.10, 0.20)
    return wave, absorption, scattering


def sweep(grid, cells, distance=2, depths=DEPTHS, warm_cases=None):
    wave, absorption, scattering = grid
    k40 = absorption[wave == 40].item()
    initial = None
    cases = {}
    for tau40 in depths:
        model = Slab(wave, absorption, scattering, tau40 / k40, cells, depth_grade=3,
                     separation_arcsec=distance)
        if warm_cases is not None and tau40 in warm_cases:
            source, state = warm_cases[tau40]
            initial = np.interp(model.centers / model.column, source.centers / source.column,
                                state["temperature"])
        state = model.solve(initial_temperature=initial, newton=True)
        initial = state["temperature"]
        cases[tau40] = (model, state)
    return cases


def main():
    coarse = sweep(opacity_grid(620), 240)
    fine = sweep(opacity_grid(1240), 480)
    summary = {
        "distance_arcsec": 2, "grain_radius_um": [0.10, 0.20],
        "definition_of_tau40": "normal absorption optical depth",
        "coarse_and_fine_wavelength_points_depth_cells": [[620, 240], [1240, 480]],
        "cases": {},
    }
    spectra = []
    profiles = []
    fig, ax = plt.subplot_mosaic(
        [["profile", "skin"], ["spectrum", "spectrum"]],
        figsize=(9.6, 8.0), height_ratios=[1, 1.1], layout="constrained",
    )
    for tau40, color in zip(DEPTHS, plt.get_cmap("viridis")(np.linspace(0.08, 0.84, len(DEPTHS)))):
        slab, result = fine[tau40]
        coarse_slab, coarse_result = coarse[tau40]
        wave = slab.wave
        temperature = result["temperature"]
        fractional_depth = slab.centers / slab.column
        outer = result["thermal_outer"]
        inner = result["thermal_inner"]
        idx97 = np.flatnonzero(wave == 9.7).item()
        idx40 = np.flatnonzero(wave == 40).item()
        w_peak = wave[np.argmax(slab.nu * outer)]
        fractions = result["power"] / result["incident"]
        summary["cases"][str(tau40)] = {
            "sigma_dust_g_cm2": slab.column,
            "extinction_tau40": float(slab.dtau[:, idx40].sum()),
            "absorption_tau9p7": float(slab.column * slab.ka[idx97]),
            "temperature_inner_mid_outer_K": [float(temperature[0]),
                float(np.interp(0.5, fractional_depth, temperature)), float(temperature[-1])],
            "outer_thermal_peak_nuFnu_um": float(w_peak),
            "fraction_incident_power": dict(zip(CHANNELS, map(float, fractions))),
            "outer_thermal_nuFnu_erg_s_cm2": {
                str(w): float((slab.nu * outer)[wave == w].item()) for w in SPECTRAL_MARKERS
            },
            "relative_bolometric_residual": result["closure"],
            "max_local_radiative_equilibrium_residual": result["local_equilibrium_error"],
            "newton_iterations": result["iterations"],
            "coarse_to_fine": compare(coarse_slab, slab, coarse_result, result),
        }
        spectra.append(np.column_stack([
            np.full(len(wave), tau40), wave, slab.nu, inner, outer,
            result["stellar_reflected"], result["stellar_scattered_outer"], slab.beam_out,
        ])[::-1])
        profiles.append(np.column_stack([
            np.full(len(slab.centers), tau40), fractional_depth, slab.centers,
            tau40 * fractional_depth, temperature, result["stellar_heating"], result["thermal_heating"],
        ]))
        ax["profile"].plot(fractional_depth, temperature, color=color, lw=1.8, label=f"{tau40:g}")
        ax["skin"].semilogx(tau40 * fractional_depth, temperature, color=color, lw=1.8)
        ax["spectrum"].loglog(wave, slab.nu * outer, color=color, lw=1.8)

    ax["profile"].set(xlim=(0, 1), xlabel=r"Dust column from illuminated face, $m/\Sigma$")
    ax["profile"].set_ylabel("Dust temperature (K)")
    ax["profile"].legend(title=r"$\tau_{\rm abs}(40\,\mu{\rm m})$", loc="upper right", frameon=False)
    ax["skin"].set(xlim=(2e-7, 0.25), xlabel=r"Normal 40 μm absorption depth from illuminated face")
    ax["skin"].set_ylabel("Dust temperature (K)")
    ax["spectrum"].set(xlim=(4.5, 500), ylim=(5e-3, 1e5), xlabel="Wavelength (μm)",
                      ylabel=r"Outer thermal $\nu F_\nu$ (erg s$^{-1}$ cm$^{-2}$)")
    ax["spectrum"].xaxis.set_major_locator(FixedLocator([5, 7, 10, 18, 30, 40, 60, 100, 200, 500]))
    ax["spectrum"].xaxis.set_major_formatter(ScalarFormatter())
    for wavelength in (9.7, 40):
        ax["spectrum"].axvline(wavelength, ls=":", color="0.57", lw=0.9, zorder=0)
    for panel in ax.values():
        panel.set_axisbelow(True)
        panel.grid(alpha=0.22)
    fig.savefig(HERE / "small_grain_column_sweep.png", dpi=180)
    np.savetxt(
        HERE / "small_grain_column_profiles.csv", np.vstack(profiles), delimiter=",", comments="",
        header=("tau40_abs,m_over_sigma,m_g_dust_cm2,tau40_abs_from_inner,temperature_K,"
                "stellar_heating_erg_s_g_dust,thermal_reabsorption_erg_s_g_dust"),
    )
    np.savetxt(
        HERE / "small_grain_column_spectra.csv", np.vstack(spectra), delimiter=",", comments="",
        header=("tau40_abs,wavelength_um,frequency_Hz,thermal_inner_Fnu,thermal_outer_Fnu,"
                "stellar_reflected_Fnu,stellar_scattered_outer_Fnu,stellar_direct_outer_Fnu"),
    )
    (HERE / "small_grain_column_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
