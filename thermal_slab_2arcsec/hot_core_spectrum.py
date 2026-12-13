"""Add a central thermal continuum behind the foreground Homunculus wall."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter
from numpy.polynomial.legendre import leggauss

from compare_homunculus_power_laws import exponent_tag, interpolate
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, trace
from model_homunculus import (
    GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, OBSERVED, PA, PROFILES,
)
from solve_slab import AU, C, DISTANCE_PC, H, K, L_STAR, L_SUN, SIGMA_SB, distribution_opacity, planck, plt


def transmission(shell, area_arcsec2, dust_opacity, mass, order, position=(0., 0., 0.)):
    """Mean disk transmission from an east/north/LOS position in arcsec."""
    q, weight = leggauss(order)
    radius = np.sqrt(area_arcsec2/np.pi*(q+1)/2)
    azimuth = 2*np.pi*(np.arange(4*order)+.5)/(4*order)
    r, phi = np.meshgrid(radius, azimuth)
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius)
    outer_arcsec = shell.radius/(DISTANCE_PC*AU)
    east, north, z = position
    _, column = trace((east+r*np.cos(phi)).ravel()/outer_arcsec,
                      (north+r*np.sin(phi)).ravel()/outer_arcsec,
                      INCLINATION, PA, *shell.geometry, np.ones(1), np.zeros(1),
                      np.zeros((2, 2, 1, 1)), np.array([0., 1.]), 100, 180, z_min=z/outer_arcsec)
    column *= scale*mass/(1+GAS_TO_DUST)
    attenuation = np.exp(-column[:, None]*dust_opacity)
    return (attenuation.reshape(len(azimuth), order, -1)*weight[None, :, None]/2).sum(axis=1).mean(axis=0)


def plot_freefree(output, wave, flux):
    """Plot just the emergent core continuum, without the surrounding dust emission."""
    fig, ax = plt.subplots(figsize=(7.3, 4.1), layout="constrained")
    ax.loglog(wave, flux, color="tab:green", lw=1.8)
    markers = [7., 100., 500.]
    ax.scatter(markers, interpolate(markers, wave, flux), color="tab:green", s=24)
    ax.set(xlim=(wave[0]*.96, wave[-1]*1.04), xlabel="Wavelength (μm)",
           ylabel="Free–free flux density (Jy)", xticks=[5, 7, 10, 20, 50, 100, 200, 500, 1000],
           yticks=[1, 2, 5, 10, 20, 50, 100])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2)
    fig.savefig(output/"freefree_component.png", dpi=200)
    plt.close(fig)
    np.savetxt(output/"freefree_component.csv", np.c_[wave, flux],
               delimiter=",", comments="", header="wavelength_um,transmitted_freefree_Jy")


def freefree_continuum(wave, temperature, blackbody_through_shell, target_500):
    """Return transmitted free–free flux, normalized to a core flux at 500 μm."""
    at_500 = np.searchsorted(wave, 500.)
    fractional_ff = np.clip(target_500/blackbody_through_shell[at_500], 0., 1.-1e-12)
    tau500 = -np.log1p(-fractional_ff)
    x = H*C*1e4/(wave*K*temperature)
    shape = (wave/500.)**3*np.expm1(-x)/np.expm1(-x[at_500])
    return -np.expm1(-tau500*shape)*blackbody_through_shell, tau500


def plot_freefree_temperatures(output, wave, transmission_curve, area, target_500, temperatures):
    fig, ax = plt.subplots(figsize=(7.3, 4.1), layout="constrained")
    cols = [wave]
    headers = ["wavelength_um"]
    for temperature in temperatures:
        blackbody = area*INTENSITY_TO_JY_ARCSEC2*planck(C*1e4/wave, temperature)
        flux, _ = freefree_continuum(wave, temperature, blackbody*transmission_curve, target_500)
        line, = ax.loglog(wave, flux, lw=1.7, label=f"{temperature:g} K")
        ax.scatter([7, 500], interpolate([7, 500], wave, flux), color=line.get_color(), s=18)
        headers.append(f"freefree_{temperature:g}K_Jy")
        cols.append(flux)
    ax.axvline(500, color=".55", ls=":", lw=.8)
    ax.set(xlim=(wave[0]*.96, wave[-1]*1.04), xlabel="Wavelength (μm)",
           ylabel="Free–free flux density (Jy)", xticks=[5, 7, 10, 20, 50, 100, 200, 500, 1000],
           yticks=[.5, 1, 2, 5, 10, 20, 50, 100])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(output/"freefree_800K_comparison.png", dpi=200)
    plt.close(fig)
    np.savetxt(output/"freefree_800K_comparison.csv", np.column_stack(cols),
               delimiter=",", comments="", header=",".join(headers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("long_wavelength", type=Path)
    parser.add_argument("--temperature", type=float, default=1000.)
    parser.add_argument("--area", type=float, default=1.)
    parser.add_argument("--mass", type=float, default=8.)
    parser.add_argument("--p", type=float, default=3.)
    args = parser.parse_args()
    if min(args.temperature, args.area, args.mass) <= 0:
        parser.error("Temperature, projected area, and mass must be positive.")
    output = args.long_wavelength/"hot_core"
    output.mkdir(exist_ok=True)
    table = np.genfromtxt(args.long_wavelength/"spectra_to_1mm.csv", names=True, delimiter=",")
    morris = np.genfromtxt(args.long_wavelength/"morris2017_figure7_continuum.csv", names=True,
                           delimiter=",", dtype=None, encoding="utf-8")
    iso = np.loadtxt(OBSERVED, delimiter=",", skiprows=1)
    iso = iso[np.argsort(iso[:, 0])]
    iso[:, 1] *= 1e23
    wave = np.unique(np.r_[table["wavelength_um"], 7., 10.3, 18., 100., 500.])
    shell_flux = interpolate(wave, table["wavelength_um"],
                             table[f"M{args.mass:g}_{exponent_tag(args.p)}_whole_Jy"])
    _, _, component_a, s = distribution_opacity(wave, args.p, 12)
    dust_opacity = component_a.sum(axis=0) + s
    shell = SmithShell(PROFILES)
    trans = transmission(shell, args.area, dust_opacity, args.mass, 16)
    refined_trans = transmission(shell, args.area, dust_opacity, args.mass, 28)
    np.testing.assert_allclose(trans, refined_trans, rtol=.003)

    nu = C*1e4/wave
    black = args.area * INTENSITY_TO_JY_ARCSEC2 * planck(nu, args.temperature)
    core = black * refined_trans
    i7, i500 = np.searchsorted(wave, [7., 500.])
    observed7 = interpolate(7., *iso.T)
    observed500 = interpolate(500., morris["wavelength_um"], morris["continuum_jy"])
    grey = np.clip((observed7-shell_flux[i7])/core[i7], 0., 1.)
    thick_total = shell_flux + core
    grey_total = shell_flux + grey*core
    freefree, tau500 = freefree_continuum(wave, args.temperature, core, observed500-shell_flux[i500])
    ff_total = shell_flux + freefree
    plot_freefree(output, wave, freefree)

    fig, (flux, transmission_ax) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True,
                                               height_ratios=[2.9, 1], layout="constrained")
    flux.loglog(wave, shell_flux, color=".35", lw=1.5, ls="--", label="Dust shell alone")
    flux.loglog(wave, thick_total, color="tab:red", lw=1.45, label="Optically thick 1 arcsec² core"
                if args.area == 1 else f"Optically thick {args.area:g} arcsec² core")
    flux.loglog(wave, grey_total, color="tab:blue", lw=1.55, label="Gray core scaled at 7 μm")
    flux.loglog(wave, ff_total, color="tab:green", lw=1.55, label="Free–free core scaled at 500 μm")
    flux.scatter(*iso.T, s=8, facecolors="white", edgecolors=".3", linewidth=.55, label="Legacy ISO")
    herschel = morris["trace"] != "LWS"
    flux.scatter(morris["wavelength_um"][herschel], morris["continuum_jy"][herschel], s=8, c="black",
                 label="Morris Herschel/SPIRE")
    flux.set(ylabel="Total flux density (Jy)", xlim=(4.8, 1000))
    flux.legend(frameon=False, loc="lower left", fontsize=8)
    transmission_ax.semilogx(wave, refined_trans, color=".25")
    transmission_ax.set(xlabel="Wavelength (μm)", ylabel="Foreground\ntransmission", ylim=(0., 1.05))
    for ax in (flux, transmission_ax):
        for center in (7, 500):
            ax.axvline(center, color=".65", ls=":", lw=.7)
        ax.grid(alpha=.18)
    fig.savefig(output/"hot_core_spectrum.png", dpi=200)
    plt.close(fig)

    np.savetxt(output/"hot_core_spectrum.csv",
               np.c_[wave, refined_trans, shell_flux, black, thick_total, grey_total, ff_total],
               delimiter=",", comments="", header=(
                   "wavelength_um,foreground_transmission,shell_jy,unattenuated_blackbody_core_jy,"
                   "thick_core_plus_shell_jy,grey_scaled_at_7um_plus_shell_jy,"
                   "freefree_scaled_at_500um_plus_shell_jy"))
    luminosity = 4*args.area*(DISTANCE_PC*AU)**2*SIGMA_SB*args.temperature**4
    report_waves = np.array([4.8, 7., 10.3, 18., 100., 500., 1000.])
    rows = np.searchsorted(wave, report_waves)
    (output/"summary.json").write_text(json.dumps({
        "temperature_K": args.temperature, "projected_area_arcsec2": args.area, "shell_mass_msun": args.mass,
        "size_power": args.p, "stellar_luminosity_lsun": L_STAR/L_SUN,
        "unattenuated_blackbody_isotropic_equivalent_lsun": luminosity/L_SUN,
        "grey_emissivity_scaled_to_7um": float(grey), "freefree_tau500_scaled_to_observed": float(tau500),
        "max_foreground_transmission_refinement_fraction": float(np.max(abs(refined_trans/trans-1))),
        "rows_wavelength_um": report_waves.tolist(),
        "foreground_transmission": refined_trans[rows].tolist(),
        "model_shell_jy": shell_flux[rows].tolist(), "thick_total_jy": thick_total[rows].tolist(),
        "grey_total_jy": grey_total[rows].tolist(), "freefree_total_jy": ff_total[rows].tolist(),
        "observed_7_500_jy": [float(observed7), float(observed500)],
    }, indent=2)+"\n")


if __name__ == "__main__":
    main()
