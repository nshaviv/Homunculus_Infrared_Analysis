"""Propagate paired shared-composition draws to ballistic kinetic energies."""

import json

import matplotlib.pyplot as plt
import numpy as np

from fit_two_phase_mcmc import split_rhat
from homunculus_shell import MSUN, YEAR, SmithShell
from model_homunculus import INCLINATION, PROFILES
from show_shared_dust_mass_posterior import STEM as MASS_POSTERIOR
from solve_slab import AU, DISTANCE_PC


OUTPUT = MASS_POSTERIOR.with_name("shared_dust_kinetic_energy")
TORUS_AGE_YR = 184.
QUANTILES = [.025, .16, .5, .84, .975]


def energies(masses, torus_mass, torus_area):
    shell = SmithShell(PROFILES)
    latitude = np.linspace(0, np.pi/2, 4097)
    weights = shell.mass(latitude)*np.cos(latitude)
    v_rms_sq = np.trapezoid(weights*shell.velocity(latitude)**2, latitude)/np.trapezoid(weights, latitude)
    radius_au = DISTANCE_PC*np.sqrt(torus_area/(np.pi*np.cos(INCLINATION)))
    v_torus = radius_au*AU/(TORUS_AGE_YR*YEAR)
    lobes = .5*MSUN*masses.sum(axis=-1)*v_rms_sq
    torus = .5*MSUN*torus_mass*v_torus**2
    return lobes, torus, radius_au, v_torus, np.sqrt(v_rms_sq)


def plot(components, intervals):
    labels = ("Bipolar lobes", "Equatorial torus", "Lobes + torus")
    colors = ("#235d84", "#984928", "#266f56")
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.35), sharex=True, sharey=True, layout="constrained")
    log_energy = [np.log10(e.ravel()) for e in components]
    bounds = np.array([np.quantile(x, [.001, .999]) for x in log_energy])
    edges = np.linspace(bounds[:, 0].min()-.07, bounds[:, 1].max()+.07, 125)
    peak = 0.
    for i, (ax, x, label, color, quantiles) in enumerate(zip(axes, log_energy, labels, colors, intervals)):
        low, med, high = np.log10(quantiles[1:4])
        ax.axvspan(low, high, color=color, alpha=.17, linewidth=0)
        density = np.histogram(x, bins=edges, density=True)[0]
        ax.stairs(density, edges, lw=1.8, color=color)
        peak = max(peak, density.max())
        ax.axvline(med, color=color, ls="--", lw=1.2)
        ax.text(.95 if i == 1 else .05, .94, label, ha="right" if i == 1 else "left", va="top",
                transform=ax.transAxes, fontsize=10.5)
        ax.set(xlim=tuple(edges[[0, -1]]), xlabel=r"$\log_{10}(E_{\mathrm{kin}}/\mathrm{erg})$")
        ax.set_axisbelow(True)
        ax.grid(alpha=.21)
    axes[0].set(ylim=(0., peak*1.12), ylabel="Posterior density per dex")
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix), dpi=220)
    plt.close(fig)


def main():
    with np.load(MASS_POSTERIOR.with_suffix(".npz")) as data:
        masses = data["masses_Msun"]
        torus_mass, area = data["torus_mass_Msun"], data["torus_area_arcsec2"]
    if masses.shape[:-1] != torus_mass.shape or torus_mass.shape != area.shape:
        raise ValueError("The lobe and torus samples must be paired")
    lobes, torus, radius, speed, v_rms = energies(masses, torus_mass, area)
    total = lobes+torus

    def interval(values):
        return np.quantile(values, QUANTILES).tolist()

    inputs = dict(
        distance_pc=DISTANCE_PC, inclination_deg=np.rad2deg(INCLINATION),
        torus_age_yr=TORUS_AGE_YR, lobe_rms_velocity_km_s=v_rms/1e5, paired_draws=lobes.size,
        torus_radius_AU=interval(radius), torus_rim_velocity_km_s=interval(speed/1e5),
    )
    summary = dict(
        quantiles=QUANTILES, assumptions=inputs,
        energy_erg=dict(lobes=interval(lobes), torus_ring=interval(torus), combined_ring=interval(total),
                        torus_uniform_disk=interval(.5*torus), combined_uniform_disk=interval(lobes+.5*torus)),
        ring_energy_fraction=interval(torus/total),
        pearson_r_lobe_torus=float(np.corrcoef(lobes.ravel(), torus.ravel())[0, 1]),
        ensemble_mean_rank_split_rhat={name: split_rhat(samples.mean(axis=2))
                                      for name, samples in zip(("lobes", "torus_ring", "combined_ring"),
                                                              (lobes, torus, total))},
    )
    OUTPUT.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    intervals = [summary["energy_erg"][key] for key in ("lobes", "torus_ring", "combined_ring")]
    plot((lobes, torus, total), intervals)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
