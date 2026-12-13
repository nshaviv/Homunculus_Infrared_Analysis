"""Area 1 diagnostic: replace part of the aperture with an exposed warm face."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT, SMITH_DATA, SMITH_REGION_FILES
from homunculus_shell import MSUN
from model_homunculus import GAS_TO_DUST, INTENSITY_TO_JY_ARCSEC2
from solve_slab import AU, C, DISTANCE_PC, planck, plt
from test_veined_wall import HERE, MCMC, optical_curves


# Smith et al. 2002, Table 1; approximations to the full MIRAC3 response curves.
MIRAC = np.array([[4.8,.77], [8.8,.88], [10.3,1.03], [12.5,1.16], [18.,1.80], [24.5,1.91]])


def baseline_interpolation(wave, baseline):
    grid = baseline["wavelength_um"]
    flux = baseline["area1_Jy_arcsec2_q50"]
    value = np.interp(np.log(wave), np.log(grid), np.log(flux))
    lo = wave < grid[0]
    pivot = np.searchsorted(grid, 5.2)
    slope = np.log(flux[pivot]/flux[0])/np.log(grid[pivot]/grid[0])
    value[lo] = np.log(flux[0])+slope*np.log(wave[lo]/grid[0])
    return np.exp(value)


def model(wave, old, opacity, screen, parameters):
    covering, temperature, tau_warm = parameters[:3]
    tau_screen = parameters[3] if len(parameters) == 4 else 0.
    nu = C*1e4/wave
    hot_depth = tau_warm*opacity
    screen_depth = tau_screen*screen
    emergent = (planck(nu, temperature)*(-np.expm1(-hot_depth))*np.exp(-screen_depth)
                +planck(nu, 140.)*(-np.expm1(-screen_depth)))
    return (1-covering)*old+covering*emergent*INTENSITY_TO_JY_ARCSEC2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=HERE/"veined_wall_test", nargs="?")
    args = parser.parse_args()
    baseline = np.genfromtxt(MCMC/"posterior_spectra.csv", delimiter=",", names=True)
    prior = json.loads((MCMC/"fixed_ridge_summary.json").read_text())["map"]
    x, weights = np.polynomial.legendre.leggauss(16)
    bands = MIRAC[:,0,None] + .5*MIRAC[:,1,None]*x
    quadrature = weights/bands
    quadrature /= quadrature.sum(axis=1)[:,None]
    wave = bands.ravel()
    dense = np.linspace(4.4, 26., 460)
    material = optical_curves(np.r_[wave, dense, 10.3], args.output, prior)
    opacity10 = {name: curve[-1] for name, curve in material.items()}
    material = {name: curve[:-1]/curve[-1] for name, curve in material.items()}
    old = baseline_interpolation(np.r_[wave, dense], baseline)
    results = {}
    obs = np.loadtxt(SMITH_DATA/SMITH_REGION_FILES[0], delimiter=",")
    screen = material["Reference dust"]
    old_band = (old[:len(wave)].reshape(bands.shape)*quadrature).sum(axis=1)
    limit = AREA1_UPPER_LIMIT[1]
    region_area = abs(np.linalg.det(APERTURES[0, [1,3]]-APERTURES[0,0]))

    def errors(phot, use):
        return np.r_[np.log(phot[1:][use]/obs[use,1]), max(0.,np.log(phot[0]/limit))]

    def integrate(phot):
        return (phot[:len(wave)].reshape(bands.shape)*quadrature).sum(axis=1)

    results["baseline"] = {"rms_log": float(np.sqrt(np.mean(errors(old_band, np.arange(len(obs)))[:-1]**2))),
                           "band_predictions": old_band.tolist()}
    spectra = {"Previous posterior median": old[len(wave):]}
    plotted = ("Reference dust", "Olivine glass")
    for name, opacity in material.items():
        for screened in (False, True):
            bounds = [(.01,.95), (175.,340.), (1e-5,.3)]+([(0.,.35)] if screened else [])

            def fit(use):
                def cost(parameters):
                    trial = model(wave, old[:len(wave)], opacity[:len(wave)], screen[:len(wave)], parameters)
                    r = errors(integrate(trial), use)
                    return np.dot(r,r)
                return differential_evolution(cost, bounds, seed=1045, tol=1e-7).x

            all_bands = np.arange(len(obs))
            params = fit(all_bands)
            blind_params = fit(all_bands[all_bands != 1])
            values = model(np.r_[wave, dense], old, opacity, screen, params)
            phot = integrate(values)
            blind = integrate(model(wave, old[:len(wave)], opacity[:len(wave)],
                                    screen[:len(wave)], blind_params))
            config = "screened" if screened else "open"
            column = params[2]/opacity10[name]
            mass = (1+GAS_TO_DUST)*params[0]*region_area*(DISTANCE_PC*AU)**2*column/MSUN
            results[f"{name}: {config}"] = {
                "covering_fraction_in_aperture": float(params[0]), "warm_temperature_K": float(params[1]),
                "warm_tau10p3": float(params[2]), "foreground_tau10p3": float(params[3]) if screened else 0.,
                "warm_gas_plus_dust_mass_Msun": float(mass), "band_predictions": phot.tolist(),
                "rms_log": float(np.sqrt(np.mean(errors(phot, all_bands)[:-1]**2))),
                "blind_10p3_Jy_arcsec2": float(blind[2]),
                "logarithmic_peak_contrast": float(phot[2]/np.exp(np.interp(
                    np.log(10.3), np.log([8.8,12.5]), np.log(phot[[1,3]])))),
            }
            if name in plotted and not screened:
                spectra[name] = values[len(wave):]
    old_total = np.interp(dense, baseline["wavelength_um"], baseline["whole_Jy_q50"])
    added = region_area*(spectra["Olivine glass"]-spectra["Previous posterior median"])
    within_observed = dense >= MIRAC[0,0]
    results["whole_nebula_local_replacement"] = {
        "wavelength_range_um": [float(dense[within_observed][0]), float(dense[-1])],
        "maximum_fractional_change": float(np.max(np.abs(added[within_observed]/old_total[within_observed]))),
        "flux_change_7_10p3_18_24p5_Jy": np.interp([7.,10.3,18.,24.5], dense, added).tolist(),
    }
    (args.output/"exposed_face_summary.json").write_text(json.dumps(results, indent=2)+"\n")
    np.savetxt(args.output/"exposed_face_spectra.csv", np.column_stack([dense, *spectra.values()]),
               delimiter=",", comments="", header="wavelength_um,baseline_Jy_arcsec2,"
               "reference_open_Jy_arcsec2,olivine_open_Jy_arcsec2")
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    for (name, values), color, style in zip(spectra.items(), (".35", "#276e93", "#a24f25"), (":", "--", "-")):
        ax.semilogy(dense, values, color=color, ls=style, lw=1.8,
                    label=f"Exposed face: {name.lower()}" if name in plotted else name)
    ax.scatter(*obs.T, edgecolor=".1", facecolor="white", s=34, zorder=5, label="Smith et al. 2003")
    ax.scatter(*AREA1_UPPER_LIMIT, color=".1", marker="v", s=33, zorder=5, label="4.8 μm upper limit")
    for label, color in zip(plotted, ("#276e93", "#a24f25")):
        values = results[f"{label}: open"]["band_predictions"]
        ax.scatter(MIRAC[1:,0], values[1:], color=color, marker="+", s=36, zorder=4)
    ax.set(xlim=(4.4,26.), ylim=(.22,850), xlabel="Wavelength (μm)", ylabel="Mean intensity (Jy arcsec⁻²)")
    ax.set_axisbelow(True)
    ax.grid(alpha=.19)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(args.output/f"exposed_face_spectra.{suffix}", dpi=220)


if __name__ == "__main__":
    main()
