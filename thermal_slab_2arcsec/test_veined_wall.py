"""Test local, ordered warm and cool layers in the registered Smith apertures."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from numba import njit
from scipy.optimize import differential_evolution

from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT, SMITH_DATA, SMITH_REGION_FILES
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, geometry, interpolate, intervals
from model_homunculus import GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, OBSERVED, PA, PROFILES
from model_two_phase_shell import grain_tables, iron_index
from solve_slab import AU, C, DISTANCE_PC, planck, plt


HERE = Path(__file__).resolve().parent
MCMC = HERE/"two_phase_mcmc"
NK = "https://www2.astro.uni-jena.de/Laboratory/OCDB/data/silicate/amorph/"
LAB = {
    "Olivine glass": ("olmg50", 3.71, False),
    "Pyroxene glass": ("pyrmg50", 3.20, False),
    "Mg-rich olivine": ("mg2", 2.77, True),
}
INNER_DEPTH = .75
DUTY = .35
VEINS = 36


@njit
def column_sequences(east, north, v, dv, mass, steps, offsets, veins):
    """Return ordered warm, cool and cool-ridge columns along each ray."""
    result = np.zeros((len(east)*len(offsets), 3, 16))
    sine, cosine = np.sin(INCLINATION), np.cos(INCLINATION)
    sp, cp = np.sin(PA), np.cos(PA)
    for i in range(len(east)):
        projected = sp*east[i]+cp*north[i]
        cross = cp*east[i]-sp*north[i]
        axial_offset = sine*projected
        b2 = east[i]**2+north[i]**2
        spans = intervals(b2, axial_offset, cosine, v, dv, 176)
        for phi, phase in enumerate(offsets):
            row = i*len(offsets)+phi
            layer = 0
            previous = -1
            for left, right in spans:
                dz = (right-left)/steps
                for j in range(steps):
                    z = left+(j+.5)*dz
                    r, _, _, idx, speed = geometry(z, b2, axial_offset, cosine, v)
                    depth = (r/speed*AGE_OUT-AGE_IN)/(AGE_OUT-AGE_IN)
                    cool = int(depth >= INNER_DEPTH)
                    if previous >= 0 and cool != previous:
                        layer += 1
                    previous = cool
                    if layer >= result.shape[-1]:
                        raise ValueError("Too many ordered layers")
                    column = dz*interpolate(mass, idx)/(speed*r*r)
                    result[row, cool, layer] += column
                    if cool:
                        azimuth = np.arctan2(cosine*projected-sine*z, cross)
                        cycle = azimuth*veins/(2*np.pi)+phase
                        if cycle-np.floor(cycle) < DUTY:
                            result[row, 2, layer] += column
    return result


@njit
def photometry(columns, quadrature, warm_opacity, cool_opacity, warm_source, cool_source,
               shell_mass, warm_fraction, contrast):
    """Formal absorption/emission transfer, merging adjacent equal-source cells."""
    result = np.zeros(len(warm_opacity))
    cool_density = shell_mass*(1-warm_fraction)/((1-INNER_DEPTH)*(1-DUTY+DUTY*contrast))
    warm_density = shell_mass*warm_fraction/INNER_DEPTH
    for j in range(len(columns)):
        for w in range(len(warm_opacity)):
            intensity = 0.
            for k in range(columns.shape[-1]):
                if columns[j,0,k] > 0.:
                    depth = columns[j,0,k]*warm_density*warm_opacity[w]
                    intensity += (warm_source[w]-intensity)*(-np.expm1(-depth))
                elif columns[j,1,k] > 0.:
                    depth = (columns[j,1,k]+(contrast-1)*columns[j,2,k])*cool_density*cool_opacity[w]
                    intensity += (cool_source[w]-intensity)*(-np.expm1(-depth))
            result[w] += quadrature[j]*intensity
    return result


def make_apertures(order, steps, phases):
    shell = SmithShell(PROFILES)
    radius = shell.radius/(DISTANCE_PC*AU)
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    x, w = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid((x+1)/2, (x+1)/2)
    offsets = (np.arange(phases)+.5)/phases
    quadrature = np.repeat(np.outer(w, w).ravel()/4/phases, phases)
    results = []
    for poly in APERTURES:
        sides = poly[[1,3]]-poly[0]
        xy = poly[0]+np.column_stack((u.ravel(), v.ravel())) @ sides
        columns = column_sequences(*(xy/radius).T, *shell.geometry, steps, offsets, VEINS)
        counts = np.count_nonzero(columns[:, :2].sum(axis=1), axis=1)
        if np.any(counts):
            columns = columns[:, :, :counts.max()].copy()
        results.append((columns*scale, quadrature, abs(np.linalg.det(sides))))
    return results


def optical_curves(wave, output, fit):
    iron, _ = iron_index(wave, MCMC)
    radii, weights, grain = grain_tables(wave, 12, iron)
    weight = weights*radii**(4-fit["p"])
    weight /= weight.sum()
    weight = np.r_[(1-fit["iron"])*weight, fit["iron"]*weight]
    standard = weight @ grain[:, 0]
    curves = {"Reference dust": standard}
    for label, (filename, density, inverse) in LAB.items():
        cache = output/f"{filename}.txt"
        if not cache.exists():
            with urlopen(f"{NK}{filename}.txt", timeout=15) as response:
                raw = response.read()
            np.loadtxt(BytesIO(raw))
            cache.write_bytes(raw)
        data = np.loadtxt(cache)
        if inverse:
            data = data[data[:,0] > 0.]
            data[:,0] = 1e4/data[:,0]
        data = data[np.argsort(data[:,0])]
        index = np.interp(wave, data[:,0], data[:,1])+1j*np.interp(wave, data[:,0], data[:,2])
        dielectric = index**2
        # Small spherical grains: Q_abs/a = (8 pi/lambda) Im[(epsilon-1)/(epsilon+2)].
        curves[label] = (6*np.pi/(density*wave*1e-4))*((dielectric-1)/(dielectric+2)).imag
    return curves


def predict(apertures, wave, parameters, opacities, warm_material, veined):
    mass, warm_fraction, warm_temp, cool_temp = parameters[:4]
    contrast = np.exp(parameters[4]) if veined else 1.
    warm = planck(C*1e4/wave, warm_temp)*INTENSITY_TO_JY_ARCSEC2
    cool = planck(C*1e4/wave, cool_temp)*INTENSITY_TO_JY_ARCSEC2
    return np.stack([photometry(col, weights, opacities[warm_material], opacities["Reference dust"],
                                warm, cool, mass, warm_fraction, contrast)
                     for col, weights, _ in apertures])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=HERE/"veined_wall_test", nargs="?")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = np.genfromtxt(MCMC/"posterior_spectra.csv", delimiter=",", names=True)
    base_wave = baseline["wavelength_um"]
    data = [np.loadtxt(SMITH_DATA/f, delimiter=",") for f in SMITH_REGION_FILES]
    wave = np.unique(np.r_[4.8, *[x[:,0] for x in data]])
    obs_indices = [np.searchsorted(wave, x[:,0]) for x in data]
    limit_index = np.searchsorted(wave, 4.8)
    prior = json.loads((MCMC/"fixed_ridge_summary.json").read_text())["map"]
    opacities = optical_curves(wave, args.output, prior)
    original = np.stack([np.interp(wave, base_wave, baseline[f"area{i+1}_Jy_arcsec2_q50"])
                         for i in range(2)])
    small = make_apertures(9, 220, 9)
    fine = make_apertures(18, 440, 19)

    def residual(model, omit=None):
        errors = [np.log(np.maximum(model[i, columns], 1e-10)/reg[:,1])
                  for i, (columns, reg) in enumerate(zip(obs_indices, data))]
        if omit is not None:
            i, j = omit
            errors[i] = np.delete(errors[i], j)
        # Equal fractional weight per detection; upper limit enters only if exceeded.
        penalty = max(0., np.log(model[0, limit_index]/AREA1_UPPER_LIMIT[1]))
        return np.r_[*errors, penalty]

    def metric(model):
        a = residual(model)
        return {"rms_log": float(np.sqrt(np.mean(a*a))),
                "rms_log_area1": float(np.sqrt(np.mean(a[:len(data[0])]**2))),
                "rms_log_area2": float(np.sqrt(np.mean(a[len(data[0]):-1]**2))),
                "point_predictions": [model[i, indices].tolist() for i, indices in enumerate(obs_indices)],
                "area1_upper_limit_prediction": float(model[0, limit_index])}

    cases = [("smooth", "Reference dust", False),
             ("veins", "Reference dust", True),
             *[(label.lower().replace(" ", "_"), label, True) for label in LAB]]
    results = {"baseline": metric(original), "data": [reg.tolist() for reg in data]}
    models = {}
    bounds = [(4.5, 8.), (.075, .20), (175., 340.), (110., 160.)]
    for name, material, veined in cases:
        limit = bounds+([(0., np.log(30.))] if veined else [])

        def fit(omit=None):
            def cost(theta):
                r = residual(predict(small, wave, theta, opacities, material, veined), omit)
                return np.dot(r,r)
            return differential_evolution(cost, limit, seed=1045, tol=1e-7, popsize=10).x

        theta = fit()
        blind = fit(omit=(0, 1))
        curve = predict(fine, wave, theta, opacities, material, veined)
        train = predict(small, wave, theta, opacities, material, veined)
        test_peak = predict(fine, wave, blind, opacities, material, veined)[0, obs_indices[0][1]]
        key = ["mass_Msun", "warm_mass_fraction", "warm_K", "cool_K", "log_vein_to_gap_density"]
        models[name] = theta, material, veined
        results[name] = {"warm_material": material, "parameters": dict(zip(key, theta.tolist())),
                         "vein_to_gap_density": float(np.exp(theta[4])) if veined else 1.,
                         "area1_10um_excluded_prediction_Jy_arcsec2": float(test_peak),
                         "max_refinement_log_change": float(np.max(np.abs(np.log(curve/train)))),
                         **metric(curve)}
        print(name, results[name], flush=True)

    best_lab = min([case[0] for case in cases[2:]], key=lambda name: results[name]["rms_log"])
    output_wave = np.unique(np.r_[np.geomspace(4.6, 200, 220), wave, base_wave[base_wave <= 200.]])
    kappas = optical_curves(output_wave, args.output, prior)
    curves = {name: predict(fine, output_wave, models[name][0], kappas, *models[name][1:])
              for name in ("smooth", "veins", best_lab)}
    baseline_regions = np.stack([np.interp(output_wave, base_wave, baseline[f"area{i+1}_Jy_arcsec2_q50"])
                                 for i in range(2)])
    baseline_whole = np.interp(output_wave, base_wave, baseline["whole_Jy_q50"])
    area = np.array([a[2] for a in fine])
    # Local footprint replacement only. No changes to the rest of the shell or torus.
    whole = {name: baseline_whole+area @ (curve-baseline_regions) for name, curve in curves.items()}
    results["best_lab"] = best_lab
    results["patch_only_total_7_18_100_Jy"] = {
        name: np.interp([7,18,100], output_wave,v).tolist() for name, v in whole.items()}
    results["baseline_total_7_18_100_Jy"] = np.interp([7,18,100], output_wave,baseline_whole).tolist()
    (args.output/"wall_fit_summary.json").write_text(json.dumps(results, indent=2)+"\n")
    columns = [output_wave, baseline_whole, *baseline_regions]
    header = ["wavelength_um", "whole_baseline_Jy", "area1_baseline_Jy_arcsec2", "area2_baseline_Jy_arcsec2"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), layout="constrained")
    iso = np.loadtxt(OBSERVED, delimiter=",", skiprows=1)
    iso = iso[iso[:,0].argsort()]
    axes[0].loglog(iso[:,0], iso[:,1]*1e23, color=".32", lw=1., label="Legacy ISO")
    for i, ax in enumerate(axes):
        ax.loglog(output_wave, baseline_whole if i == 0 else baseline_regions[i-1],
                  ":", color="#525a6a", lw=1.7, label="Previous posterior median")
        for name, color, style, label in [
            ("smooth", "#6b7d42", "--", "Smooth layers"),
            ("veins", "#236990", "-", "Veined layers"),
            (best_lab, "#a75027", "-", f"Veined + {results[best_lab]['warm_material'].lower()}"),
        ]:
            ax.loglog(output_wave, whole[name] if i == 0 else curves[name][i-1], style,
                      color=color, lw=1.5, label=label)
        if i:
            ax.scatter(*data[i-1].T, s=22, facecolors="white", edgecolors=".1", zorder=5, label="Smith et al. 2003")
        if i == 1:
            ax.scatter(*AREA1_UPPER_LIMIT, s=23, c=".2", marker="v", zorder=5)
        ax.set(xlim=(4.6, 200) if i == 0 else (4.6, 26), xlabel="Wavelength (μm)",
               ylim=(700, 1.1e5) if i == 0 else (.25, 950),
               ylabel="Flux density (Jy)" if i == 0 else "Mean intensity (Jy arcsec⁻²)")
        ax.text(.96,.95,("Whole nebula","Area 1","Area 2")[i], transform=ax.transAxes, ha="right", va="top")
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
        ax.legend(loc="lower right", frameon=False, fontsize=7.7)
    for name, curve in curves.items():
        columns.extend((whole[name], *curve))
        header.extend((f"whole_{name}_Jy", f"area1_{name}_Jy_arcsec2", f"area2_{name}_Jy_arcsec2"))
    np.savetxt(args.output/"wall_fit_spectra.csv", np.column_stack(columns), delimiter=",",
               header=",".join(header), comments="")
    for suffix in ("png", "pdf"):
        fig.savefig(args.output/f"wall_fit_spectra.{suffix}", dpi=220)


if __name__ == "__main__":
    main()
