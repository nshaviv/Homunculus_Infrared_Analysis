"""Test a mass-conserving cool-column redistribution on the fitted lobe spectra."""

import json

import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.optimize import differential_evolution
from scipy.special import log_ndtr

from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT
from fit_exposed_wall import MIRAC
from fit_two_phase_mcmc import ShellEmulator
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell
from mcmc_exposed_wall import ExposedWallModel
from model_homunculus import GAS_TO_DUST, INTENSITY_TO_JY_ARCSEC2, PROFILES, aperture, sky_grid
from show_hot_torus_exposure import fit_prefix
from solve_slab import C, planck
from test_veined_wall import HERE, INNER_DEPTH, MCMC, column_sequences, optical_curves

OUTPUT = HERE / "veined_wall_test"
STEM = "lobe_vein_redistribution"
DENSITIES = np.unique(np.r_[0., 1., np.geomspace(.001, 5., 56)])
CHECK_WAVES = np.array([7., 10.3, 11., 12.5, 15., 18., 20., 24.5, 50., 100., 500.])
WARM_MASS_FRACTION = .12


def quadrature(shell, wave, pixels, order, steps):
    """Ordered ray columns and flux or mean-intensity weights in each aperture."""
    (east, north), pixel, radius = sky_grid(shell, pixels)
    east, north = east.ravel(), north.ravel()
    weights = [aperture(wave, east, north) * pixel**2]
    coordinates = [np.column_stack((east, north))]
    x, w = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid((x+1)/2, (x+1)/2)
    for poly in APERTURES:
        coordinates.append(poly[0] + np.column_stack((u.ravel(), v.ravel())) @ (poly[[1, 3]]-poly[0]))
        weights.append(np.broadcast_to(np.outer(w, w).reshape(-1, 1)/4, (order**2, len(wave))))
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    results = []
    for points, weight in zip(coordinates, weights):
        columns = column_sequences(*(points/radius).T, *shell.geometry, steps, np.array([0.]), 1)[:, :2]
        used = columns.sum(axis=(1, 2)) > 0.
        columns = columns[used]
        slots = np.nonzero(columns.sum(axis=(0, 1)) > 0.)[0][-1]+1
        results.append((np.ascontiguousarray(columns[:, :, :slots]*scale), np.ascontiguousarray(weight[used])))
    return results


@njit
def transfer_basis(columns, weights, warm_depth, cool_depth, density_grid):
    """Coefficients of the two Planck functions after ordered formal transfer."""
    result = np.zeros((len(density_grid), 2, len(warm_depth)))
    for j in range(len(columns)):
        for w in range(len(warm_depth)):
            weight = weights[j, w]
            if weight == 0.:
                continue
            for i in range(len(density_grid)):
                warm, cool = 0., 0.
                for k in range(columns.shape[-1]):
                    if columns[j, 0, k] > 0.:
                        absorbed = -np.expm1(-columns[j, 0, k]*warm_depth[w])
                        warm += (1.-warm)*absorbed
                        cool *= 1.-absorbed
                    elif columns[j, 1, k] > 0.:
                        absorbed = -np.expm1(-columns[j, 1, k]*cool_depth[w]*density_grid[i])
                        warm *= 1.-absorbed
                        cool += (1.-cool)*absorbed
                result[i, 0, w] += weight*warm
                result[i, 1, w] += weight*cool
    return result


def response_grid(rays, opacities, material, shell_mass, density_grid=DENSITIES):
    warm = shell_mass*WARM_MASS_FRACTION/INNER_DEPTH*opacities[material]
    cool = shell_mass*(1.-WARM_MASS_FRACTION)/(1.-INNER_DEPTH)*opacities["Reference dust"]
    return np.stack([transfer_basis(columns, weights, warm, cool, density_grid)
                     for columns, weights in rays], axis=1)


def redistributions(grid, fraction, gap):
    # Scale the cool mass per column. Assign each ordered ray coherently to a
    # sub-pixel gap or vein; the weighted column is exactly the smooth column.
    vein = (1.-fraction*gap)/(1.-fraction)

    def interpolate(multiplier):
        right = np.clip(np.searchsorted(DENSITIES, multiplier), 1, len(DENSITIES)-1)
        t = (multiplier-DENSITIES[right-1])/(DENSITIES[right]-DENSITIES[right-1])
        return (1.-t)*grid[right-1]+t*grid[right]

    return fraction*interpolate(gap)+(1.-fraction)*interpolate(vein)-interpolate(1.)


def main():
    with np.load(MCMC / "shell_library.npz") as data:
        emulator = ShellEmulator(data)
    model = ExposedWallModel(
        emulator, "Olivine glass", False, .1, torus_transmit_covered=True,
        include_knot=False, fit_short_iso=True, torus_warm_max=700.,
    )
    with np.load(HERE/"exposed_wall_mcmc"/f"{fit_prefix(.1)}_chain.npz") as data:
        z = data["map_z"][None, :]
    base_bands = model.likelihood(z)[1][0]
    base = model.spectra(z)[0]
    shell_mass = model.to_physical(z)[0, :2].sum()
    uncovered_area1 = 1.-z[0, -3]
    iso, morris, _, area2_observed = model.observations
    iso_waves = model.wave[model.indices[0]]
    whole_wave = np.union1d(iso_waves, [11., 15., 20.])
    whole_data = np.array([np.interp(w, *(iso if w <= 150 else morris).T) for w in whole_wave])
    whole_sigma = np.interp(whole_wave, iso_waves, model.sigma[0])
    area2_waves = model.wave[model.indices[2]]
    nodes, weights = np.polynomial.legendre.leggauss(8)
    band_wave = MIRAC[:, :1]+.5*MIRAC[:, 1:2]*nodes
    band_weights = weights/band_wave
    band_weights /= band_weights.sum(axis=1, keepdims=True)
    wave = np.unique(np.r_[model.wave, CHECK_WAVES, whole_wave, band_wave.ravel()])
    base_curves = np.stack([np.interp(wave, model.wave, row) for row in base])
    whole_indices, area2_indices, band_indices = (np.searchsorted(wave, values) for values in
                                                  (whole_wave, area2_waves, band_wave))
    region1_data = model.data[1]
    limit = AREA1_UPPER_LIMIT[1]
    optics = optical_curves(wave, OUTPUT, dict(zip(model.names, model.to_physical(z)[0])))
    shell = SmithShell(PROFILES)
    coarse = quadrature(shell, wave, pixels=100, order=12, steps=180)
    fine = quadrature(shell, wave, pixels=180, order=22, steps=360)
    anchor = np.searchsorted(wave, CHECK_WAVES)
    mid = (whole_wave >= 9.) & (whole_wave <= 25.)
    summary = {"baseline_shell_Msun": shell_mass, "warm_mass_fraction": WARM_MASS_FRACTION,
               "check_wavelength_um": CHECK_WAVES.tolist(), "whole_data_Jy": [
                   float(np.interp(w, *(iso if w <= 150 else morris).T)) for w in CHECK_WAVES]}

    def predict(grid, params):
        fraction, gap, warm, cool = params
        source = planck(C*1e4/wave, np.array([warm, cool]))*INTENSITY_TO_JY_ARCSEC2
        delta = (redistributions(grid, fraction, gap)*source).sum(axis=1)
        # The pre-existing Area 1 exposed face is retained. Correct only the
        # remaining rays there and remove the matching change from total flux.
        delta[0] -= (1.-uncovered_area1)*model.patch_area*delta[1]
        delta[1] *= uncovered_area1
        bands = base_bands+np.sum(delta[1, band_indices]*band_weights, axis=1)
        return base_curves+delta, bands

    def assess(curves, bands):
        total = curves[0, whole_indices]
        area2 = curves[2, area2_indices]
        if np.any(curves <= 0.) or np.any(bands <= 0.):
            return 1e8, {}
        residual = np.log(total/whole_data)
        r1 = np.log(bands[1:]/region1_data)
        r2 = np.log(area2/area2_observed[:, 1])
        costs = [.5*np.sum((r/s)**2) for r, s in
                 zip((residual, r1, r2), (whole_sigma, model.sigma[1], model.sigma[2]))]
        costs[1] -= log_ndtr((limit-bands[0])/(limit/3.))
        stats = {"minus_log_likelihood_by_panel": costs,
                 "rms_log_whole_9_to_25_um": np.sqrt(np.mean(residual[mid]**2)),
                 "rms_log_whole_40_to_650_um": np.sqrt(np.mean(residual[whole_wave >= 40.]**2)),
                 "whole_Jy": curves[0, anchor].tolist(), "Area1_bands_Jy_arcsec2": bands.tolist(),
                 "Area2_bands_Jy_arcsec2": area2.tolist()}
        return sum(costs), stats

    summary["baseline"] = assess(base_curves, base_bands)[1]
    predictions = {}
    bounds = [(0., .8), (0., 1.), (175., 310.), (115., 160.)]
    target_indices = np.searchsorted(wave, [11., 20.])
    target_data = np.interp([11., 20.], *iso.T)
    for material in ("Reference dust", "Olivine glass"):
        grid = response_grid(coarse, optics, material, shell_mass)
        np.testing.assert_array_equal(redistributions(grid, 0., .3), np.zeros_like(grid[0]))
        result = differential_evolution(lambda x: assess(*predict(grid, x))[0],
                                        bounds, seed=608, tol=2e-5, maxiter=240)
        fine_grid = response_grid(fine, optics, material, shell_mass)
        params = result.x
        curves, bands = predict(fine_grid, params)
        coarse_curves, _ = predict(grid, params)
        fraction, gap, warm, cool = params
        vein = (1.-fraction*gap)/(1.-fraction)
        np.testing.assert_allclose(fraction*gap+(1.-fraction)*vein, 1.)
        cost, report = assess(curves, bands)
        summary[material] = dict(report, cost=cost, gap_fraction=fraction, gap_multiplier=gap,
                                 vein_multiplier=vein, warm_K=warm, cool_K=cool,
                                 max_fractional_resolution_change_at_check_waves=float(
                                     np.max(abs(curves[:, anchor]/coarse_curves[:, anchor]-1.))))

        def target_cost(params):
            curves, bands = predict(grid, params)
            overall_cost = assess(curves, bands)[0]
            if overall_cost >= 1e8:
                return overall_cost
            residual = np.log(curves[0, target_indices]/target_data)
            return np.sum(residual**2)+1e-5*overall_cost

        test = differential_evolution(target_cost, bounds, seed=639, tol=2e-5, maxiter=240)
        check, check_bands = predict(fine_grid, test.x)
        check_cost, check_stats = assess(check, check_bands)
        summary[material]["fit_emphasizing_11_and_20_um"] = {
            "total_Jy_at_11_and_20_um": check[0, target_indices].tolist(),
            "gap_fraction_gap_column_warm_K_cool_K": test.x.tolist(),
            "joint_minus_log_likelihood": check_cost, "band_and_residual_diagnostics": check_stats,
        }
        predictions[material] = (curves, bands)
        print(material, summary[material], flush=True)

    (OUTPUT/f"{STEM}.json").write_text(json.dumps(summary, indent=2)+"\n")
    names = ["wavelength_um"]
    columns = [wave]
    for label, curves in [("base", base_curves), *[
        (name.lower().replace(" ", "_"), values[0]) for name, values in predictions.items()
    ]]:
        names.extend([f"{label}_total_Jy", f"{label}_area1_Jy_arcsec2", f"{label}_area2_Jy_arcsec2"])
        columns.extend(curves)
    np.savetxt(OUTPUT/f"{STEM}.csv", np.column_stack(columns), delimiter=",",
               header=",".join(names), comments="")
    plot(model, wave, base_curves, predictions)


def plot(model, wave, base, predictions):
    iso, _, area1, area2 = model.observations
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for i, ax in enumerate(axes):
        ax.set(xlabel="Wavelength (μm)", xlim=(8.5, 26.), ylabel=(
            "Flux density (kJy)" if i == 0 else "Mean intensity (Jy arcsec⁻²)"))
        ax.text(.95, .08, ("Whole nebula", "Area 1", "Area 2")[i], ha="right", transform=ax.transAxes)
        ax.set_axisbelow(True)
        ax.grid(alpha=.2)
        factor = 1e-3 if i == 0 else 1.
        ax.plot(wave, factor*base[i], color=".45", ls="--", label="Original fit")
        for (material, (curves, bands)), color in zip(predictions.items(), ("#267497", "#a24730")):
            ax.plot(wave, factor*curves[i], color=color, lw=1.6, label=material)
            if i == 1:
                ax.scatter(MIRAC[:, 0], bands, color=color, marker="+", s=23)
        if i == 0:
            ax.plot(iso[:, 0], iso[:, 1]*factor, color=".15", lw=.9, label="Legacy ISO")
        else:
            ax.scatter(*(area1 if i == 1 else area2).T, facecolors="white", edgecolors=".15",
                       s=24, label="Smith et al. (2003)", zorder=5)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT/f"{STEM}.{suffix}", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
