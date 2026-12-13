"""Test equal-mass corundum substitution in the cool, veined lobe wall."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.special import log_ndtr

from extract_homunculus_regions import AREA1_UPPER_LIMIT
from fit_exposed_wall import MIRAC
from fit_lobe_vein_redistribution import OUTPUT, WARM_MASS_FRACTION, quadrature, response_grid
from fit_two_phase_mcmc import AREA_PER_ARCSEC2, MSUN, JointModel, ShellEmulator
from homunculus_shell import SmithShell
from mcmc_exposed_wall import ExposedWallModel
from model_homunculus import GAS_TO_DUST, INTENSITY_TO_JY_ARCSEC2, PROFILES
from show_hot_torus_exposure import FOLDER, fit_prefix
from solve_slab import C, distribution_opacity, planck
from test_veined_wall import MCMC, optical_curves


STEM = "lobe_corundum_fit"
CORUNDUM_OUTPUT = OUTPUT.parents[1]/"two_recent_models"/"corundum"
CORUNDUM_DENSITY = 3.98
ALUMINA_CAP = .012


def corundum_opacity(wave, table_dir, reference):
    """Randomly oriented Rayleigh spheres using the two Zeidler 300 K axes."""
    polarizations = []
    minimum = 0.
    for name in ("cor_Epara_300K.txt", "cor_Esenk_300K.txt"):
        table = np.loadtxt(table_dir / name)
        table = table[np.argsort(table[:, 0])]
        minimum = max(minimum, table[0, 0])
        _, n, k = table.T
        index = np.interp(wave, table[:, 0], n)+1j*np.interp(wave, table[:, 0], k)
        dielectric = index**2
        polarizations.append(np.imag((dielectric-1)/(dielectric+2)))
    opacity = (polarizations[0]+2*polarizations[1])/3 * (6*np.pi/(CORUNDUM_DENSITY*wave*1e-4))
    # No laboratory coverage below 6.67 μm. Use reference opacity there so
    # the composition change does not impose unmeasured short-wave structure.
    return np.where(wave < minimum, reference, opacity)


def basis_at(grid, nodes, multiplier):
    high = np.clip(np.searchsorted(nodes, multiplier), 1, len(nodes)-1)
    high_weight = (multiplier-nodes[high-1])/(nodes[high]-nodes[high-1])
    w = np.arange(len(multiplier))
    value = (1.-high_weight[:, None, None])*grid[high-1, :, :, w]
    value += high_weight[:, None, None]*grid[high, :, :, w]
    return np.moveaxis(value, 0, -1)


def published_band_opacity(wave, revised, laboratory):
    """Sensitivity test using the shape of the published 120 K corundum emission."""
    measured_wave = revised["wavelength_um"]
    from_figure = revised["Morris_corundum_kJy"]/planck(C*1e4/measured_wave, 120.)
    shape = np.interp(wave, measured_wave, from_figure)
    band = (wave >= 19.) & (wave <= 22.)
    shape *= np.trapezoid(laboratory[band], wave[band])/np.trapezoid(shape[band], wave[band])
    blend = np.clip(np.minimum((wave-18.3)/.7, (25.6-wave)/.7), 0., 1.)
    return (1.-blend)*laboratory+blend*shape


def torus_transfer(model, z, wave, reference, olivine, corundum):
    """Finite-screen torus with one dust mixture shared by the face and ridge."""
    native = model.shell_parameters(z)
    radii = model.radii
    weights = model.weights*radii**(4-native[0, 4])
    weights /= weights.sum()
    iron = native[0, 3]
    extinction = np.r_[(1.-iron)*weights, iron*weights] @ model.extinction
    extinction = np.interp(wave, model.wave, extinction)
    masses = np.exp(native[:, :2])
    area_grid, overlaps, columns, _, _ = model.geometry
    covered = 1.-model.torus_warm_visible_fraction
    ridge_source = planck(C*1e4/wave, 80.)
    # At the permitted areas the torus footprint misses both Smith apertures.
    assert not np.any(overlaps[1:])

    def predict(values):
        log_mass, log_area, temperature, ridge_fraction, olivine_share, alumina = values
        mass, area = np.exp([log_mass, log_area])
        mixture = (1.-alumina)*((1.-olivine_share)*reference+olivine_share*olivine)+alumina*corundum
        tau = mixture*mass*MSUN/(area*AREA_PER_ARCSEC2*(1.+GAS_TO_DUST))
        ridge_tau = tau*ridge_fraction/covered
        warm_tau = tau*(1.-ridge_fraction)
        warm = planck(C*1e4/wave, temperature)*(-np.expm1(-warm_tau))
        ridge = covered*ridge_source*(-np.expm1(-ridge_tau))
        source = warm*(1.-covered+covered*np.exp(-ridge_tau))+ridge
        foreground = np.array([np.interp(area, area_grid, c) for c in columns[0].T])[None, :]
        transmission = model.transfer(extinction[None, :], foreground, masses, native[:, 2])[0]
        return source*INTENSITY_TO_JY_ARCSEC2*area*transmission

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optical_tables", type=Path)
    parser.add_argument("--placement", action="store_true", help="Compare mineral placement with a refitted torus")
    args = parser.parse_args()
    stem = "mineral_placement" if args.placement else STEM
    with np.load(MCMC/"shell_library.npz") as data:
        model = ExposedWallModel(ShellEmulator(data), "Olivine glass", False, .1,
                                 torus_transmit_covered=True, include_knot=False,
                                 fit_short_iso=True, torus_warm_max=700.)
    with np.load(FOLDER/f"{fit_prefix(.1)}_chain.npz") as data:
        z = data["map_z"][None, :]
    params = dict(zip(model.names, model.to_physical(z)[0]))
    shell_mass = params["rare_mass"]+params["dense_mass"]
    baseline = model.spectra(z)[0]
    baseline_bands = model.likelihood(z)[1][0]
    calibration = json.loads((OUTPUT/"lobe_vein_redistribution.json").read_text())["Reference dust"]
    iso, morris, _, area2 = model.observations
    revised = np.genfromtxt(OUTPUT/"iso_22um_feature.csv", names=True, delimiter=",")
    revised_wave = revised["wavelength_um"]
    revised_flux = revised["ISO_kJy"]*1000.
    bin_edges = np.r_[revised_wave-.05, revised_wave[-1]+.05]
    valley = (revised_wave >= 21.) & (revised_wave <= 23.)
    old_wave = model.wave[model.indices[0]]
    whole_wave = np.union1d([11., 15.], old_wave[(old_wave < 18.) | (old_wave > 26.)])
    whole_data = np.array([np.interp(w, *(iso if w <= 150 else morris).T) for w in whole_wave])
    whole_sigma = np.interp(whole_wave, old_wave, model.sigma[0])
    regional_waves = model.wave[model.indices[2]]
    x, weights = np.polynomial.legendre.leggauss(8)
    filter_wave = MIRAC[:, :1]+.5*MIRAC[:, 1:2]*x
    filter_weight = weights/filter_wave
    filter_weight /= filter_weight.sum(axis=1, keepdims=True)
    wave = np.unique(np.r_[model.wave, whole_wave, regional_waves, filter_wave.ravel(),
                           revised_wave, bin_edges, np.linspace(19.5, 21.3, 180)])
    base_curves = np.stack([np.interp(wave, model.wave, row) for row in baseline])
    global_idx, local_idx, filter_idx, revised_idx = [
        np.searchsorted(wave, points) for points in (whole_wave, regional_waves, filter_wave, revised_wave)
    ]
    edge_idx = np.searchsorted(wave, bin_edges)

    optics = optical_curves(wave, OUTPUT, params)
    kref = optics["Reference dust"]
    kcor = corundum_opacity(wave, args.optical_tables, kref)
    olivine = optics["Olivine glass"]
    old_torus = None
    if args.placement:
        torus_ref = distribution_opacity(wave, 3., 12)[2].sum(axis=0)
        torus_cor = corundum_opacity(wave, args.optical_tables, torus_ref)
        torus = torus_transfer(model, z, wave, torus_ref, olivine, torus_cor)
        torus_start = [*model.shell_parameters(z)[0, 7:11], 0., 0.]
        native = JointModel.spectra(model, model.shell_parameters(z), components=True)[2][0, 0]
        # Verify the replacement against the original model at its native nodes.
        new = torus(torus_start)
        np.testing.assert_allclose(new[np.searchsorted(wave, model.wave)], native, rtol=2e-10)
        old_torus = np.interp(wave, model.wave, native)
    ratios = {"laboratory": kcor/kref, "published_shape": published_band_opacity(wave, revised, kcor)/kref}
    olivine_ratio = olivine/kref
    max_scale = 5.*max(1., .8+.2*max(ratio.max() for ratio in ratios.values()),
                       olivine_ratio.max()+ALUMINA_CAP*ratios["laboratory"].max() if args.placement else 1.)
    nodes = np.unique(np.r_[0., 1., np.geomspace(.001, max_scale, 74)])
    shell = SmithShell(PROFILES)
    coarse = response_grid(quadrature(shell, wave, 95, 12, 180), optics, "Reference dust", shell_mass, nodes)
    fine = response_grid(quadrature(shell, wave, 180, 22, 360), optics, "Reference dust", shell_mass, nodes)
    cover = params["exposed_covering"]
    revised_sigma = .05*np.sqrt(len(revised_wave)/10.)

    def planck_jy(temperature):
        return planck(C*1e4/wave, np.asarray(temperature))*INTENSITY_TO_JY_ARCSEC2

    def predictor(grid, ratio):
        smooth = (basis_at(grid, nodes, np.ones(len(wave)))*
                  planck_jy([calibration["warm_K"], calibration["cool_K"]])).sum(axis=1)

        def predict(values):
            gap_fraction, gap_column, warm, cool, abundance, cor_temp = values[:6]
            vein_column = (1.-gap_fraction*gap_column)/(1.-gap_fraction)
            olivine_share = values[6] if args.placement else 0.
            other = (1.-abundance)*(1.-olivine_share+olivine_share*olivine_ratio)
            mixture = other+abundance*ratio
            basis = gap_fraction*basis_at(grid, nodes, gap_column*mixture)
            basis += (1.-gap_fraction)*basis_at(grid, nodes, vein_column*mixture)
            warm_src, cool_src, cor_src = planck_jy([warm, cool, cor_temp])
            cool_src = (other*cool_src+abundance*ratio*cor_src)/mixture
            delta = (basis*np.stack((warm_src, cool_src))).sum(axis=1)-smooth
            delta[0] -= cover*model.patch_area*delta[1]
            delta[1] *= 1.-cover
            if args.placement:
                # Subtract and add on the same wavelength grid.
                delta[0] += torus(values[7:])-old_torus
            return base_curves+delta, baseline_bands+np.sum(delta[1, filter_idx]*filter_weight, axis=1)

        zero = [0., 1., calibration["warm_K"], calibration["cool_K"], 0., 120.]
        if args.placement:
            zero.extend([0., *torus_start])
        native_idx = np.searchsorted(wave, model.wave)
        np.testing.assert_allclose(predict(zero)[0][:, native_idx], base_curves[:, native_idx], rtol=2e-10)
        return predict

    def binned_iso_prediction(curves):
        integrated = np.r_[0., np.cumsum(np.diff(wave)*(curves[0, :-1]+curves[0, 1:])*.5)]
        return np.diff(integrated[edge_idx])/np.diff(bin_edges)

    def score(curves, bands, holdout):
        if np.any(curves <= 0.) or np.any(bands <= 0.):
            return 1e8
        values = np.log(binned_iso_prediction(curves)/revised_flux)/revised_sigma
        if holdout:
            values = values[~valley]
        costs = np.r_[np.log(curves[0, global_idx]/whole_data)/whole_sigma, values,
                      np.log(bands[1:]/model.data[1])/model.sigma[1],
                      np.log(curves[2, local_idx]/area2[:, 1])/model.sigma[2]]
        limit = AREA1_UPPER_LIMIT[1]
        return .5*np.dot(costs, costs)-log_ndtr((limit-bands[0])/(limit/3.))

    def metrics(curves, bands):
        residual = binned_iso_prediction(curves)-revised_flux
        points = [11., 18., 20.25, 22.55, 24.5, 50., 100., 500.]
        return {"joint_score_all_data": score(curves, bands, False),
                "rms_18_to_26_kJy": np.sqrt(np.mean(residual**2))/1000,
                "rms_21_to_23_kJy": np.sqrt(np.mean(residual[valley]**2))/1000,
                "mean_model_minus_ISO_21_to_23_kJy": np.mean(residual[valley])/1000,
                "whole_check_waves_um": points,
                "whole_check_fluxes_Jy": np.interp(points, wave, curves[0]).tolist(),
                "area1_bands_Jy_arcsec2": bands.tolist(),
                "area2_bands_Jy_arcsec2": curves[2, local_idx].tolist()}

    results = {"shell_gas_plus_dust_Msun": shell_mass, "baseline": metrics(base_curves, baseline_bands)}
    spectra = {"baseline": base_curves}
    area1_bands = {"baseline": baseline_bands}
    settings = [(label, maximum, holdout) for label, maximum in
                (("control", 0.), ("corundum", ALUMINA_CAP), ("relaxed_abundance", .2))
                for holdout in (False, True) if not (label == "relaxed_abundance" and holdout)]
    settings.extend([("published_shape", ALUMINA_CAP, False), ("published_shape", ALUMINA_CAP, True)])
    placement_seeds = {False: [], True: []}
    if args.placement:
        previous = json.loads((CORUNDUM_OUTPUT/f"{STEM}.json").read_text())
        for holdout in (False, True):
            for key in ("control", "corundum"):
                trial = previous[f"{key}_holdout" if holdout else key]
                placement_seeds[holdout].append([
                    trial["gap_fraction"], trial["gap_column_multiplier"], trial["warm_K"], trial["cool_K"],
                    trial["corundum_fraction_of_cool_dust"], trial["corundum_K"], 0., *torus_start,
                ])
    if args.placement:
        settings = [(key, ALUMINA_CAP if key in ("shell", "both") else 0., holdout)
                    for holdout in (False, True) for key, *_ in PLACEMENT_GROUPS[0][1]]
    for label, maximum, holdout in settings:
        name = f"{label}_holdout" if holdout else label
        ratio = ratios["published_shape" if label == "published_shape" else "laboratory"]
        evaluate, evaluate_fine = predictor(coarse, ratio), predictor(fine, ratio)
        bounds = [(0., .8), (0., 1.), (175., 310.), (110., 160.), (0., maximum),
                  (90., 175.) if maximum else (120., 120.)]
        if args.placement:
            torus_minerals = label in ("torus", "both")
            bounds += [(0., float(maximum > 0)), *map(tuple, model.bounds[7:11]),
                       (0., float(torus_minerals)), (0., ALUMINA_CAP if torus_minerals else 0.)]
        def objective(values):
            return score(*evaluate(values), holdout)

        result = differential_evolution(objective, bounds, seed=706, tol=2e-5, maxiter=320)
        if args.placement:
            lower, upper = np.array(bounds).T
            # Keep the best discovered point, including nested simpler models.
            for candidate in placement_seeds[holdout]:
                start = np.clip(candidate, lower, upper)
                local = minimize(objective, start, bounds=bounds, method="L-BFGS-B",
                                 options={"maxiter": 800, "ftol": 1e-10})
                if local.fun < result.fun:
                    result = local
            placement_seeds[holdout].append(result.x)
        curves, bands = evaluate_fine(result.x)
        low_curves, _ = evaluate(result.x)
        g, r, warm, cool, abundance, cor_temp = result.x[:6]
        cor_mass = shell_mass*(1.-WARM_MASS_FRACTION)/(1.+GAS_TO_DUST)*abundance
        results[name] = dict(metrics(curves, bands), gap_fraction=g, gap_column_multiplier=r,
                             warm_K=warm, cool_K=cool, corundum_K=cor_temp,
                             corundum_fraction_of_cool_dust=abundance, corundum_Msun=cor_mass,
                             corundum_fraction_ceiling=maximum,
                             max_fractional_resolution_change_18_to_26=float(np.max(abs(
                                  curves[0, revised_idx]/low_curves[0, revised_idx]-1.))))
        if args.placement:
            s_ol, log_mass, log_area, t_warm, ridge, t_ol, t_cor = result.x[6:]
            results[name].update(
                shell_olivine_fraction_of_cool_dust=(1.-abundance)*s_ol,
                torus_Msun=np.exp(log_mass), torus_arcsec2=np.exp(log_area), torus_warm_K=t_warm,
                torus_ridge_mass_fraction=ridge, torus_olivine_fraction_of_dust=(1.-t_cor)*t_ol,
                torus_corundum_fraction_of_dust=t_cor,
                torus_corundum_Msun=np.exp(log_mass)*t_cor/(1.+GAS_TO_DUST),
                torus_flux_at_check_waves_Jy=np.interp(
                    results[name]["whole_check_waves_um"], wave, torus(result.x[7:])).tolist(),
                optimizer_converged=bool(result.success),
            )
        spectra[name] = curves
        area1_bands[name] = bands
        print(name, results[name], flush=True)
    output = OUTPUT if args.placement else CORUNDUM_OUTPUT
    (output/f"{stem}.json").write_text(json.dumps(results, indent=2)+"\n")
    np.savetxt(output/f"{stem}.csv", np.column_stack((wave, *[values[0] for values in spectra.values()])),
               delimiter=",", header=",".join(["wavelength_um", *[f"{key}_Jy" for key in spectra]]),
               comments="")
    groups = PLACEMENT_GROUPS if args.placement else GROUPS
    plot(wave, revised_wave, revised_flux, {key: values[0] for key, values in spectra.items()}, groups, stem)
    plot_data = model.observations
    if args.placement:
        iso_outside = iso[(iso[:, 0] < 18.) | (iso[:, 0] > 26.)]
        full_iso = np.vstack((iso_outside, np.column_stack((revised_wave, revised_flux))))
        plot_data = [full_iso[np.argsort(full_iso[:, 0])], *plot_data[1:]]
    export_joint(wave, spectra, area1_bands, plot_data, groups, stem)


GROUPS = (
        ("21–23 μm included", (
            ("control", "No corundum", "#a94c25", "--"),
            ("corundum", "Laboratory corundum, 1.2% cap", "#226484", "-"),
            ("relaxed_abundance", "Laboratory corundum, 20% cap", "#784e8e", ":"),
            ("published_shape", "Corundum: published band shape", "#3d765e", "-."),
        )),
        ("21–23 μm withheld", (
            ("control_holdout", "No corundum", "#a94c25", "--"),
            ("corundum_holdout", "Laboratory corundum, 1.2% cap", "#226484", "-"),
            ("published_shape_holdout", "Corundum: published band shape", "#3d765e", "-."),
        )),
)


PLACEMENT_CASES = (
    ("control", "Reference dust", "#a94c25", "--"),
    ("shell", "Shell only", "#226484", "-"),
    ("torus", "Torus only", "#784e8e", ":"),
    ("both", "Shell and torus", "#3d765e", "-."),
)
PLACEMENT_GROUPS = (
    ("21–23 μm included", PLACEMENT_CASES),
    ("21–23 μm withheld", tuple((f"{key}_holdout", *style) for key, *style in PLACEMENT_CASES)),
)


def plot(wave, revised_wave, revised_flux, spectra, groups=GROUPS, stem=STEM):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.1), sharex="col", sharey="row",
                             height_ratios=(2, 1), layout="constrained")
    bins = np.r_[revised_wave-.05, revised_wave[-1]+.05]
    for column, (label, cases) in enumerate(groups):
        ax, residual = axes[:, column]
        for panel in (ax, residual):
            panel.set_axisbelow(True)
            panel.grid(alpha=.22)
            panel.axvspan(21, 23, color="#dce7ee", alpha=.42, linewidth=0)
        ax.text(.98, .96, label, transform=ax.transAxes, ha="right", va="top", fontsize=9)
        ax.plot(revised_wave, revised_flux/1000, color=".17", lw=1.4, label="Reprocessed ISO", zorder=5)
        ax.plot(wave, spectra["baseline"]/1000, color=".6", ls="--", lw=1.2, label="MCMC reference")
        for key, name, color, style in cases:
            values = spectra[key]
            ax.plot(wave, values/1000, color=color, ls=style, lw=1.45, label=name)
            cumulative = np.r_[0., np.cumsum(np.diff(wave)*(values[:-1]+values[1:])*.5)]
            binned = np.diff(np.interp(bins, wave, cumulative))/np.diff(bins)
            residual.plot(revised_wave, (binned-revised_flux)/1000, color=color, ls=style, lw=1.35)
        residual.axhline(0, color=".4", lw=.7)
        ax.set(xlim=(18, 26), ylim=(48, 86))
        residual.set(xlabel="Wavelength (μm)")
        ax.legend(loc="lower left", frameon=False, fontsize=7.5, ncol=2, columnspacing=.9)
    axes[0, 0].set_ylabel("Flux density (kJy)")
    axes[1, 0].set_ylabel("Model − ISO (kJy)")
    for suffix in ("png", "pdf"):
        fig.savefig((CORUNDUM_OUTPUT if stem == STEM else OUTPUT)/f"{stem}.{suffix}", dpi=210)
    plt.close(fig)


def export_joint(wave, spectra, area1_bands, observed, groups=GROUPS, stem=STEM):
    names = ["wavelength_um"]
    values = [wave]
    for key, prediction in spectra.items():
        names.extend(f"{key}_{panel}" for panel in ("whole_Jy", "area1_Jy_arcsec2", "area2_Jy_arcsec2"))
        values.extend(prediction)
    np.savetxt((CORUNDUM_OUTPUT if stem == STEM else OUTPUT)/f"{stem}_all_apertures.csv", np.column_stack(values),
               delimiter=",", header=",".join(names), comments="")

    iso, morris, *regions = observed
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.3), layout="constrained", sharex="col", sharey="col")
    for row, (selection, cases) in enumerate(groups):
        for panel, ax in enumerate(axes[row]):
            ax.set(xscale="log", yscale="log",
                   xlim=(4.6, 1000) if panel == 0 else (4.55, 26.5),
                   ylim=(30, 1.2e5) if panel == 0 else (.32, 1000))
            ticks = [5, 10, 25, 50, 100, 250, 500, 1000] if panel == 0 else [5, 7, 9, 12, 18, 25]
            ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
            ax.tick_params(axis="x", which="minor", labelbottom=False)
            ax.set_axisbelow(True)
            ax.grid(alpha=.2)
            ax.text(.97, .94, ("Whole Homunculus", "Area 1", "Area 2")[panel],
                    ha="right", va="top", transform=ax.transAxes, fontsize=10)
            if panel == 0:
                ax.text(.97, .84, selection, ha="right", va="top", transform=ax.transAxes, fontsize=9)
                ax.axvspan(21, 23, color="#dce7ee", alpha=.55, linewidth=0)
                ax.plot(*iso.T, color=".30", lw=.85, label="ISO")
                ax.scatter(*morris[::4].T, facecolors="white", edgecolors=".28", s=14,
                           label="Morris et al. (2017)", zorder=5)
                ax.set_ylabel("Flux density (Jy)")
            else:
                ax.scatter(*regions[panel-1].T, facecolors="white", edgecolors=".25", s=22,
                           label="Smith et al. (2003)", zorder=6)
                ax.set_ylabel("Mean intensity (Jy arcsec⁻²)")
            ax.plot(wave, spectra["baseline"][panel], color=".55", ls="--", lw=1.2, label="MCMC reference")
            for key, label, color, style in cases:
                ax.plot(wave, spectra[key][panel], color=color, ls=style, lw=1.4, label=label)
                if panel == 1:
                    ax.scatter(MIRAC[1:, 0], area1_bands[key][1:], color=color, marker="+", s=22, zorder=6)
            if panel == 1:
                ax.scatter(*AREA1_UPPER_LIMIT, marker="v", color=".23", s=24, zorder=6)
            if row == 1:
                ax.set_xlabel("Wavelength (μm)")
            if panel == 0:
                ax.legend(loc="lower left", fontsize=7.3, frameon=False)
            elif panel == 2:
                ax.legend(handles=ax.get_legend_handles_labels()[0][:1], loc="lower right",
                          fontsize=7.8, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig((CORUNDUM_OUTPUT if stem == STEM else OUTPUT)/f"{stem}_all_apertures.{suffix}", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
