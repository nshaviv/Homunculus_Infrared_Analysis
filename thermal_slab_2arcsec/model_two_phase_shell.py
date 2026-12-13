"""Fit an unresolved rare/dense Smith shell with silicate and metallic iron dust."""

import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import miepython
import numpy as np

from compare_homunculus_power_laws import interpolate
from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT, SMITH_DATA, SMITH_REGION_FILES
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell
from model_homunculus import (
    GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, OBSERVED, PA, PROFILES,
    aperture, cavity_geometry, sky_grid, solve_models,
)
from solve_slab import AU, DISTANCE_PC, L_STAR, plt, silicate_index
from two_phase_rays import trace_phases


HERE = Path(__file__).resolve().parent
LONG = HERE / "homunculus_power_law/mass_sweep/long_wavelength"
FE_URL = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Fe/nk/"


def iron_index(wave, output):
    tables = {}
    hashes = {}
    for name in ("Werner", "Johnson", "Ordal"):
        cache = output / f"Fe_{name}.yml"
        raw = cache.read_bytes() if cache.exists() else b""
        if b"data: |" not in raw:
            with urlopen(FE_URL + name + ".yml", timeout=20) as response:
                raw = response.read()
            if b"data: |" not in raw:
                raise ValueError(f"Invalid iron optical table: {name}")
            with NamedTemporaryFile(dir=output, delete=False) as temporary:
                temporary.write(raw)
            Path(temporary.name).replace(cache)
        tables[name] = np.loadtxt(StringIO(raw.decode().split("data: |", 1)[1]))
        hashes[name] = sha256(raw).hexdigest()
    log_wave = np.log(wave)

    def values(name):
        table = tables[name]
        return np.stack([np.interp(log_wave, np.log(table[:, 0]), table[:, j]) for j in (1, 2)])

    uv = np.clip(np.log(wave/.19)/np.log(.28/.19), 0., 1.)
    ir = np.clip(np.log(wave/.75)/np.log(1.3/.75), 0., 1.)
    ordal = values("Ordal") * np.maximum(1., wave/tables["Ordal"][-1, 0])**.5
    n, k = ((1-uv)*values("Werner")+uv*values("Johnson"))*(1-ir)+ir*ordal
    return n-1j*k, hashes


def grain_tables(wave, nodes, iron, max_radius=5., *, silicate=None):
    x, weights = np.polynomial.legendre.leggauss(nodes)
    radii = .1*(max_radius/.1)**((x+1)/2)
    grain = []
    silicate = (silicate_index(wave),3.2) if silicate is None else silicate
    for index, density in (silicate, (iron, 7.87)):
        for radius in radii:
            ext, sca, _, _ = miepython.efficiencies_mx(index, 2*np.pi*radius/wave)
            grain.append(np.stack((ext-sca, sca))*3/(4*density*radius*1e-4))
    return radii, weights, np.asarray(grain)


def observations():
    iso = np.loadtxt(OBSERVED, delimiter=",", skiprows=1)
    iso[:, 1] *= 1e23
    iso = iso[iso[:, 0].argsort()]
    morris = np.genfromtxt(LONG / "morris2017_figure7_continuum.csv", names=True, delimiter=",")
    morris = np.column_stack((morris["wavelength_um"], morris["continuum_jy"]))
    regional = [np.loadtxt(SMITH_DATA / name, delimiter=",") for name in SMITH_REGION_FILES]
    prior = np.genfromtxt(LONG / "hot_core/low_mass_torus/torus_fits.csv", names=True, delimiter=",")
    additive = prior["total_4Msun_ISO_fit_Jy"]-prior["shell_4Msun_Jy"]
    return iso, morris, regional, (prior["wavelength_um"], additive)


def experiment(shell, wave, dimension, fractions, local_masses, output, max_radii=(5., 5.)):
    latitudes, cells, nodes, pixels, order, steps, heating_points = dimension
    latitude = np.linspace(0., np.pi/2, latitudes)
    depth = np.unique(np.r_[np.linspace(0., 1., 41), np.geomspace(1e-6, .04, 16)])
    heating_wave = np.union1d(wave, np.geomspace(.025, 1000., heating_points))[::-1]
    render_index = len(heating_wave)-1-np.searchsorted(heating_wave[::-1], wave)
    iron, hashes = iron_index(heating_wave, output)
    rare, dense = max_radii
    rare_grains = grain_tables(heating_wave, nodes, iron, rare)
    dense_grains = rare_grains if dense == rare else grain_tables(heating_wave, nodes, iron, dense)
    view, area, _, _ = cavity_geometry(shell, latitude, 24, 64)
    column_scale = local_masses * MSUN / ((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    radius = shell.radius/(DISTANCE_PC*AU)
    (east, north), pixel, _ = sky_grid(shell, pixels)
    east, north = east.ravel(), north.ravel()
    regions = []
    x, w = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid((x+1)/2, (x+1)/2)
    for polygon in APERTURES:
        points = polygon[0]+u.ravel()[:, None]*(polygon[1]-polygon[0])+v.ravel()[:, None]*(polygon[3]-polygon[0])
        regions.append((points[:, 0], points[:, 1], np.outer(w, w).ravel()/4))

    def run(alpha, p, threshold=.5, regional_grid=None, sky_regions=None):
        mixtures = []
        abundances = []
        for radii, weights, grain in (rare_grains, dense_grains):
            size = weights*radii**(4-p)
            size /= size.sum()
            abundance = np.r_[(1-alpha)*size, alpha*size]
            include = abundance > 0.
            abundances.append(abundance[include])
            mixtures.append(grain[include]*abundance[include, None, None])
        parts = np.stack(mixtures)
        absorptions = parts[:, :, 0]
        ka, ks = parts.sum(axis=1).transpose(1, 0, 2)
        _, _, source, _, _, _, diagnostics = solve_models(
            shell, latitude, heating_wave, ka, ks, render_index, depth, cells, local_masses,
            1., view, area, 2e-4, absorptions, np.stack(abundances), secondary_luminosity=.25*L_STAR,
            phase_covering=[fractions[0], 1-fractions[0]])
        diagnostics["weighted_escape_fraction"] = float(np.dot(
            diagnostics["global_two_stream_escape_fraction_of_lstar"], [fractions[0], 1-fractions[0]]))
        diagnostics["iron_table_sha256"] = hashes

        def trace(east, north, f):
            return trace_phases(east/radius, north/radius, INCLINATION, PA, *shell.geometry,
                                 column_scale, (ka+ks)[:, render_index], source, depth, steps, 112, f, threshold)

        if sky_regions is not None:
            maps = [trace(e, n, f)[0][:, :, 0]*INTENSITY_TO_JY_ARCSEC2
                    for e, n, f in sky_regions]
            return maps, diagnostics

        flux = np.zeros((len(wave), 2))
        total_column = np.zeros(2)
        for start in range(0, len(east), 1024):
            section = slice(start, start+1024)
            intensity, column = trace(east[section], north[section], fractions[0])
            flux += np.einsum("pw,pwm->wm", aperture(wave, east[section], north[section]), intensity)
            total_column += column.sum(axis=0)
        results = [flux*pixel**2*INTENSITY_TO_JY_ARCSEC2]
        grazing = [float(total_column[1]/total_column[0])]
        regional_spectra = []
        for (e, n, weight), f in zip(regions, fractions[1:]):
            intensity, column = trace(e, n, f)
            results.append(np.einsum("pwm,p->wm", intensity, weight)*INTENSITY_TO_JY_ARCSEC2)
            mean_column = weight @ column
            grazing.append(float(mean_column[1]/mean_column[0]))
            if regional_grid is not None:
                regional_spectra.append(np.stack([
                    np.einsum("pw,p->w", trace(e, n, value)[0][:, :, 0], weight)
                    * INTENSITY_TO_JY_ARCSEC2 for value in regional_grid]))
        diagnostics["grazing_fraction_of_dust_column"] = grazing
        if regional_grid is not None:
            return np.concatenate([results[0][None, :, 0], *regional_spectra]), diagnostics
        return np.stack(results), diagnostics

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--masses", type=float, nargs=2, default=[1., 7.])
    parser.add_argument("--filling", type=float, nargs=3, default=[.5, .5, .5],
                        metavar=("WHOLE", "AREA1", "AREA2"))
    parser.add_argument("--parameters", type=float, nargs=2, metavar=("ALPHA", "P"))
    parser.add_argument("--grazing-cosine", type=float, default=.5)
    args = parser.parse_args()
    if (min(args.masses) <= 0 or not all(0 < f < 1 for f in args.filling)
            or not 0 <= args.grazing_cosine <= 1):
        parser.error("Use positive masses, interior filling fractions and a grazing cosine in [0, 1].")
    if args.parameters and not 0 <= args.parameters[0] <= 1:
        parser.error("Metallic iron fraction must be in [0, 1].")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    fraction = args.filling[0]
    local_masses = np.array(args.masses)/[fraction, 1-fraction]
    shell = SmithShell(PROFILES)
    iso, morris, region, prior = observations()
    iso_bands = np.array([7., 8.8, 10.3, 12.5, 18., 24.5, 30., 40., 50., 60., 80., 100., 150.])
    morris_bands = np.array([200., 400., 500., 650.])
    obs_wave = [np.r_[iso_bands, morris_bands], *[reg[:, 0] for reg in region]]
    obs_value = [np.r_[interpolate(iso_bands, *iso.T), interpolate(morris_bands, *morris.T)],
                 *[reg[:, 1] for reg in region]]
    fit_wave = np.unique(np.concatenate([*[np.maximum(w, 4.8) for w in obs_wave], [4.8]]))

    def score(spectra, wave):
        predictions = []
        for i in range(3):
            predicted = spectra[i, :, 0].copy()
            if i == 0:
                predicted += np.interp(wave, *prior)
            predictions.append(interpolate(np.maximum(obs_wave[i], 4.8), wave, predicted))
        errors = [np.mean(np.log(pred/obs)**2) for pred, obs in zip(predictions, obs_value)]
        upper = max(0., np.log(interpolate(4.8, wave, spectra[1, :, 0])/AREA1_UPPER_LIMIT[1]))
        errors[1] = (errors[1]*len(region[0])+upper**2)/(len(region[0])+1)
        return float(np.mean(errors)), errors

    tried = {}
    if args.parameters:
        selected = tuple(args.parameters)
    else:
        quick = experiment(shell, fit_wave, (21, 60, 4, 52, 10, 30, 215),
                           args.filling, local_masses, output)

        def try_point(alpha, p):
            key = (round(alpha, 5), round(p, 5))
            if key not in tried:
                print(f"Grid alpha={alpha:g}, p={p:g}", flush=True)
                spectra, _ = quick(alpha, p, args.grazing_cosine)
                tried[key] = score(spectra, fit_wave)[0]

        for alpha in (0., .25, .5, .75, 1.):
            for p in (1.5, 2.5, 3.5, 4.5):
                try_point(alpha, p)
        for da, dp in ((.125, .5), (.0625, .25)):
            alpha, p = min(tried, key=tried.get)
            for a, b in ((alpha+da, p), (alpha-da, p), (alpha, p+dp), (alpha, p-dp)):
                if 0 <= a <= 1 and 1.5 <= b <= 4.5:
                    try_point(a, b)
        selected = min(tried, key=tried.get)

    wave = np.unique(np.r_[fit_wave, np.geomspace(4.8, 1000., 166),
                            12., 27.5, 29., 45.2, 11.999, 27.499, 28.999, 45.201])
    resolved = experiment(shell, wave, (45, 120, 8, 105, 24, 60, 390),
                          args.filling, local_masses, output)
    print(f"Refined alpha={selected[0]:g}, p={selected[1]:g}", flush=True)
    spectra, diagnostics = resolved(*selected, args.grazing_cosine)
    additive = np.interp(wave, *prior)
    composite = spectra[0, :, 0]+additive
    payload = {
        "actual_phase_masses_Msun": args.masses, "smooth_equivalent_masses_Msun": local_masses.tolist(),
        "filling_whole_Area1_Area2": args.filling, "iron_mass_fraction": selected[0], "grain_p": selected[1],
        "grazing_cosine": args.grazing_cosine, "coarse_grid": [[*key, value] for key, value in tried.items()],
        "refined_score_and_blocks": score(spectra, wave), **diagnostics,
    }
    (output/"summary.json").write_text(json.dumps(payload, indent=2)+"\n")
    headers = ["wavelength_um", "whole_hybrid_Jy", "whole_coherent_Jy",
               "area1_hybrid_Jy_arcsec2", "area1_coherent_Jy_arcsec2",
               "area2_hybrid_Jy_arcsec2", "area2_coherent_Jy_arcsec2", "fixed_composite_Jy"]
    np.savetxt(output/"two_phase_spectra.csv", np.column_stack([wave, *spectra.transpose(0, 2, 1).reshape(6, -1), composite]),
               delimiter=",", header=",".join(headers), comments="")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for i, ax in enumerate(axes):
        ax.loglog(wave, spectra[i, :, 0], color="#136486", label="Two-phase shell")
        ax.loglog(wave, spectra[i, :, 1], "--", color="#9a5721", label="Coherent rays only")
        if i == 0:
            ax.loglog(wave, composite, color="#6d4291", label="Plus fixed inner components")
            ax.loglog(*iso.T, color=".25", lw=1, label="Legacy ISO")
            ax.scatter(*morris[::4].T, s=10, facecolors="white", edgecolors=".25", label="Morris et al. 2017")
        else:
            ax.scatter(*region[i-1].T, s=20, facecolors="white", edgecolors=".15", label="Smith et al. 2003", zorder=5)
        if i == 1:
            ax.scatter(*AREA1_UPPER_LIMIT, marker="v", color=".2", s=24, label="4.8 μm upper limit", zorder=5)
        ax.set(xlim=(4.6, 1000 if i == 0 else 27.),
               ylim=(1, 1.5e5) if i == 0 else (.03, 1400),
               xlabel="Wavelength (μm)", ylabel="Flux density (Jy)" if i == 0 else "Mean intensity (Jy arcsec⁻²)")
        ax.text(.96, .95, ("Whole nebula", "Area 1", "Area 2")[i], transform=ax.transAxes,
                ha="right", va="top")
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"two_phase_spectra.{suffix}", dpi=220)


if __name__ == "__main__":
    main()
