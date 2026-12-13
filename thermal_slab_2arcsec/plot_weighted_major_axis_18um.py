"""Integrate the 1/2/2 fit and the Smith reconstruction across the minor axis."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO

from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from extract_homunculus_regions import APERTURES
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, trace
from model_homunculus import ARCHIVE, GAS_TO_DUST, INCLINATION, PA, PROFILES
from model_two_phase_shell import experiment
from plot_lobe_grain_cutoff_fits import LIBRARY, WEIGHTED, PhaseCutoffModel, ShellEmulator
from sample_lobe_grain_cutoffs import MCMC, OUTPUT
from solve_slab import AU, DISTANCE_PC


STEM = OUTPUT.with_name("major_axis_18um_weights_1_2_2")
OBS = ARCHIVE/"Infrared-three-colors-from-Smith"/"outputs"/"i18_map"
WAVELENGTH = 18.
PROFILE_PA = np.deg2rad(132.)
PSF_FWHM = .42
PIXEL = .10
EDGES = np.linspace(-12., 12., 121)
MESH = (21, 64, 12, 44, 9, 52, 240)


def observed_profile():
    header = fits.getheader(OBS.with_suffix(".fits"))
    with np.load(OBS.with_suffix(".npz")) as archive:
        image = archive["i18_map"]
        mask = archive["footprint"] & np.isfinite(image)
        clipped = archive["clipped"] & mask
    dx, dy = header["CDELT1"], header["CDELT2"]
    east = -(np.arange(image.shape[1])+1-header["CRPIX1"])*dx
    north = (np.arange(image.shape[0])+1-header["CRPIX2"])*dy
    offset = east[None, :]*np.sin(PROFILE_PA)+north[:, None]*np.cos(PROFILE_PA)
    full = np.histogram(offset[mask], EDGES, weights=image[mask].astype(float))[0]
    lower_bound = np.histogram(offset[clipped], EDGES, weights=image[clipped].astype(float))[0]
    scale = abs(dx*dy)/np.diff(EDGES)
    field = np.array([[east.min()-abs(dx)/2, east.max()+abs(dx)/2],
                      [north.min()-abs(dy)/2, north.max()+abs(dy)/2]])
    return full*scale, lower_bound*scale, field


def model_grid(field, pixel=PIXEL):
    x = np.arange(-12.+pixel/2, 12., pixel)
    major, minor = np.meshgrid(x, x)
    major, minor = major.ravel(), minor.ravel()
    east = np.sin(PROFILE_PA)*major+np.cos(PROFILE_PA)*minor
    north = np.cos(PROFILE_PA)*major-np.sin(PROFILE_PA)*minor
    inside = ((east >= field[0, 0]) & (east <= field[0, 1])
              & (north >= field[1, 0]) & (north <= field[1, 1]))
    return east, north, inside, len(x)


def synthesize_maps(task, shell=None, pixel=PIXEL, mesh=MESH):
    """Return unconvolved lobe and torus maps, before the Area 1 patch."""
    _, z, radii, _, torus_source, extinction, area, _, field = task
    east, north, inside, dimension = model_grid(field, pixel)
    coords = np.column_stack((east, north))
    areas = []
    for polygon in APERTURES:
        uv = (coords-polygon[0]) @ np.linalg.inv(polygon[[1, 3]]-polygon[0])
        areas.append(np.all((uv >= 0.) & (uv <= 1.), axis=1))
    area1, area2 = areas
    regions = (~(area1 | area2), area1, area2)
    if shell is None:
        shell = SmithShell(PROFILES)
    wave = np.array([WAVELENGTH])
    with redirect_stdout(StringIO()):
        runner = experiment(shell, wave, mesh, z[[2, 5, 6]], np.exp(z[:2]), MCMC, max_radii=radii)
        sky_regions = [(east[mask], north[mask], f) for mask, f in zip(regions, z[[2, 5, 6]])]
        maps, qa = runner(z[3], z[4], sky_regions=sky_regions)
    lobes = np.empty(len(east))
    for mask, image in zip(regions, maps):
        lobes[mask] = image[:, 0]

    cosine = np.cos(INCLINATION)
    torus_major = np.cos(PA)*east-np.sin(PA)*north
    torus_minor = np.sin(PA)*east+np.cos(PA)*north
    in_torus = np.pi*cosine*(torus_major**2+(torus_minor/cosine)**2) <= area
    radius = shell.radius/(DISTANCE_PC*AU)
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    _, column = trace(east[in_torus]/radius, north[in_torus]/radius,
                      INCLINATION, PA, *shell.geometry, np.ones(1), np.zeros(1),
                      np.zeros((2, 2, 1, 1)), np.array([0., 1.]), 72, 112, z_min=0.)
    foreground = np.exp(-(scale*column[:, None])*extinction*np.exp(z[:2])) @ np.array([z[2], 1-z[2]])
    torus = np.zeros(len(east))
    # Normalize the discretized ellipse to its fitted continuous area.
    torus[in_torus] = torus_source*foreground*area/(in_torus.sum()*pixel**2)
    return lobes, torus, area1, east, north, inside, dimension, qa["weighted_escape_fraction"]


def synthesize(task):
    index, z, _, face, _, _, _, gas, _ = task
    lobes, torus, area1, _, _, inside, dimension, escape = synthesize_maps(task)
    lobes[area1] = (1-z[-3])*lobes[area1]+z[-3]*face
    maps = np.stack((lobes, torus)).reshape(2, dimension, dimension)
    sigma = PSF_FWHM/(np.sqrt(8*np.log(2))*PIXEL)
    blurred = gaussian_filter(maps, sigma=(0, sigma, sigma), mode="constant")
    np.testing.assert_allclose(blurred.sum(axis=(1, 2)), maps.sum(axis=(1, 2)), rtol=5e-4)
    blurred *= inside.reshape(dimension, dimension)
    profiles = blurred.sum(axis=1).reshape(2, len(EDGES)-1, 2).sum(axis=2)*PIXEL**2/np.diff(EDGES)
    assert np.all(np.isfinite(profiles)) and np.all(profiles >= 0)
    print(f"Draw {index}: model flux {profiles.sum()*.2/1000:.1f} kJy", flush=True)
    return profiles, gas, escape


def plot(observed, profiles):
    width = np.diff(EDGES)
    offset = (EDGES[1:]+EDGES[:-1])/2
    total = profiles.sum(axis=1)
    curves = np.concatenate((total[:, None, :], profiles), axis=1)
    flux = total @ width
    fig, axes = plt.subplots(2, 1, figsize=(8.1, 7.0), sharex=True, layout="constrained")
    for i, ax in enumerate(axes):
        scaled = curves/1000 if i == 0 else 100*curves/flux[:, None, None]
        obs = observed/1000 if i == 0 else 100*observed/(observed @ width)
        qlo, qmed, qhi = np.quantile(scaled, [.16, .5, .84], axis=0)
        ax.axvline(0, color=".55", lw=.8, ls=":")
        ax.fill_between(offset, qlo[0], qhi[0], color="#276f9f", alpha=.2, lw=0,
                        label="Central 68% interval" if i == 0 else None)
        ax.plot(offset, qmed[0], color="#185b86", lw=1.8, label="Model total")
        ax.plot(offset, qmed[1], color="#307c62", lw=1.5, ls="--", label="Bipolar lobes")
        ax.plot(offset, qmed[2], color="#a55331", lw=1.5, ls="-.", label="Equatorial torus")
        ax.stairs(obs, EDGES, color=".15", lw=1.25, label="Smith image reconstruction")
        ax.set(ylim=(0., None), xlim=(-10.6, 10.6),
               ylabel="Integrated emission (kJy arcsec⁻¹)" if i == 0
               else "Fraction of total (% arcsec⁻¹)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
        if i == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    axes[-1].set_xlabel("Offset along major axis (arcsec; southeast positive)")
    for suffix in (".png", ".pdf"):
        fig.savefig(STEM.with_suffix(suffix), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        with np.load(STEM.with_suffix(".npz")) as result:
            plot(result["observed"], result["profiles"])
        return

    observed, clipped, field = observed_profile()
    rng = np.random.default_rng(871)
    with np.load(WEIGHTED) as archive:
        chain = archive["retained_z"]
        flat = chain.reshape(-1, chain.shape[-1])
        indices = rng.choice(len(flat), args.draws, replace=False)
        draws = flat[indices]
    with np.load(LIBRARY) as library:
        model = PhaseCutoffModel(ShellEmulator(library), detection_weights=(1, 2, 2))
    wave_index = int(np.searchsorted(model.wave, WAVELENGTH))
    assert model.wave[wave_index] == WAVELENGTH
    selected = np.array([wave_index])
    shell_draws = model.shell_parameters(draws)
    warm, ridge = model.torus_layers(shell_draws, selected)
    extinction = np.column_stack(model.foreground_extinction(shell_draws, selected))
    face = model.face(draws, model.wave[selected], model.opacity[selected])[:, 0]
    radii = np.exp(draws[:, model.cutoff_columns])
    area = np.exp(draws[:, model.names.index("torus_area")])
    gas = model.gas[wave_index]*np.exp(draws[:, model.names.index("EM_fraction")])
    tasks = [(i, *row, field) for i, row in enumerate(zip(
        draws, radii, face, (warm+ridge)[:, 0], extinction, area, gas), 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(synthesize, tasks))
    profiles, gas_jy, escape = zip(*results)
    profiles = np.stack(profiles)
    np.savez_compressed(STEM.with_suffix(".npz"), edges_arcsec=EDGES, observed=observed,
                        reconstructed_clipped_contribution=clipped, profiles=profiles,
                        component_names=("lobes", "torus"), draw_indices=indices,
                        freefree_Jy=gas_jy, weighted_escape_fraction=escape)
    plot(observed, profiles)


if __name__ == "__main__":
    main()
