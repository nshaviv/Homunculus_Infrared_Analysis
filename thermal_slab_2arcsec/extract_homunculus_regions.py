"""Extract spectra through the registered Smith Area 1 and Area 2 apertures."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, trace
from model_homunculus import (
    ARCHIVE, BANDS, GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, PA, PROFILES, cavity_geometry,
)
from solve_slab import AU, DISTANCE_PC, L_STAR, Slab, opacity, planck, plt, single_size_opacity

# Vertices in east/north arcsec. The archived registration uses west-positive x;
# here its x coordinates have been sign-flipped to match the ray tracer.
APERTURES = np.array([
    [[5.20024458, -.03438401], [4.13612031, .08685764],
     [4.27756890, 1.32833595], [5.34169317, 1.20709431]],
    [[4.51771701, -4.44802819], [2.74417656, -4.24595878],
     [2.96645291, -2.29506429], [4.73999336, -2.49713370]],
])
SMITH_DATA = ARCHIVE/"publication_code/data/model_inputs"
SMITH_REGION_FILES = ("lobe.edge.data", "lobeedgedata2")
AREA1_UPPER_LIMIT = (4.8, 3.2)  # Approximate reading from the Figure 5c arrow.


def reconstruct_source(shell, wave, depth, latitude, component_t, masses, cells, diffuse_mu, view,
                       radii=None, weights=None, *, secondary_temperature=30000.,
                       secondary_luminosity_fraction=0.):
    """Reconstruct the fixed-temperature source with the converged cavity boundary."""
    descending = wave[::-1]
    if radii is not None:
        a, s = zip(*(single_size_opacity(descending, radius) for radius in radii))
        weights = np.asarray(weights)
        parts = weights[:, None]*np.asarray(a)
        scattering = weights @ np.asarray(s)
    else:
        small_a, small_s, _ = opacity(descending, .1, .2)
        parts = small_a[None, :]
        scattering = small_s
        if len(component_t) == 2:
            large_a, large_s = single_size_opacity(descending, 1.)
            parts = .5*np.stack([small_a, large_a])
            scattering = .5*(small_s + large_s)
    absorption = parts.sum(axis=0)
    shape = (len(latitude), len(wave), len(masses))
    intrinsic_inner = np.empty(shape)
    reflectance = np.empty(shape)
    radii, incidence, columns = shell.slabs(latitude)
    source = np.empty((len(latitude), len(depth), len(wave), len(masses)))
    # By linearity, add direct+thermal source escape before closing the cavity.
    # Radiation returning to a given slab contributes reflectance*incoming.
    for stage in range(2):
        for i, (radius, mu, column) in enumerate(zip(radii, incidence, columns)):
            for j, total in enumerate(masses):
                slab = Slab(descending, absorption, scattering, column*total/(1+GAS_TO_DUST),
                            cells, 3.5, radius/(DISTANCE_PC*AU), stellar_mu=mu, diffuse_mu=diffuse_mu,
                            secondary_temperature=secondary_temperature,
                            secondary_luminosity=L_STAR*secondary_luminosity_fraction)
                fraction = slab.centers/slab.column
                x = AGE_IN*fraction/(AGE_OUT - (AGE_OUT - AGE_IN)*fraction)
                temperature = np.array([np.interp(x, depth, t[i, :, j]) for t in component_t])
                black = np.einsum("scw,sw->cw", planck(slab.nu, temperature), parts/absorption)
                if stage == 0:
                    _, intrinsic_inner[i, :, j], _ = slab.diffuse(black, slab.direct)
                    reflectance[i, :, j] = slab.reflect_stack[0]
                else:
                    field, _, _ = slab.diffuse(black, slab.direct,
                                               inner_incoming=incoming[i, :, j]/(2*np.pi*diffuse_mu))
                    local = slab.epsilon*black + slab.albedo*(slab.direct + field)
                    for k, vals in enumerate(local[:, ::-1].T):
                        source[i, :, k, j] = np.interp(depth, x, vals)
        if stage == 0:
            incoming = np.zeros_like(intrinsic_inner)
            for _ in range(200):
                next_incoming = np.einsum("ij,jwm->iwm", view, intrinsic_inner+reflectance*incoming,
                                          optimize=True)
                if np.max(abs(next_incoming-incoming)) <= 1e-11*np.max(next_incoming):
                    incoming = next_incoming
                    break
                incoming = next_incoming
            else:
                raise RuntimeError("Fixed-temperature cavity iteration failed.")
    return source, (absorption+scattering)[::-1].copy()


def integrate_regions(shell, opacity, source, masses, depth, order, steps):
    node, weight = leggauss(order)
    u, v = np.meshgrid((node+1)/2, (node+1)/2)
    radius = shell.radius/(DISTANCE_PC*AU)
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius)
    sums = []
    for polygon in APERTURES:
        side_1, side_2 = polygon[1]-polygon[0], polygon[3]-polygon[0]
        area = abs(np.linalg.det([side_1, side_2]))
        coords = polygon[0] + u.ravel()[:, None]*side_1 + v.ravel()[:, None]*side_2
        intensity, _ = trace(coords[:, 0]/radius, coords[:, 1]/radius, INCLINATION,
                             PA, *shell.geometry, scale*masses/(1+GAS_TO_DUST), opacity,
                             source, depth, steps, 224)
        sums.append(np.einsum("p,pwm->wm", (np.outer(weight, weight)/4).ravel(), intensity)
                    * area * INTENSITY_TO_JY_ARCSEC2)
    return np.stack(sums)


def verify_band_maps(shell, source, opacity, masses, depth, wavelength, saved):
    """Compare the rebuilt transfer at the original raster pixels, pre-convolution."""
    ii = np.searchsorted(wavelength, BANDS)
    east, north = np.meshgrid(saved["east_arcsec"], saved["north_arcsec"])
    # Use neighboring and interior pixels spanning both local aperture footprints.
    use = (east > 2.6) & (east < 5.5) & (north > -4.6) & (north < 1.5)
    radius = shell.radius/(DISTANCE_PC*AU)
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius)
    intensity, _ = trace(east[use]/radius, north[use]/radius, INCLINATION, PA, *shell.geometry,
                         scale*masses/(1+GAS_TO_DUST), opacity[ii], source[:, :, ii, :],
                         depth, 68, 112)
    old = saved["maps_jy_arcsec2"][use]
    new = intensity*INTENSITY_TO_JY_ARCSEC2
    return float(np.max(np.abs(new-old).sum(axis=0)/old.sum(axis=0)))


def extract(folder, shell, wavelength, order):
    info = json.loads((folder/"summary.json").read_text())
    with np.load(folder/"maps_and_temperature.npz") as saved:
        masses = saved["total_mass_msun"]
        depth = saved["fractional_depth"]
        latitude = np.deg2rad(saved["latitude_deg"])
        t = (saved["component_temperature_K"] if "component_temperature_K" in saved
             else saved["temperature_K"][None, ...])
        view, _, _, _ = cavity_geometry(shell, latitude, 24, 64)
        source, extinction = reconstruct_source(shell, wavelength, depth, latitude, t, masses,
                                                 info["slab_cells"], info["diffuse_direction_cosine"], view,
                                                 info.get("grain_quadrature_radii_um"),
                                                 info.get("grain_quadrature_mass_weights"),
                                                 secondary_temperature=info.get("secondary_temperature_K", 30000.),
                                                 secondary_luminosity_fraction=info.get(
                                                     "secondary_luminosity_fraction", 0.))
        raster_error = verify_band_maps(shell, source, extinction, masses, depth, wavelength, saved)
    print(f"{folder.name}: saved raster check {100*raster_error:.3g}% weighted L1", flush=True)
    flux = integrate_regions(shell, extinction, source, masses, depth, order, 136)
    subset = np.searchsorted(wavelength, [7., 10.3, 18., 40., 100.])
    refined = integrate_regions(shell, extinction[subset], source[:, :, subset, :],
                                masses, depth, 2*order, 272)
    difference = refined/flux[:, subset, :] - 1
    return masses, flux, {"saved_band_map_weighted_l1": raster_error,
                          "max_refined_aperture_fractional_change": float(np.max(abs(difference)))}


def plot_region_spectra(directory, wave, masses, small, mixed):
    """Overlay Smith's mean intensities and the model aperture means."""
    observations = [np.loadtxt(SMITH_DATA/name, delimiter=",") for name in SMITH_REGION_FILES]
    areas = abs(np.linalg.det(APERTURES[:, [1, 3]] - APERTURES[:, :1]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True, sharey=True)
    legend = []
    for j, values in enumerate((small, mixed)):
        for i, ax in enumerate(axes[j]):
            for k, total in enumerate(masses):
                line, = ax.loglog(wave, values[i, :, k]/areas[i], label=f"{total:g} $M_\\odot$")
                if i == j == 0:
                    legend.append(line)
            markers = ax.scatter(*observations[i].T, marker="o", s=28,
                                 facecolors="white", edgecolors="black", linewidths=1.1,
                                 zorder=5, label="Smith et al. (2003)")
            if i == j == 0:
                legend.append(markers)
            if i == 0:
                x, y = AREA1_UPPER_LIMIT
                ax.scatter(x, y, c="black", marker="v", s=28, zorder=5)
            grain_label = "Small grains" if not j else "50% at 1 μm"
            ax.text(.96, .94, f"Area {i+1} · {grain_label}", ha="right", va="top",
                    transform=ax.transAxes)
            ax.set_xlim(4.5, wave[-1])
            ax.grid(alpha=.22)
            if not i:
                ax.set_ylabel("Mean intensity (Jy arcsec⁻²)")
            if j:
                ax.set_xlabel("Wavelength (μm)")
    fig.legend(handles=legend, loc="outside upper center", ncol=len(legend), frameon=False)
    fig.savefig(directory/"smith_region_spectra.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=PROFILES)
    parser.add_argument("--order", type=int, default=36)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shell = SmithShell(args.profiles)
    wave = np.unique(np.r_[np.geomspace(4.8, 200, 135), BANDS, 7., 24.5, 40., 100.])
    masses, small, qa_small = extract(args.small, shell, wave, args.order)
    mixed_masses, mixed, qa_mixed = extract(args.mixed, shell, wave, args.order)
    np.testing.assert_array_equal(masses, mixed_masses)
    plot_region_spectra(args.output, wave, masses, small, mixed)

    headers = ["wavelength_um"]
    columns = [wave]
    for label, values in (("small", small), ("mixed", mixed)):
        for i in range(len(APERTURES)):
            for k, total in enumerate(masses):
                headers.append(f"{label}_area{i+1}_{total:g}Msun_Jy")
                columns.append(values[i, :, k])
    np.savetxt(args.output/"smith_region_spectra.csv", np.column_stack(columns),
               delimiter=",", header=",".join(headers), comments="")
    (args.output/"summary.json").write_text(json.dumps(
        {"small": qa_small, "mixed": qa_mixed, "aperture_order": args.order,
         "area_1_and_2_vertices_east_north_arcsec": APERTURES.tolist()}, indent=2)+"\n")


if __name__ == "__main__":
    main()
