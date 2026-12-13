"""Solve small-grain illumination, equilibrium, and synthetic IR observations."""

import argparse
import json
from pathlib import Path

from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter

from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, cavity_rays, trace
from solve_slab import (
    AU, C, DISTANCE_PC, L_SUN, L_STAR, Slab, distribution_opacity, opacity, planck, plt,
    single_size_opacity,
)

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "Homunculus_Infrared_Analysis-alona-paper-2026-11-25"
PROFILES = HERE.parent.parent / "Homunculus_Infrared_Analysis/homunculus-IR-smith/profiles.csv"
OBSERVED = ARCHIVE / "homunculus_obs_flux_cgs.csv"
MASSES = np.array([1., 2., 4., 8., 16.])
GAS_TO_DUST = 100.
BANDS = np.array([8.8, 10.3, 12.5, 18.0])
INCLINATION = np.deg2rad(41.)
PA = np.deg2rad(130.)
ARCSEC_PER_RAD = 180 * 3600 / np.pi
INTENSITY_TO_JY_ARCSEC2 = 1e23 / ARCSEC_PER_RAD**2
SMITH_CONTOURS = [
    [25, 50, 85, 125, 190, 250, 320, 500, 700, 1000, 1300, 1700, 2500, 5000],
    [65, 100, 150, 220, 300, 390, 500, 620, 850, 1150, 1500, 1900, 2400, 2700, 3000, 4500, 7000],
    [50, 70, 100, 140, 170, 210, 310, 410, 510, 620, 750, 870, 1000, 1300, 1700, 2100, 2550, 3000, 4500, 6000],
    [30, 60, 120, 200, 250, 300, 375, 450, 520, 590, 750, 870, 970, 1050, 1200, 1350, 1450, 1550, 1700, 2000, 2500, 3200],
]


def solve_models(shell, latitude, wave, ka, ks, render_index, depth, cells, masses, diffuse_mu,
                 view, area, tolerance, component_absorption=None, mass_weights=None, *,
                 secondary_temperature=30000., secondary_luminosity=0., phase_covering=None,
                 slab_layers=None, return_cavity=False, column_factors=1.):
    radius, mu, column = shell.slabs(latitude)
    grid = (len(latitude),len(masses))
    columns = column[:,None]*np.broadcast_to(column_factors,grid)*masses/(1+GAS_TO_DUST)
    ka = np.broadcast_to(ka, (*grid, len(wave)))
    ks = np.broadcast_to(ks, ka.shape)
    if component_absorption is not None:
        component_absorption = np.broadcast_to(
            component_absorption, (*grid, *np.shape(component_absorption)[-2:]))
    if mass_weights is not None:
        mass_weights = np.broadcast_to(mass_weights, (*grid, np.shape(mass_weights)[-1]))
    shape = (len(latitude), len(depth), len(masses))
    temperature = np.empty(shape)
    source = np.empty((*shape[:2], len(render_index), len(masses)))
    components = 1 if component_absorption is None else component_absorption.shape[-2]
    if slab_layers is not None:
        if component_absorption is None or mass_weights is not None or cells % 4:
            raise ValueError("Layered slabs require grain opacities, a multiple of four cells, and no fixed mass weights.")
        if len(slab_layers) != len(masses):
            raise ValueError("Specify the layered structure for each wall branch.")
    cell_temperature = np.full((components, len(latitude), 2*(cells//2), len(masses)), 150.)
    component_temperature = np.empty((components, *shape))
    outgoing = np.zeros((2, len(latitude), len(wave), len(masses)))
    independent = np.empty_like(outgoing[0])
    escape_bolometric = np.empty((len(latitude), len(masses)))
    thermal_bolometric = np.empty_like(escape_bolometric)
    nu = C*1e4/wave
    total_luminosity = L_STAR + secondary_luminosity
    local_closure, equilibrium_residual = 0., 0.
    if phase_covering is not None:
        phase_covering = np.asarray(phase_covering)
        if (phase_covering.shape not in ((len(masses),), (len(latitude), len(masses)))
                or not np.allclose(phase_covering.sum(axis=-1), 1.) or np.any(phase_covering < 0)):
            raise ValueError("Phase covering weights must be nonnegative and sum to one.")

    def incoming_flux():
        if phase_covering is None:
            return np.einsum("ij,ajwm->aiwm", view, outgoing, optimize=True)
        covering = np.broadcast_to(phase_covering, (len(latitude), len(masses)))
        mixed = np.einsum("ij,ajwm,jm->aiw", view, outgoing, covering, optimize=True)
        return np.broadcast_to(mixed[..., None], outgoing.shape)

    for iteration in range(1, 61):
        incoming = incoming_flux()
        for i in range(len(latitude)):
            for j in range(len(masses)):
                dust_column = columns[i,j]
                absorption, scattering = ka[i,j], ks[i,j]
                grains = None if component_absorption is None else component_absorption[i,j]
                column_edges = None
                if slab_layers is not None and slab_layers[j] is not None:
                    inner_fraction, outer_absorption, outer_scattering = slab_layers[j]
                    if not 0. < inner_fraction < 1.:
                        raise ValueError("Layer column fractions must be positive.")
                    half = .5*np.linspace(0., 1., cells//4+1)**3.5
                    local_edges = np.r_[half, 1-half[-2::-1]]
                    column_edges = dust_column*np.r_[inner_fraction*local_edges,
                                                     inner_fraction+(1-inner_fraction)*local_edges[1:]]
                    layer = np.arange(cells) >= cells//2
                    outer_absorption = np.asarray(outer_absorption)
                    grains = np.where(layer[None,:,None], outer_absorption[:,None,:], grains[:,None,:])
                    absorption = grains.sum(axis=0)
                    scattering = np.where(layer[:,None], outer_scattering, scattering)
                slab = Slab(wave, absorption, scattering, dust_column, cells, 3.5, radius[i]/(DISTANCE_PC*AU),
                             stellar_mu=mu[i], diffuse_mu=diffuse_mu, secondary_temperature=secondary_temperature,
                             secondary_luminosity=secondary_luminosity, column_edges=column_edges)
                boundary = dict(inner_stellar_flux=incoming[0, i, :, j],
                                inner_thermal_flux=incoming[1, i, :, j])
                s = render_index
                if component_absorption is None:
                    result = slab.solve(newton=True, initial_temperature=cell_temperature[0, i, :, j],
                                        **boundary)
                    local_temperatures = result["temperature"][None, :]
                    black = planck(slab.nu[s], result["temperature"])
                else:
                    result = slab.solve_mixture(grains, cell_temperature[:, i, :, j],
                                                **boundary)
                    local_temperatures = result["temperature"]
                    black = result["effective_black"][:, s]
                cell_temperature[:, i, :, j] = local_temperatures
                local_closure = max(local_closure, abs(result["closure"]))
                equilibrium_residual = max(equilibrium_residual, result["local_equilibrium_error"])
                outgoing[0, i, :, j] = result["stellar_reflected"]
                outgoing[1, i, :, j] = result["thermal_inner"]
                escape_bolometric[i, j] = sum(result["power"][[1, 3, 4]])
                thermal_bolometric[i, j] = sum(result["power"][:2])
                # For rho proportional to r^-2, normalized column is linear in 1/r.
                fraction = slab.centers/dust_column
                geom_depth = AGE_IN*fraction/(AGE_OUT - (AGE_OUT - AGE_IN)*fraction)
                for k, values in enumerate(local_temperatures):
                    component_temperature[k, i, :, j] = np.interp(depth, geom_depth, values)
                profile = component_temperature[:, i, :, j]
                temperature[i, :, j] = (profile[0] if mass_weights is None
                                           else (mass_weights[i,j] @ profile**4)**.25)
                local_source = (
                    slab.epsilon[..., s]*black
                    + slab.albedo[..., s]*(result["thermal_mean_intensity"][:, s]
                                      + result["stellar_mean_intensity"][:, s])
                )
                for w, values in enumerate(local_source.T):
                    source[i, :, w, j] = np.interp(depth, geom_depth, values)
        if iteration == 1:
            independent[:] = outgoing[1]
            independent_thermal = thermal_bolometric.copy()
            independent_temp = temperature.copy()
        update = incoming_flux()
        energy_change = trapezoid(abs(update - incoming), nu, axis=2).sum(axis=0)
        residual = (area @ energy_change)/total_luminosity
        print(f"Cavity iteration {iteration:2d}: max change / L_star = {residual.max():.3g}", flush=True)
        if residual.max() < tolerance:
            break
    else:
        raise RuntimeError("The shell cavity iteration did not converge.")
    if np.any(view):
        escape_fraction = (area @ escape_bolometric)/total_luminosity
    else:
        escape_fraction = None
    mixed_escape = None
    if phase_covering is not None:
        mixed_escape = float(area @ np.sum(escape_bolometric*phase_covering, axis=1)/total_luminosity)
    diagnostics = {
        "cavity_iterations": iteration, "cavity_residual_fraction_of_lstar": residual.tolist(),
        "global_two_stream_escape_fraction_of_lstar": None if escape_fraction is None else escape_fraction.tolist(),
        "max_abs_slab_energy_residual": local_closure,
        "max_relative_local_equilibrium_residual": equilibrium_residual,
        "mixed_global_escape_fraction_of_lstar": mixed_escape,
    }
    if return_cavity:
        coverage = np.broadcast_to(phase_covering,(len(latitude),len(masses)))
        diagnostics["cavity_outgoing_flux"] = np.einsum("alwm,lm->alw",outgoing,coverage)
    return temperature, component_temperature, source, independent, independent_thermal, independent_temp, diagnostics


def cavity_geometry(shell, latitude, n_mu, n_phi):
    radius, mu, _ = shell.slabs(latitude)
    area = 4*np.pi*radius**2*np.cos(latitude)/mu * (latitude[1]-latitude[0])
    area[0] *= .5
    area[-1] = 0.
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius)
    columns, raw = cavity_rays(latitude, mu, *shell.geometry, scale, n_mu, n_phi)
    if raw.sum(axis=1).min() < .95:
        raise RuntimeError("Too many rays missed the enclosing inner wall.")
    # Enforce reciprocity and conservation for a closed diffuse cavity. Use
    # mid-shell areas to carry the same luminosity convention as the slab solves.
    exchange = area[:, None]*raw
    exchange = (exchange + exchange.T)/2
    # The polar endpoint has zero area; fold incidences to/from it into the
    # adjoining ring, while retaining its own sampled field for its temperature.
    exchange[-2, :-1] += exchange[-1, :-1]
    exchange[:-1, -2] += exchange[:-1, -1]
    exchange = exchange[:-1, :-1]
    for _ in range(250):
        row = exchange.sum(axis=1)
        correction = np.sqrt(area[:-1]/row)
        exchange *= correction[:, None]*correction[None, :]
        if np.max(abs(row/area[:-1] - 1)) < 1e-10:
            break
    else:
        raise RuntimeError("Could not balance the cavity exchange matrix.")
    view = np.zeros_like(raw)
    view[:-1, :-1] = exchange/area[:-1, None]
    view[-1] = raw[-1]/raw[-1].sum()
    return view, area, columns, float(np.max(abs(view - raw).sum(axis=1)))


def sky_grid(shell, pixels):
    radius = shell.radius/(DISTANCE_PC*AU)
    pixel_size = 2.06*radius/pixels
    axis = (np.arange(pixels) - (pixels-1)/2)*pixel_size
    return np.meshgrid(axis, axis), pixel_size, radius


def aperture(waves, east, north):
    angle = np.deg2rad(49.)
    long = abs(np.sin(angle)*east + np.cos(angle)*north)
    short = abs(np.cos(angle)*east - np.sin(angle)*north)
    long_size = np.select([waves < 12, waves < 29, waves <= 45.2], [20., 27., 33.], np.inf)
    short_size = np.select([waves < 27.5, waves <= 45.2], [14., 20.], np.inf)
    return (long[:, None] <= long_size/2) & (short[:, None] <= short_size/2)


def render(shell, wave, ka, source, depth, masses, pixels, steps, scan, store_maps=False):
    (east, north), pixel_size, radius = sky_grid(shell, pixels)
    east, north = east.ravel(), north.ravel()
    full = np.zeros((len(wave), len(masses)))
    nominal = np.zeros_like(full)
    scale = MSUN/((AGE_OUT - AGE_IN)*YEAR*shell.vmax*shell.radius)
    band_index = np.searchsorted(wave, BANDS) if store_maps else None
    images = np.empty((pixels*pixels, len(BANDS), len(masses))) if store_maps else None
    raster_column = 0.
    for start in range(0, len(east), 1024):
        section = slice(start, start + 1024)
        a, b = east[section], north[section]
        intensity, columns = trace(a/radius, b/radius, INCLINATION, PA, *shell.geometry,
                                   scale*masses/(1 + GAS_TO_DUST), ka, source, depth, steps, scan)
        raster_column += np.sum(columns)
        full += intensity.sum(axis=0)
        nominal += np.einsum("pw,pwm->wm", aperture(wave, a, b), intensity)
        if store_maps:
            images[section] = intensity[:, band_index, :]
    solid_angle = pixel_size**2*INTENSITY_TO_JY_ARCSEC2
    mass_integral = raster_column*scale*(pixel_size*DISTANCE_PC*AU)**2/MSUN
    if store_maps:
        images = images.reshape(pixels, pixels, len(BANDS), len(masses))*INTENSITY_TO_JY_ARCSEC2
    return full*solid_angle, nominal*solid_angle, images, pixel_size, mass_integral


def cavity_diagnostic(columns, wave, ka, masses, inner, thermal, area):
    nu = C*1e4/wave
    luminosity, absorbed, fractions = [], [], []
    for j, total in enumerate(masses):
        path = total*columns/(1 + GAS_TO_DUST)
        probability = np.array([np.mean(-np.expm1(-opacity*path), axis=1) for opacity in ka]).T
        absorbed_per_area = trapezoid(inner[:, :, j]*probability, nu, axis=1)
        absorbed.append(float(area @ absorbed_per_area)/L_SUN)
        luminosity.append(float(area @ thermal[:, j])/L_SUN)
        fractions.append(absorbed[-1]/luminosity[-1])
    return {"independent_slab_thermal_lsun": luminosity,
            "cavity_first_pass_absorbed_lsun": absorbed,
            "cavity_absorbed_fraction_of_slab_thermal": fractions}


def figure_temperature(output, masses, latitude, depth, temp):
    fig, axes = plt.subplots(1, len(masses), figsize=(14, 4), layout="constrained", squeeze=False)
    levels = np.geomspace(temp.min(), temp.max(), 80)
    isotherms = np.array([130, 150, 175, 200, 250, 300, 400, 500])
    latitude_deg = np.degrees(latitude)
    for j, (mass, ax) in enumerate(zip(masses, axes[0])):
        values = temp[:, :, j]
        panel = ax.contourf(depth, latitude_deg, values, levels=levels, norm=LogNorm(), cmap="inferno")
        visible = isotherms[(values.min() < isotherms) & (isotherms < values.max())]
        if visible.size:
            contours = ax.contour(depth, latitude_deg, values, levels=visible,
                                  colors="white", linewidths=.55, alpha=.7)
            label_levels, label_positions = [], []
            for level, segments in zip(contours.levels, contours.allsegs):
                if level not in (150, 200, 300):
                    continue
                points = np.concatenate(segments)
                scaled = points / [1, 90]
                margin = np.min(np.minimum(scaled, 1-scaled), axis=1)
                if margin.size and margin.max() > .055:
                    label_levels.append(level)
                    label_positions.append(points[margin.argmax()])
            if label_positions:
                ax.clabel(contours, levels=label_levels, manual=label_positions, fmt="%d", fontsize=7)
        ax.text(.96, .97, f"{mass:g} $M_\\odot$", ha="right", va="top", color="white", transform=ax.transAxes)
        ax.set(xlabel="Fractional depth", xlim=(0, 1), ylim=(0, 90))
        if j:
            ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("Latitude (°)")
    ticks = [value for value in (50, 75, 100, 125, 150, 225, 350, 500, 750)
             if levels[0] <= value <= levels[-1]]
    fig.colorbar(panel, ax=axes, label="Dust temperature (K)", ticks=ticks, format="%g")
    fig.savefig(output/"temperature_latitude_depth.png", dpi=190)
    plt.close(fig)


def figure_spectrum(output, masses, wave, observed, nominal):
    fig, (ax, ratio) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                    height_ratios=[2.3, 1], layout="constrained")
    ax.scatter(observed[:, 0], observed[:, 1], s=5, c="black", alpha=.65, label="Observed compilation")
    for j, mass in enumerate(masses):
        line, = ax.loglog(wave, nominal[:, j], label=f"{mass:g} $M_\\odot$")
        valid = (observed[:, 0] >= wave[0]) & (observed[:, 0] <= wave[-1])
        x, y = observed[valid].T
        prediction = np.interp(np.log(x), np.log(wave), np.log(nominal[:, j]))
        ratio.loglog(x, np.exp(prediction)/y, color=line.get_color(), lw=1.25)
    ax.set(ylabel="Flux density (Jy)", xlim=(wave[0], wave[-1]))
    ax.legend(ncol=2)
    ratio.axhline(1, color="0.45", ls="--")
    ratio.set(xlabel="Wavelength (μm)", ylabel="Model / observed")
    for panel in (ax, ratio):
        panel.grid(alpha=.2)
    fig.savefig(output/"integrated_ir_spectrum.png", dpi=200)
    plt.close(fig)


def figure_maps(output, masses, maps, pixel_size, draw=True):
    """Render the maps as filled grayscale isophotes in the style of Smith Figure 1."""
    psf_fwhm = 1.028 * BANDS * 1e-6/6.5*ARCSEC_PER_RAD
    smooth = np.empty_like(maps)
    for k, fwhm in enumerate(psf_fwhm):
        for j in range(len(masses)):
            smooth[:, :, k, j] = gaussian_filter(maps[:, :, k, j], fwhm/(np.sqrt(8*np.log(2))*pixel_size))
    if not draw:
        return smooth, psf_fwhm
    fig, axes = plt.subplots(len(masses), len(BANDS), figsize=(11, 13), layout="constrained", squeeze=False)
    edge = maps.shape[0]*pixel_size/2
    axis = (np.arange(maps.shape[0]) - (maps.shape[0]-1)/2)*pixel_size
    for k, band in enumerate(BANDS):
        levels = np.array(SMITH_CONTOURS[k])
        shades = np.linspace(.96, .10, len(levels)-1)
        cmap = ListedColormap(np.repeat(shades[:, None], 3, axis=1))
        cmap.set_over("black")
        norm = BoundaryNorm(levels, cmap.N)
        for j, mass in enumerate(masses):
            ax = axes[j, k]
            image = smooth[:, :, k, j]
            panel = ax.contourf(axis, axis, image, levels=levels, cmap=cmap, norm=norm, extend="max")
            visible = levels[(image.min() < levels) & (levels < image.max())]
            if visible.size:
                ax.contour(axis, axis, image, levels=visible, colors="0.2", linewidths=.25, alpha=.6)
            ax.plot(0, 0, '+', color="0.2", ms=4, mew=1.4)
            ax.plot(0, 0, '+', color="white", ms=4, mew=.65)
            ax.text(.04, .95, f"{band:g} μm · {mass:g} $M_\\odot$", va="top", color="#242424",
                    transform=ax.transAxes, fontsize=8)
            ax.set(xlim=(edge, -edge), ylim=(-edge, edge), aspect="equal",
                   xticks=[5, 0, -5], yticks=[-5, 0, 5])
            ax.tick_params(labelbottom=j == len(masses)-1, labelleft=k == 0)
            if j == len(masses)-1:
                ax.set_xlabel("East offset (″)")
            if k == 0:
                ax.set_ylabel("North offset (″)")
        ticks = levels[np.linspace(0, len(levels)-1, 5, dtype=int)]
        fig.colorbar(panel, ax=axes[:, k], location="bottom", shrink=.91, pad=.035,
                     ticks=ticks, label="Jy arcsec⁻²")
    fig.savefig(output/"smith_band_maps.png", dpi=190)
    plt.close(fig)
    return smooth, psf_fwhm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=PROFILES)
    parser.add_argument("--observed", type=Path, default=OBSERVED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--masses", type=float, nargs="+", default=MASSES)
    parser.add_argument("--latitudes", type=int, default=91)
    parser.add_argument("--cells", type=int, default=240)
    parser.add_argument("--wavelengths", type=int, default=520, help="bolometric heating grid size")
    parser.add_argument("--pixels", type=int, default=210)
    parser.add_argument("--steps", type=int, default=68)
    parser.add_argument("--scan", type=int, default=112)
    parser.add_argument("--diffuse-mu", type=float, default=1.)
    parser.add_argument("--cavity-tolerance", type=float, default=2e-4)
    parser.add_argument("--cavity-mu-samples", type=int, default=24)
    parser.add_argument("--cavity-phi-samples", type=int, default=64)
    parser.add_argument("--independent-slabs", action="store_true")
    grains = parser.add_mutually_exclusive_group()
    grains.add_argument("--half-1um", action="store_true",
                        help="put half the dust mass in astronomical silicate of radius 1 μm")
    grains.add_argument("--size-power", type=float, help="p for dN/da proportional to a^-p, 0.1–5 μm")
    parser.add_argument("--size-nodes", type=int, default=8)
    parser.add_argument("--data-only", action="store_true", help="save data without making figures")
    parser.add_argument("--secondary-temperature", type=float, default=30000.)
    parser.add_argument("--secondary-luminosity-fraction", type=float, default=0.,
                        help="secondary bolometric luminosity relative to the primary")
    parser.add_argument("--verify-rays", action="store_true")
    args = parser.parse_args()
    masses = np.asarray(args.masses)
    if np.any(~np.isfinite(masses)) or np.any(masses <= 0):
        parser.error("Masses must be finite and positive.")
    if args.latitudes < 3 or min(args.pixels, args.steps, args.scan, args.wavelengths,
                                args.cavity_mu_samples, args.cavity_phi_samples) < 2 or args.cells < 4:
        parser.error("At least two samples per axis and four slab cells are required.")
    if not 0 < args.cavity_tolerance < 1 or not 0 < args.diffuse_mu <= 1:
        parser.error("Use a positive cavity tolerance < 1 and a diffuse cosine in (0, 1].")
    if args.size_power is not None and (not np.isfinite(args.size_power) or args.size_nodes < 2):
        parser.error("Use a finite grain exponent and at least two size nodes.")
    if not (np.isfinite(args.secondary_temperature) and args.secondary_temperature > 0 and
            np.isfinite(args.secondary_luminosity_fraction) and args.secondary_luminosity_fraction >= 0):
        parser.error("Secondary temperature must be positive and its luminosity fraction nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    shell = SmithShell(args.profiles)
    latitude = np.linspace(0, np.pi/2, args.latitudes)
    depth = np.unique(np.r_[np.linspace(0, 1, 401), np.geomspace(1e-8, .03, 130),
                            1-np.geomspace(1e-8, .03, 130)])
    observed = np.loadtxt(args.observed, delimiter=",", skiprows=1)
    observed = observed[np.argsort(observed[:, 0])]
    observed[:, 1] *= 1e23
    # Keep both sides of each aperture transition in the sampled spectrum.
    render_wave = np.unique(np.r_[np.geomspace(4.8, 200, 135), BANDS, 7., 24.5, 40., 100.,
                                12., 27.5, 29., 45.2, 11.999, 27.499, 28.999, 45.201])
    heating_minimum = .025 if args.secondary_luminosity_fraction else .06
    wave = np.unique(np.r_[np.geomspace(heating_minimum, 1000, args.wavelengths), render_wave])[::-1]
    render_index = np.searchsorted(wave[::-1], render_wave)
    render_index = len(wave) - 1 - render_index
    radii, mass_weights, component_absorption = None, None, None
    if args.size_power is not None:
        radii, mass_weights, component_absorption, ks = distribution_opacity(
            wave, args.size_power, args.size_nodes)
        ka = component_absorption.sum(axis=0)
    else:
        ka, ks, _ = opacity(wave, .1, .2)
        if args.half_1um:
            large_ka, large_ks = single_size_opacity(wave, 1.)
            mass_weights = np.array([.5, .5])
            component_absorption = np.stack([.5*ka, .5*large_ka])
            ka = component_absorption.sum(axis=0)
            ks = .5*(ks + large_ks)
    view, area, columns, view_correction = cavity_geometry(
        shell, latitude, args.cavity_mu_samples, args.cavity_phi_samples)
    if args.independent_slabs:
        view[:] = 0
    temp, component_temp, source, inner, thermal, independent_temp, diagnostics = solve_models(
        shell, latitude, wave, ka, ks, render_index, depth, args.cells, masses,
        args.diffuse_mu, view, area, args.cavity_tolerance, component_absorption, mass_weights,
        secondary_temperature=args.secondary_temperature,
        secondary_luminosity=L_STAR*args.secondary_luminosity_fraction)
    print("Tracing observer rays", flush=True)
    full, nominal, maps, pixel_size, mass_check = render(
        shell, render_wave, (ka+ks)[render_index], source, depth, masses,
        args.pixels, args.steps, args.scan, store_maps=True)
    summary = cavity_diagnostic(columns, wave, ka, masses, inner, thermal, area)
    summary.update(diagnostics)
    radius, mu, column = shell.slabs(latitude)
    summary.update({
        "masses_msun": masses.tolist(), "gas_to_dust": GAS_TO_DUST,
        "dust_mass_fraction_at_1um_radius": .5 if args.half_1um else 0.,
        "grain_number_power_index": args.size_power,
        "grain_quadrature_radii_um": None if radii is None else radii.tolist(),
        "grain_quadrature_mass_weights": None if mass_weights is None else mass_weights.tolist(),
        "pixels": args.pixels, "steps_per_ray_segment": args.steps, "ray_boundary_scan": args.scan,
        "latitude_nodes": args.latitudes, "slab_cells": args.cells,
        "bolometric_wavelength_points": len(wave), "diffuse_direction_cosine": args.diffuse_mu,
        "incidence_cosine_range": [float(mu.min()), float(mu.max())],
        "model_angular_radius_arcsec": shell.radius/(DISTANCE_PC*AU),
        "raster_mass_fraction": float(mass_check),
        "cavity_max_view_factor_l1_correction": view_correction,
        "tau40_normal_per_msun_range": (np.array([column.min(), column.max()]) *
                                       ka[wave == 40].item()/(1 + GAS_TO_DUST)).tolist(),
        "star_luminosity_lsun": L_STAR/L_SUN*(1 + args.secondary_luminosity_fraction),
        "secondary_temperature_K": args.secondary_temperature,
        "secondary_luminosity_fraction": args.secondary_luminosity_fraction,
        "temperature_min_max_K": np.array([temp.min(axis=(0, 1)), temp.max(axis=(0, 1))]).T.tolist(),
        "independent_temperature_min_max_K": np.array(
            [independent_temp.min(axis=(0, 1)), independent_temp.max(axis=(0, 1))]).T.tolist(),
        "wavelength_diagnostics_um": [7., 8.8, 10.3, 12.5, 18., 24.5, 40., 100.],
    })
    use = np.searchsorted(render_wave, summary["wavelength_diagnostics_um"])
    summary["nominal_flux_jy_at_diagnostic_wavelengths"] = nominal[use].tolist()
    summary["full_flux_jy_at_diagnostic_wavelengths"] = full[use].tolist()
    summary["observed_jy_at_diagnostic_wavelengths"] = np.exp(np.interp(
        np.log(render_wave[use]), np.log(observed[:, 0]), np.log(observed[:, 1]))).tolist()
    if args.verify_rays:
        print("Refining observer rays at key wavelengths", flush=True)
        refined = render(shell, render_wave[use], (ka+ks)[render_index[use]], source[:, :, use, :],
                         depth, masses, int(args.pixels*1.5), args.steps*2, args.scan*2)
        summary["refined_ray_mass_fraction"] = float(refined[-1])
        summary["refined_relative_full_flux_change"] = (refined[0]/full[use]-1).tolist()
        summary["refined_relative_nominal_flux_change"] = (refined[1]/nominal[use]-1).tolist()
    if not args.data_only:
        figure_temperature(args.output, masses, latitude, depth, temp)
        figure_spectrum(args.output, masses, render_wave, observed, nominal)
    smooth, psf = figure_maps(args.output, masses, maps, pixel_size, draw=not args.data_only)
    summary["gaussian_psf_fwhm_arcsec"] = psf.tolist()
    np.savez_compressed(args.output/"maps_and_temperature.npz", total_mass_msun=masses,
                        latitude_deg=np.degrees(latitude), fractional_depth=depth, temperature_K=temp,
                        independent_temperature_K=independent_temp,
                        component_temperature_K=component_temp,
                        band_um=BANDS, maps_jy_arcsec2=maps, convolved_maps_jy_arcsec2=smooth,
                        pixel_arcsec=pixel_size, east_arcsec=(np.arange(args.pixels)-(args.pixels-1)/2)*pixel_size,
                        north_arcsec=(np.arange(args.pixels)-(args.pixels-1)/2)*pixel_size)
    header = ["wavelength_um"] + [f"{kind}_{m:g}Msun_Jy" for kind in ("nominal", "full") for m in masses]
    np.savetxt(args.output/"integrated_ir_spectrum.csv", np.c_[render_wave, nominal, full],
               delimiter=",", header=",".join(header), comments="")
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
