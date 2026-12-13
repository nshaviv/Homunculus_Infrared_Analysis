"""Estimate a warm dusty cloud and ionized free–free skin inside the Homunculus."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch
from scipy.integrate import quad
from scipy.optimize import brentq, root

from compare_homunculus_power_laws import interpolate
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell
from hot_core_spectrum import transmission
from model_homunculus import INCLINATION, INTENSITY_TO_JY_ARCSEC2, OBSERVED, PA, PROFILES
from solve_slab import AU, C, DISTANCE_PC, H, K, L_STAR, L_SUN, SIGMA_SB, T_STAR, distribution_opacity, planck, plt

PC = 3.08567758149e18
M_PROTON = 1.67262192369e-24
EV = 1.602176634e-12
AREA_PER_ARCSEC2 = (DISTANCE_PC*AU)**2
CASE_B_10000K = 2.59e-13


def gaunt_radio(nu, temperature):
    """Draine's low-photon-energy thermal free–free Gaunt approximation, H II."""
    return np.logaddexp(5.960 - np.sqrt(3)/np.pi*np.log(nu/1e9*(temperature/1e4)**-1.5), 1.)


def freefree_opacity_coefficient(wave, temperature):
    """Absorption per n_e n_p in cgs; use only at hν much less than kT."""
    nu = C*1e4/np.asarray(wave)
    return (3.692e8*temperature**-.5*nu**-3*(-np.expm1(-H*nu/(K*temperature)))
            * gaunt_radio(nu, temperature))


def gas_requirements(target, temperature, thin_through_um, length_au):
    k500, kedge = freefree_opacity_coefficient([500, thin_through_um], temperature)
    tau500 = .1*k500/kedge
    brightness = INTENSITY_TO_JY_ARCSEC2*planck(np.array([C*1e4/500]), temperature).item()
    area = target/(brightness*(-np.expm1(-tau500)))
    column_em = tau500/k500
    depth = length_au*AU
    density = np.sqrt(column_em/depth)
    mass = 1.4*M_PROTON*density*area*AREA_PER_ARCSEC2*depth/MSUN
    volume_em = column_em*area*AREA_PER_ARCSEC2
    return {
        "temperature_K": temperature, "thin_through_um": thin_through_um,
        "tau500": tau500, "minimum_projected_area_arcsec2": area,
        "line_emission_measure_pc_cm6": column_em/PC, "electron_density_cm3": density,
        "ionized_mass_Msun_including_He": mass, "volume_emission_measure_cm3": volume_em,
    }


def ionizing_photons(luminosity, temperature):
    """Blackbody hydrogen-ionizing photons per second, before attenuation."""
    x0 = 13.6*EV/(K*temperature)
    return luminosity/(K*temperature)*15/np.pi**4 * quad(
        lambda x: x*x/np.expm1(x), x0, max(120., x0+30))[0]


def figure(shell, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    phi = np.linspace(0, 2*np.pi, 721)
    latitude = np.arcsin(abs(np.cos(phi-INCLINATION)))
    v = shell.velocity(latitude)
    rin = v*AGE_IN*YEAR/(DISTANCE_PC*AU)
    rout = v*AGE_OUT*YEAR/(DISTANCE_PC*AU)
    for radius, color in ((rout, "#b9c8d2"), (rin, "white")):
        left.fill(radius*np.sin(phi), radius*np.cos(phi), color=color, edgecolor="#58778c", lw=1.)
    left.scatter(0, 0, marker="*", s=65, c="#d49023", zorder=4)
    left.plot([-1.45, 1.45, 1.45, -1.45, -1.45], [-1.45, -1.45, 1.45, 1.45, -1.45],
              color=".4", lw=.9, ls="--")
    left.annotate("Inner region\n(enlarged at right)", xy=(1.45, 0), xytext=(2.5, -2.55),
                  fontsize=9, arrowprops={"arrowstyle": "-", "color": ".35"})
    left.annotate("Observer", xy=(8.4, 8.8), xytext=(8.4, 6.1), ha="center",
                  arrowprops={"arrowstyle": "->", "color": ".25"})
    left.text(-9, -8, "Homunculus walls", fontsize=10, color="#385368")
    left.set(xlim=(-10.4, 10.4), ylim=(-10.4, 10.4), aspect="equal",
             xlabel="Projected offset along the lobe axis (″)",
             ylabel="Line-of-sight distance toward observer (″)")
    right.scatter(-1.1, -.1, marker="*", s=190, c="#d49023", zorder=4)
    right.text(-1.1, -.42, "Eta Car", ha="center")
    for x, y, angle in ((.3, .54, -20), (.59, .18, -29), (.82, -.17, -35)):
        right.add_patch(Ellipse((x-.065, y+.15), .46, .27, angle=angle,
                                fc="#8cd2d6", ec="#2e868d", lw=1))
        right.add_patch(Ellipse((x, y), .41, .24, angle=angle,
                                fc="#bd815a", ec="#704b35", lw=1))
    for y in (.23, .47):
        right.add_patch(FancyArrowPatch((-0.94, -.01), (.17, y), arrowstyle="-|>",
                                        mutation_scale=10, color="#d49023", ls="--"))
    right.annotate("Ionizing photons", (-.69, .22), (-1.10, .51), fontsize=9)
    right.annotate("Ionized skin / inner wind\nfree–free, $T_e\\sim10^4$ K", (.43, .60), (.12, 1.12),
                   fontsize=10, color="#205d66", arrowprops={"arrowstyle": "-", "color": "#205d66"})
    right.annotate("Opaque dusty knots\nmid-IR surfaces, ∼470 K", (.78, -.22), (.24, -.89),
                   fontsize=10, color="#704b35", arrowprops={"arrowstyle": "-", "color": "#704b35"})
    right.text(-.55, -.61, "∼1″ from the star", fontsize=9)
    right.plot([-.85, .6], [-.54, -.54], color=".5", lw=.7, marker="|", markevery=[0, 1])
    right.annotate("Toward outer wall\nand observer", (1.37, 1.1), (1.37, .57),
                   fontsize=9, ha="center", arrowprops={"arrowstyle": "->", "color": ".3"})
    right.set(xlim=(-1.45, 1.98), ylim=(-1.05, 1.47), aspect="equal")
    right.axis("off")
    fig.savefig(output/"inner_cloud_and_ionized_skin.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="hot-core output directory")
    args = parser.parse_args()
    baseline = np.genfromtxt(args.directory/"hot_core_spectrum.csv", delimiter=",", names=True)
    morris = np.genfromtxt(args.directory.parent/"morris2017_figure7_continuum.csv",
                           delimiter=",", names=True, dtype=None, encoding="utf-8")
    observed = np.loadtxt(OBSERVED, delimiter=",", skiprows=1)
    observed = observed[np.argsort(observed[:, 0])]
    observed[:, 1] *= 1e23
    wave = np.array([7., 18., 500., 650., 1000.])
    nu = C*1e4/wave
    _, _, comp, sca = distribution_opacity(wave, 3., 12)
    abs_opacity = comp.sum(axis=0)
    cloud_tau = 3*abs_opacity/abs_opacity[0]
    dust = interpolate(wave, baseline["wavelength_um"], baseline["shell_jy"])
    requested = interpolate(wave[:2], *observed.T) - dust[:2]
    shell = SmithShell(PROFILES)
    position = (np.sin(PA), np.cos(PA), 0.)

    def cloud(area, temperature):
        foreground = transmission(shell, area, abs_opacity + sca, 8., 24, position)
        return (area*INTENSITY_TO_JY_ARCSEC2*planck(nu, temperature)*
                (-np.expm1(-cloud_tau))*foreground)

    fit = root(lambda x: np.log(cloud(*np.exp(x))[:2]/requested), np.log([.6, 450.]))
    if not fit.success:
        raise RuntimeError(f"Cloud color fit failed: {fit.message}")
    area, temperature = np.exp(fit.x)
    cloud_flux = cloud(area, temperature)
    observed_submm = interpolate(wave[2:4], morris["wavelength_um"], morris["continuum_jy"])
    residual = observed_submm - dust[2:4] - cloud_flux[2:4]
    gas = [gas_requirements(residual[0], t, limit, 1000.) for t in (800., 10000.)
           for limit in (500., 1000.)]
    gas_hot = gas[-1]
    ionizing_rate = CASE_B_10000K*gas_hot["volume_emission_measure_cm3"]
    primary_q = ionizing_photons(L_STAR, T_STAR)
    g = freefree_opacity_coefficient(wave[2:], 10000.)
    b_gas = INTENSITY_TO_JY_ARCSEC2*planck(nu[2:], 10000.)
    gas_curve = (gas_hot["minimum_projected_area_arcsec2"]*INTENSITY_TO_JY_ARCSEC2*
                 planck(nu[2:], 10000.)*(-np.expm1(-gas_hot["tau500"]*g/g[0])))
    tau_two_point = brentq(
        lambda tau: b_gas[1]/b_gas[0]*np.expm1(-tau*g[1]/g[0])/np.expm1(-tau)
        - residual[1]/residual[0], 1e-6, 20.)
    (args.directory/"inner_cloud_and_ionized_skin.json").write_text(json.dumps({
        "reference_shell_mass_Msun": 8., "reference_shell_p": 3.,
        "depth_for_density_and_mass_AU": 1000., "cloud_area_arcsec2": area, "cloud_temperature_K": temperature,
        "diagnostic_wavelengths_um": wave.tolist(), "cloud_absorption_depth": cloud_tau.tolist(),
        "cloud_transmitted_flux_Jy": cloud_flux.tolist(),
        "cloud_blackbody_one_face_equivalent_Lsun": SIGMA_SB*temperature**4*area*AREA_PER_ARCSEC2/L_SUN,
        "submm_observed_Jy_at_500_650": observed_submm.tolist(), "submm_gas_residual_Jy_at_500_650": residual.tolist(),
        "gas_cases": gas, "Q_required_10000K_s-1": ionizing_rate, "primary_blackbody_Q_s-1": primary_q,
        "hot_gas_plus_cloud_plus_shell_Jy_at_500_650_1000": (gas_curve+cloud_flux[2:]+dust[2:]).tolist(),
        "partly_thick_10000K_two_point_fit": {
            "tau500": tau_two_point, "tau_1mm": tau_two_point*g[-1]/g[0],
            "projected_area_arcsec2": residual[0]/(b_gas[0]*(-np.expm1(-tau_two_point))),
        },
    }, indent=2)+"\n")
    figure(shell, args.directory)


if __name__ == "__main__":
    main()
