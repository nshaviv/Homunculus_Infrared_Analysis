"""Non-gray two-stream equilibrium of an externally illuminated dust slab."""

import hashlib
import json
from pathlib import Path

import matplotlib
import miepython
import numpy as np
from scipy.sparse.linalg import LinearOperator, lgmres

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
OPTICAL = HERE / "data/eps_Sil"
C, H, K = 2.99792458e10, 6.62607015e-27, 1.380649e-16
SIGMA_SB, L_SUN, AU = 5.670374419e-5, 3.828e33, 1.495978707e13
T_STAR, L_STAR, DISTANCE_PC = 18000, 5e6 * L_SUN, 2300
MU = 1 / np.sqrt(3.0)
DISTANCE_ARCSEC = 2.0
SAMPLE_WAVE = np.array([0.2, 0.55, 2, 5, 8, 10, 18, 25, 30, 40, 60, 100, 200, 400.0])


def planck(frequency, temperature):
    x = H * frequency / (K * np.asarray(temperature)[..., None])
    return 2 * H * frequency**3 / C**2 / np.expm1(np.minimum(x, 700))


def opacity(wave, minimum_radius=10, maximum_radius=20):
    """Astronomical-silicate opacity with log-uniform dust mass over grain radius."""
    optical = np.loadtxt(OPTICAL, skiprows=6)
    optical = optical[np.argsort(optical[:, 0])]
    n = 1 + np.interp(wave, optical[:, 0], optical[:, 3])
    k = np.interp(wave, optical[:, 0], optical[:, 4])
    radii = np.geomspace(minimum_radius, maximum_radius, 11)
    absorption, scattering, scattering_g = [], [], []
    for radius in radii:
        qext, qsca, _, g = miepython.efficiencies_mx(n - 1j * k, 2 * np.pi * radius / wave)
        convert = 3 / (4 * 3.2 * radius * 1e-4)
        absorption.append((qext - qsca) * convert)
        scattering.append(qsca * convert)
        scattering_g.append(qsca * g * convert)

    def average(values):
        return np.trapezoid(values, np.log(radii), axis=0) / np.log(maximum_radius / minimum_radius)

    ka, ks = average(absorption), average(scattering)
    if not (np.all(ka > 0) and np.all(ks >= 0)):
        raise RuntimeError("Mie calculation yielded nonphysical opacity.")
    return ka, ks, average(scattering_g) / ks


def attenuation_average(x):
    """Cell average of exp(-t) over an optical path x, including x=0."""
    return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)


class Slab:
    def __init__(self, wave, absorption, scattering, column, cells, depth_grade=1.7,
                 separation_arcsec=DISTANCE_ARCSEC):
        self.wave = wave
        self.nu = C * 1e4 / wave
        self.ka = absorption
        kt = absorption + scattering
        self.weights = np.r_[
            self.nu[1] - self.nu[0], self.nu[2:] - self.nu[:-2],
            self.nu[-1] - self.nu[-2],
        ] / 2
        self.energy_weights = absorption * self.weights
        self.column = column
        half_axis = 0.5 * np.linspace(0, 1, cells // 2 + 1)**depth_grade
        self.edges = column * np.r_[half_axis, 1 - half_axis[-2::-1]]
        self.dm = np.diff(self.edges)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.dtau = self.dm[:, None] * kt
        self.epsilon = absorption / kt
        self.albedo = scattering / kt
        depths = self.edges[:, None] * kt
        radius = separation_arcsec * DISTANCE_PC * AU
        self.stellar = L_STAR / (4 * np.pi * radius**2) * (
            np.pi * planck(self.nu, T_STAR) / (SIGMA_SB * T_STAR**4)
        )
        self.beam_out = self.stellar * np.exp(-depths[-1])
        self.direct = (
            self.stellar / (4 * np.pi) * np.exp(-depths[:-1])
            * attenuation_average(self.dtau)
        )
        x = self.dtau / MU
        self.transmission = np.exp(-x)
        one_minus = -np.expm1(-x)
        self.average = attenuation_average(x)
        # Use a series for 1-(1-exp(-x))/x in very thin cells.
        self.avg_emission = np.where(x < 1e-4, x * (0.5 - x / 6 + x**2 / 24), 1 - self.average)
        self.local_denom = self.epsilon + self.albedo * self.average
        self.source_to_edges = one_minus / self.local_denom
        self.reflection = self.source_to_edges * self.albedo * self.average / 2
        self.through = self.transmission + self.reflection
        self.diagonal = self.avg_emission * self.epsilon / self.local_denom
        # Adding from the outer boundary: a cell plus everything beyond it
        # has reflection R, independent of the internal emissivity.
        self.reflect_stack = np.zeros((len(self.dm) + 1, len(wave)))
        self.add_denom = np.empty_like(self.dtau)
        for i in range(len(self.dm) - 1, -1, -1):
            downstream = self.reflect_stack[i + 1]
            self.add_denom[i] = 1 - self.reflection[i] * downstream
            self.reflect_stack[i] = self.reflection[i] + self.through[i]**2 * downstream / self.add_denom[i]

    def diffuse(self, thermal_source=0, direct_source=0, outer_incoming=0):
        """Return cell-averaged J and outward diffuse flux at each face."""
        source = np.broadcast_to(self.epsilon * thermal_source + self.albedo * direct_source, self.dtau.shape)
        emitted = self.source_to_edges * source
        edge_source = np.empty_like(self.reflect_stack)
        edge_source[-1] = outer_incoming
        q, r, reflection, denom = self.through, self.reflection, self.reflect_stack, self.add_denom
        for i in range(len(self.dm) - 1, -1, -1):
            downstream = edge_source[i + 1]
            edge_source[i] = emitted[i] + q[i] * (
                downstream + reflection[i + 1] * (r[i] * downstream + emitted[i]) / denom[i]
            )
        outward = np.zeros(len(self.wave))
        mean = np.empty_like(self.dtau)
        for i in range(len(self.dm)):
            out_next = (q[i] * outward + r[i] * edge_source[i + 1] + emitted[i]) / denom[i]
            back_next = reflection[i + 1] * out_next + edge_source[i + 1]
            incoming = self.average[i] * (outward + back_next) / 2
            local_source = (source[i] + self.albedo * incoming) / self.local_denom[i]
            mean[i] = incoming + self.avg_emission[i] * local_source
            outward = out_next
        return mean, 2 * np.pi * MU * edge_source[0], 2 * np.pi * MU * outward

    def equilibrate_thick(self, heating, temperature, tolerance):
        """Damped Newton iteration with an exact transport Jacobian action."""
        incident = self.weights @ self.stellar
        for iteration in range(1, 121):
            black = planck(self.nu, temperature)
            thermal, inner, outer = self.diffuse(thermal_source=black)
            cooling = black @ self.energy_weights
            residual = heating + thermal @ self.energy_weights - cooling
            relative = residual / cooling
            error = np.max(abs(relative))
            flux_error = abs(4 * np.pi * (self.dm @ residual)) / incident
            if error < tolerance and flux_error < 1e-8:
                return temperature, black, thermal, inner, outer, relative, iteration

            x = np.minimum(H * self.nu / (K * temperature[:, None]), 700)
            derivative = black * x / (temperature[:, None] * -np.expm1(-x))
            local_derivative = (derivative * (1 - self.diagonal)) @ self.energy_weights
            scaling = cooling / local_derivative

            def jacobian(delta):
                delta_black = derivative * (delta * scaling)[:, None]
                response = self.diffuse(thermal_source=delta_black)[0]
                return (delta_black - response) @ self.energy_weights / cooling

            operator = LinearOperator((len(temperature),) * 2, matvec=jacobian, dtype=float)
            step, _ = lgmres(operator, relative, rtol=max(1e-7, min(0.01, 0.05 * error)),
                            atol=0.0, maxiter=15, inner_m=24)
            direction = step * scaling
            fraction = min(1.0, 0.45 / max(1e-30, np.max(abs(direction) / temperature)))
            for _ in range(12):
                trial = temperature + fraction * direction
                trial_black = planck(self.nu, trial)
                trial_thermal = self.diffuse(thermal_source=trial_black)[0]
                trial_residual = heating + (trial_thermal - trial_black) @ self.energy_weights
                if np.linalg.norm(trial_residual / cooling) < np.linalg.norm(relative):
                    temperature = trial
                    break
                fraction *= 0.5
            else:
                raise RuntimeError("Thick-slab Newton step failed to reduce the equilibrium residual.")
        raise RuntimeError("Thick-slab equilibrium did not converge.")

    def solve(self, tolerance=2e-8, initial_temperature=None, newton=False):
        starlight, reflected, forward_scattered = self.diffuse(direct_source=self.direct)
        stellar_field = starlight + self.direct
        heating = stellar_field @ self.energy_weights
        if newton:
            temperature = (
                np.full(len(self.dm), 150.) if initial_temperature is None
                else np.asarray(initial_temperature, dtype=float)
            )
            temperature, black, thermal, inner, outer, relative, iteration = self.equilibrate_thick(
                heating, temperature, tolerance
            )
        else:
            grid = np.linspace(2, 1200, 4000)
            b_grid = planck(self.nu, grid)
            lookup = b_grid @ ((1 - self.diagonal) * self.energy_weights).T
            temperature = np.array([np.interp(target, curve, grid) for target, curve in zip(heating, lookup.T)])
            for iteration in range(1, 4001):
                black = planck(self.nu, temperature)
                thermal, inner, outer = self.diffuse(thermal_source=black)
                cooling = black @ self.energy_weights
                residual = heating + thermal @ self.energy_weights - cooling
                relative = residual / cooling
                if np.max(abs(relative)) < tolerance:
                    break
                slope = np.array([
                    np.interp(t, grid[:-1], np.diff(curve) / (grid[1] - grid[0]))
                    for t, curve in zip(temperature, lookup.T)
                ])
                temperature += np.clip(residual / slope, -0.15 * temperature, 0.25 * temperature)
            else:
                raise RuntimeError("Dust equilibrium did not converge.")

        # Reciprocity: illuminate the outer boundary with unit stream intensity.
        # The resulting absorption by each cell equals its probability of
        # thermal escape into that stream, with the two-stream flux weights.
        reverse_field, _, _ = self.diffuse(outer_incoming=1)
        contributions = 4 * np.pi * self.dtau * self.epsilon * reverse_field * black
        if not np.allclose(contributions.sum(axis=0), outer, rtol=5e-9, atol=1e-25):
            raise RuntimeError("Thermal escape contributions do not reconstruct the outer flux.")
        incident = self.weights @ self.stellar
        channels = np.array([inner, outer, reflected, forward_scattered, self.beam_out])
        power = channels @ self.weights
        closure = (sum(power) - incident) / incident
        if abs(closure) > 1e-6:
            raise RuntimeError(f"Bolometric budget failed: {closure:g}")
        return {
            "temperature": temperature, "thermal_inner": inner, "thermal_outer": outer,
            "stellar_reflected": reflected, "stellar_scattered_outer": forward_scattered,
            "thermal_contribution": contributions, "stellar_heating": heating * 4 * np.pi,
            "direct_heating": 4 * np.pi * (self.direct @ self.energy_weights),
            "thermal_heating": 4 * np.pi * (thermal @ self.energy_weights),
            "incident": float(incident), "power": power, "closure": float(closure),
            "local_equilibrium_error": float(np.max(abs(relative))), "iterations": iteration,
        }


def compare(reference, trial, r0, r1):
    profile = np.interp(reference.centers / reference.column, trial.centers / trial.column, r1["temperature"])
    outer = r1["thermal_outer"]
    predicted = np.interp(np.log(reference.wave[::-1]), np.log(trial.wave[::-1]), outer[::-1])[::-1]
    use = (reference.wave >= 5) & (reference.wave <= 500)
    return {
        "max_temperature_change_K": float(np.max(abs(profile - r0["temperature"]))),
        "max_outer_thermal_change_5_to_500um_fraction": float(
            np.max(abs(predicted[use] / r0["thermal_outer"][use] - 1))
        ),
        "outer_thermal_power_change_fraction": float(r1["power"][1] / r0["power"][1] - 1),
    }


def run(wave_points, depth_cells, tau_at_40=1.0):
    wave = np.unique(np.r_[np.geomspace(0.06, 1000, wave_points), SAMPLE_WAVE])[::-1]
    ka, ks, g = opacity(wave)
    idx40 = np.flatnonzero(wave == 40).item()
    slab = Slab(wave, ka, ks, tau_at_40 / ka[idx40], depth_cells)
    return slab, slab.solve(), ks, g


def main():
    coarse, baseline, _, _ = run(520, 100)
    slab, result, scattering, g = run(1040, 200)
    convergence = compare(coarse, slab, baseline, result)
    wave = slab.wave
    fractional_depth = slab.centers / slab.column
    temperature = result["temperature"]
    inner_half = fractional_depth < 0.5
    inner_contribution = result["thermal_contribution"][inner_half].sum(axis=0) / result["thermal_outer"]
    idx40 = np.flatnonzero(wave == 40).item()
    extinction_slab = Slab(wave, slab.ka, scattering, 1 / (slab.ka[idx40] + scattering[idx40]), 200)
    extinction_case = extinction_slab.solve()
    alternate_temperature = extinction_case["temperature"]
    peak = int(np.argmax(temperature))
    alternate_peak = int(np.argmax(alternate_temperature))
    powers = result["power"]
    scale = slab.nu
    names = ("thermal_inner", "thermal_outer", "scattered_stellar_inner",
             "scattered_stellar_outer", "direct_stellar_outer")
    summary = {
        "star_separation_arcsec": DISTANCE_ARCSEC, "distance_pc": 2300, "star_temperature_K": T_STAR,
        "star_luminosity_Lsun": L_STAR / L_SUN, "sigma_dust_g_cm2": slab.column,
        "opacity_40um_abs_sca_g": [float(x[idx40]) for x in (slab.ka, scattering, g)],
        "tau_40um_abs_sca_ext": [
            float(slab.column * x[idx40]) for x in (slab.ka, scattering, slab.ka + scattering)
        ],
        "opacity_100um_abs_cm2_per_g_dust": float(slab.ka[np.flatnonzero(wave == 100).item()]),
        "inner_mid_outer_temperature_K": [
            float(np.interp(point, fractional_depth, temperature)) for point in (0, 0.5, 1)
        ],
        "peak_temperature_K_and_fractional_depth": [float(temperature[peak]), float(fractional_depth[peak])],
        "if_extinction_tau_40um_equals_one": {
            "sigma_dust_g_cm2": extinction_slab.column,
            "tau_abs_40um": float(extinction_slab.column * slab.ka[idx40]),
            "inner_mid_outer_temperature_K": [
                float(np.interp(point, fractional_depth, alternate_temperature)) for point in (0, 0.5, 1)
            ],
            "peak_temperature_K_and_fractional_depth": [
                float(alternate_temperature[alternate_peak]), float(fractional_depth[alternate_peak])
            ],
            "outer_thermal_fraction_of_incident_flux": float(extinction_case["power"][1] / extinction_case["incident"]),
            "normalized_bolometric_residual": extinction_case["closure"],
        },
        "incident_flux_erg_s_cm2": result["incident"],
        "escaping_fraction_of_incident_flux": dict(zip(names, map(float, powers / result["incident"]))),
        "normalized_bolometric_residual": result["closure"],
        "maximum_local_equilibrium_residual": result["local_equilibrium_error"],
        "iterations": result["iterations"], "refinement": convergence,
        "wavelength_diagnostics": {},
        "opacity_input_sha256": hashlib.sha256(OPTICAL.read_bytes()).hexdigest(),
    }
    for w in SAMPLE_WAVE:
        idx = np.flatnonzero(wave == w).item()
        summary["wavelength_diagnostics"][str(w)] = {
            "tau_abs": float(slab.ka[idx] * slab.column),
            "tau_ext": float((slab.ka[idx] + scattering[idx]) * slab.column),
            "outer_thermal_fraction_from_inner_half": float(inner_contribution[idx]),
            "outer_nu_Fnu_thermal_erg_s_cm2": float(scale[idx] * result["thermal_outer"][idx]),
        }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savetxt(
        HERE / "thermal_profile.csv",
        np.column_stack([fractional_depth, slab.centers, temperature, result["stellar_heating"],
                         result["direct_heating"], result["thermal_heating"],
                         extinction_slab.centers, alternate_temperature]),
        delimiter=",", comments="",
        header=("m_over_sigma,m_g_dust_cm2,temperature_K,stellar_heating_erg_s_g_dust,"
                "direct_stellar_heating_erg_s_g_dust,thermal_reabsorption_erg_s_g_dust,"
                "m_g_dust_cm2_if_extinction_tau40_is_one,temperature_K_if_extinction_tau40_is_one"),
    )
    np.savetxt(
        HERE / "emergent_spectrum.csv",
        np.column_stack([wave, slab.nu, slab.ka, scattering, g, result["thermal_inner"],
                         result["thermal_outer"], result["stellar_reflected"],
                         result["stellar_scattered_outer"], slab.beam_out, inner_contribution,
                         extinction_case["thermal_inner"], extinction_case["thermal_outer"]])[::-1],
        delimiter=",", comments="",
        header=("wavelength_um,frequency_Hz,kappa_abs_cm2_g_dust,kappa_sca_cm2_g_dust,mie_g,"
                "thermal_inner_Fnu,thermal_outer_Fnu,stellar_reflected_Fnu,stellar_scattered_outer_Fnu,"
                "stellar_direct_outer_Fnu,outer_thermal_fraction_last_emitted_in_inner_half,"
                "thermal_inner_Fnu_if_extinction_tau40_is_one,thermal_outer_Fnu_if_extinction_tau40_is_one"),
    )
    fig, (ax, spectrum) = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    ax.plot(fractional_depth, temperature, color="#a23932", lw=2, label=r"$\tau_{\rm abs}(40\,\mu{\rm m})=1$")
    ax.plot(fractional_depth, alternate_temperature, color="#535c6a", ls="--", lw=1.8,
            label=r"$\tau_{\rm ext}(40\,\mu{\rm m})=1$")
    ax.set(xlim=(0, 1), xlabel=r"Dust column from illuminated face, $m/\Sigma$", ylabel="Dust temperature (K)")
    ax.legend(frameon=False, fontsize=9)
    spectrum.loglog(wave, scale * result["thermal_inner"], color="#a23932", ls="--", label="Illuminated face")
    spectrum.loglog(wave, scale * result["thermal_outer"], color="#226a85", lw=2, label="Outer face")
    spectrum.loglog(wave, scale * extinction_case["thermal_outer"], color="#535c6a", ls="-.", lw=1.5,
                    label="Outer face, extinction depth = 1")
    spectrum.axvline(40, lw=1, ls=":", color="0.45", label="40 μm")
    spectrum.set(xlim=(3, 500), ylim=(1, 2e5), xlabel="Wavelength (μm)",
                 ylabel=r"Thermal $\nu F_\nu$ (erg s$^{-1}$ cm$^{-2}$)")
    spectrum.xaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 40, 100, 200, 500]))
    spectrum.xaxis.set_major_formatter(ScalarFormatter())
    spectrum.legend(frameon=False, fontsize=8.5)
    for panel in (ax, spectrum):
        panel.set_axisbelow(True)
        panel.grid(alpha=0.23)
    fig.savefig(HERE / "thermal_slab.png", dpi=180)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
