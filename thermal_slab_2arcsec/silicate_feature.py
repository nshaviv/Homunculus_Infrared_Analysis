"""Compare the 10-micron band at the original column and one tenth of it."""

import json

import numpy as np

from solve_slab import HERE, Slab, opacity, planck, plt


def continuum_ratio(wave, values, center, anchors=(8, 13)):
    points = np.array([np.interp(w, wave[::-1], values[::-1]) for w in (*anchors, center)])
    continuum = np.exp(np.interp(np.log(center), np.log(anchors), np.log(points[:2])))
    return float(points[-1] / continuum)


def main():
    spectrum = np.genfromtxt(HERE / "emergent_spectrum.csv", delimiter=",", names=True)[::-1]
    base = json.loads((HERE / "summary.json").read_text())
    sigma = base["sigma_dust_g_cm2"]
    wave = spectrum["wavelength_um"]
    large = spectrum["kappa_abs_cm2_g_dust"], spectrum["kappa_sca_cm2_g_dust"]
    small = opacity(wave, 0.10, 0.20)[:2]
    small_at_same_band_depth = sigma / 10 * (
        np.interp(9.7, wave[::-1], large[0][::-1]) / np.interp(9.7, wave[::-1], small[0][::-1])
    )
    cases = (
        ("large_original", "10–20 μm grains, original column", large, sigma, "#6d737d", "--"),
        ("large_tenth", "10–20 μm grains, one-tenth column", large, sigma / 10, "#216b86", "-"),
        ("small_tenth", "0.10–0.20 μm grains, one-tenth column", small, sigma / 10, "#ad4232", "-"),
        ("small_thin", "0.10–0.20 μm grains, thin at 9.7 μm", small,
         small_at_same_band_depth, "#6a3993", "-."),
    )
    records = {}
    rows = [wave]
    names = ["wavelength_um"]
    fig, (ax, feature) = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    for name, label, (ka, ks), column, color, style in cases:
        slab = Slab(wave, ka, ks, column, 200)
        result = slab.solve()
        t = result["temperature"]
        flux = result["thermal_outer"]
        if name == "large_original":
            np.testing.assert_allclose(flux, spectrum["thermal_outer_Fnu"], rtol=1e-10, atol=1e-25)
        # Remove the actual depth-integrated Planck spectrum. In the optically
        # thin limit this effective depth tends to the normal absorption depth.
        planck_column = 2 * np.pi * (slab.dm @ planck(slab.nu, t))
        effective_tau = column * flux / planck_column
        key = {}
        for w in (8, 9.7, 10, 13, 18, 40):
            k, s, f, depth = [float(np.interp(w, wave[::-1], x[::-1])) for x in (ka, ks, flux, effective_tau)]
            key[str(w)] = {"tau_abs": float(column * k), "tau_ext": float(column * (k + s)),
                           "outer_thermal_Fnu_cgs": f, "effective_thermal_depth": depth}
        records[name] = {
            "label": label, "sigma_dust_g_cm2": column,
            "inner_peak_outer_K": [float(t[0]), float(t.max()), float(t[-1])],
            "absorption_opacity_9p7_to_continuum": continuum_ratio(wave, ka, 9.7),
            "effective_emission_depth_9p7_to_continuum": continuum_ratio(wave, effective_tau, 9.7),
            "outer_thermal_peak_wavelength_in_nu_Fnu_um": float(wave[np.argmax(slab.nu * flux)]),
            "bolometric_residual": result["closure"], "wavelengths": key,
        }
        rows.extend([ka, flux, effective_tau])
        names.extend(f"{name}_{x}" for x in ("kappa_abs_cm2_g_dust", "outer_thermal_Fnu_cgs", "effective_thermal_depth"))
        ax.semilogy(wave, slab.nu * flux, color=color, ls=style, lw=1.9, label=label)
        anchors = np.array([8., 13.])
        log_anchors = np.log(np.interp(anchors, wave[::-1], effective_tau[::-1]))
        slope = np.diff(log_anchors).item() / np.diff(np.log(anchors)).item()
        continuum = np.exp(log_anchors[0] + slope * np.log(wave / anchors[0]))
        feature.plot(wave, effective_tau / continuum, color=color, ls=style, lw=1.9)
    for panel in (ax, feature):
        panel.axvline(9.7, lw=1, color="0.5", ls=":")
        panel.set_xlim(7.2, 14)
        panel.set_xlabel("Wavelength (μm)")
        panel.set_axisbelow(True)
        panel.grid(alpha=0.22)
    ax.set_ylim(150, 1.5e5)
    ax.set_ylabel(r"Outer thermal $\nu F_\nu$ (erg s$^{-1}$ cm$^{-2}$)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    feature.axhline(1, color="0.6", lw=1)
    feature.set_ylabel("Thermal emission depth / local continuum")
    feature.set_ylim(0, 4.2)
    fig.savefig(HERE / "silicate_feature.png", dpi=180)
    np.savetxt(
        HERE / "silicate_feature_spectra.csv", np.array(rows).T[::-1], delimiter=",",
        header=",".join(names), comments="",
    )
    (HERE / "silicate_feature_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    for name, record in records.items():
        print(name, {k: v for k, v in record.items() if k != "wavelengths"}, flush=True)


if __name__ == "__main__":
    main()
