"""Plot absorption, scattering, and extinction for the two silicate size ranges."""

import numpy as np
from matplotlib.ticker import FixedLocator, ScalarFormatter

from solve_slab import HERE, opacity, plt


def main():
    wave = np.unique(np.r_[np.geomspace(2, 1000, 1000), 9.7, 18, 40, 100, 200])
    columns = [wave]
    names = ["wavelength_um"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.5, 4.25), layout="constrained")
    for ax, (minimum, maximum, key, label) in zip(axes, (
        (10, 20, "large", "10–20 μm grain radii"),
        (0.10, 0.20, "small", "0.10–0.20 μm grain radii"),
    )):
        absorption, scattering, _ = opacity(wave, minimum, maximum)
        for mode, values, color, style in (
            ("absorption", absorption, "#a4352f", "-"),
            ("scattering", scattering, "#236a83", "--"),
            ("extinction", absorption + scattering, "#51555c", ":"),
        ):
            ax.loglog(wave, values, label=mode.capitalize(), color=color, ls=style, lw=1.8)
            columns.append(values)
            names.append(f"{key}_{mode}_cm2_g_dust")
        ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top")
        for wavelength in (9.7, 40):
            ax.axvline(wavelength, color="0.68", lw=0.9, zorder=0)
        ax.set(xlabel="Wavelength (μm)", xlim=(2, 1000), ylim=(1e-9, 1e5))
        ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 40, 100, 200, 500, 1000]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_axisbelow(True)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"Mass opacity (cm$^2$ g$^{-1}$ of dust)")
    axes[0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.savefig(HERE / "ir_opacity.png", dpi=180)
    np.savetxt(HERE / "ir_opacity.csv", np.column_stack(columns), delimiter=",",
               header=",".join(names), comments="")


if __name__ == "__main__":
    main()
