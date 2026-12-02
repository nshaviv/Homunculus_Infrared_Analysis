"""Query the outer thermal slab SED and plot wavelength–column contours."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.interpolate import PchipInterpolator

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
DEFAULT_SED = HERE / "small_grain_distance_spectra.csv"
DEFAULT_SUMMARY = HERE / "small_grain_distance_summary.json"
C_CGS = 2.99792458e10
IR_BOUNDS_UM = (2.0, 1000.0)


class SlabSED:
    """Log-wavelength and shape-preserving distance/column interpolation."""

    def __init__(self, spectra=DEFAULT_SED, summary=DEFAULT_SUMMARY):
        data = np.genfromtxt(spectra, delimiter=",", names=True, usecols=(
            "distance_arcsec", "tau40_abs", "wavelength_um", "thermal_outer_Fnu",
        ))
        self.distances = np.unique(data["distance_arcsec"])
        self.depths = np.unique(data["tau40_abs"])
        if len(self.distances) < 2 or len(self.depths) < 2:
            raise ValueError("The interpolation grid requires at least two distances and two tau40 values.")
        self.spectra = {}
        min_wave, max_wave = IR_BOUNDS_UM
        for i, distance in enumerate(self.distances):
            distance_rows = data[data["distance_arcsec"] == distance]
            for j, depth in enumerate(self.depths):
                rows = np.sort(distance_rows[distance_rows["tau40_abs"] == depth], order="wavelength_um")
                wave, flux = rows["wavelength_um"], rows["thermal_outer_Fnu"]
                if len(wave) < 2 or np.any(np.diff(wave) <= 0):
                    raise ValueError(f"Missing or duplicate wavelength samples at {distance:g} arcsec, tau={depth:g}.")
                if not np.all(np.isfinite(flux) & (flux > 0)):
                    raise ValueError(f"Log interpolation requires finite, positive fluxes at {distance:g} arcsec, tau={depth:g}.")
                self.spectra[i, j] = np.log(wave), np.log(flux)
                min_wave, max_wave = max(min_wave, wave[0]), min(max_wave, wave[-1])
        self.wavelength_bounds = (min_wave, max_wave)

        cases = json.loads(Path(summary).read_text())["cases_by_distance_arcsec"]
        tables = np.array([
            [cases[f"{distance:g}"][f"{depth:g}"]["sigma_dust_g_cm2"] for depth in self.depths]
            for distance in self.distances
        ])
        self.dust_columns = tables[0]
        if np.any(self.dust_columns <= 0) or not np.allclose(tables, self.dust_columns, rtol=1e-10, atol=0):
            raise ValueError("Expected a positive dust column independent of distance at fixed tau40.")
        kappa = self.depths / self.dust_columns
        if not np.allclose(kappa, kappa[0], rtol=1e-10, atol=0):
            raise ValueError("Expected a single 40 μm opacity for the dust-column conversion.")
        self.kappa40 = float(kappa[0])

    @staticmethod
    def _check(values, bounds, name):
        lo, hi = bounds
        if np.any(~np.isfinite(values)) or np.any(values < lo) or np.any(values > hi):
            raise ValueError(f"{name} must be between {lo:g} and {hi:g}; extrapolation is disabled.")

    @staticmethod
    def _paired_pchip(axis, values, coordinates):
        """Interpolate along the first axis, one coordinate per last-axis sample."""
        polynomial = PchipInterpolator(axis, values, axis=0, extrapolate=False)
        left = np.clip(np.searchsorted(axis, coordinates, side="right") - 1, 0, len(axis) - 2)
        coefficients = polynomial.c[:, left, ..., np.arange(len(coordinates))]
        a, b, c, d = np.moveaxis(coefficients, (0, 1), (-1, 0))
        offset = coordinates - axis[left]
        return ((a * offset + b) * offset + c) * offset + d

    def column(self, tau40):
        """Total normal dust column in g/cm², integrated through the slab."""
        depths = np.asarray(tau40, dtype=float)
        self._check(depths, (self.depths[0], self.depths[-1]), "tau40")
        return np.exp(np.interp(np.log(depths), np.log(self.depths), np.log(self.dust_columns)))

    def evaluate(self, wavelength_um, tau40, distance_arcsec):
        """Return outer thermal F_nu, nu F_nu and Sigma_dust; inputs broadcast."""
        wave, depth, distance = np.broadcast_arrays(
            np.asarray(wavelength_um, dtype=float), np.asarray(tau40, dtype=float),
            np.asarray(distance_arcsec, dtype=float),
        )
        self._check(wave, self.wavelength_bounds, "Wavelength (μm)")
        self._check(distance, (self.distances[0], self.distances[-1]), "Distance (arcsec)")
        column = self.column(depth)
        log_wave, log_depth, log_distance = [np.log(values.ravel()) for values in (wave, depth, distance)]
        log_flux = np.zeros(log_wave.shape)
        # Each spectrum may use a different wavelength mesh. Evaluate every
        # spectrum at the requested wavelengths before interpolating in tau and D.
        # Chunk the inputs to keep the tensor small for filled contour grids.
        for start in range(0, len(log_wave), 4096):
            group = slice(start, start + 4096)
            samples = np.array([
                [np.interp(log_wave[group], *self.spectra[i, j]) for i in range(len(self.distances))]
                for j in range(len(self.depths))
            ])
            at_depth = self._paired_pchip(np.log(self.depths), samples, log_depth[group])
            log_flux[group] = self._paired_pchip(np.log(self.distances), at_depth, log_distance[group])
        fnu = np.exp(log_flux.reshape(wave.shape))
        return fnu, (C_CGS * 1e4 / wave) * fnu, column


def plot_contours(grid, distance, wavelength_bounds, tau_bounds, output, quantity):
    if not (wavelength_bounds[0] < wavelength_bounds[1] and tau_bounds[0] < tau_bounds[1]):
        raise ValueError("Plot wavelength and tau40 ranges require a strictly increasing pair.")
    grid._check(np.asarray(wavelength_bounds), grid.wavelength_bounds, "Wavelength (μm)")
    grid._check(np.asarray(tau_bounds), (grid.depths[0], grid.depths[-1]), "tau40")
    wave = np.geomspace(*wavelength_bounds, 380)
    tau = np.geomspace(*tau_bounds, 230)
    fnu, nufnu, _ = grid.evaluate(wave[None, :], tau[:, None], distance)
    if quantity == "nufnu":
        values = nufnu
        label = r"$\log_{10}\!\left[\nu F_\nu/(\mathrm{erg\,s^{-1}\,cm^{-2}})\right]$"
    else:
        values = fnu
        label = r"$\log_{10}\!\left[F_\nu/(\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}})\right]$"
    log_flux = np.log10(values)
    upper = np.ceil(log_flux.max())
    lower = max(np.floor(log_flux.min()), upper - 9)
    if lower == upper:
        lower = upper - 1
    levels = np.linspace(lower, upper, 19)
    fig, ax = plt.subplots(figsize=(8.5, 5.0), layout="constrained")
    shading = ax.contourf(wave, tau, log_flux, levels=levels, cmap="cividis", extend="min")
    lines = np.arange(np.ceil(lower), upper, 2)
    if len(lines):
        ax.contour(wave, tau, log_flux, levels=lines, colors="white", alpha=0.47, linewidths=0.55)
    for marker in (9.7, 40):
        if wave[0] < marker < wave[-1]:
            ax.axvline(marker, color="#fafafa", lw=0.85, ls=":", alpha=0.85)
    ax.set(xscale="log", yscale="log", xlim=wavelength_bounds, ylim=tau_bounds,
           xlabel="Wavelength (μm)", ylabel=r"Normal absorption optical depth $\tau_{40}$")
    wavelength_ticks = [w for w in (2, 5, 9.7, 20, 40, 100, 200, 500, 1000)
                        if wave[0] <= w <= wave[-1]]
    if len(wavelength_ticks) >= 2:
        ax.xaxis.set_major_locator(FixedLocator(wavelength_ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.text(0.035, 0.96, f"{distance:g}″", transform=ax.transAxes, va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 4})
    sampled_tau = grid.depths[(grid.depths >= tau[0]) & (grid.depths <= tau[-1])]
    if len(sampled_tau) >= 2:
        ax.set_yticks(sampled_tau, [f"{x:g}" for x in sampled_tau])
    k40 = grid.kappa40
    dust = ax.secondary_yaxis("right", functions=(lambda x: x / k40, lambda x: x * k40))
    dust.set_ylabel(r"Total dust column $\Sigma_{\rm dust}$ (g cm$^{-2}$)")
    if len(sampled_tau) >= 2:
        dust.set_yticks(sampled_tau / k40, [f"{x / k40:.3g}" for x in sampled_tau])
    fig.colorbar(shading, ax=ax, label=label, pad=0.14)
    fig.savefig(output, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", type=Path, default=DEFAULT_SED)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    modes = parser.add_subparsers(dest="mode", required=True)
    query = modes.add_parser("query", help="Interpolate one or more wavelengths at one distance and depth.")
    query.add_argument("--wavelength", type=float, nargs="+", required=True, metavar="UM")
    query.add_argument("--tau40", type=float, required=True, help="Normal absorption optical depth at 40 μm.")
    query.add_argument("--distance", type=float, required=True, metavar="ARCSEC")
    query.add_argument("--gas-to-dust", type=float, help="Optional mass ratio to include a gas-plus-dust column.")
    plot = modes.add_parser("plot", help="Make a contour plot at a fixed star–slab separation.")
    plot.add_argument("--distance", type=float, required=True, metavar="ARCSEC")
    plot.add_argument("--wavelength-range", type=float, nargs=2, default=(5, 500))
    plot.add_argument("--tau-range", type=float, nargs=2, default=(0.5, 50))
    plot.add_argument("--quantity", choices=("nufnu", "fnu"), default="nufnu")
    plot.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        grid = SlabSED(args.spectra, args.summary)
        if args.mode == "plot":
            plot_contours(grid, args.distance, args.wavelength_range, args.tau_range, args.output, args.quantity)
            print(args.output.resolve())
            return
        fnu, nufnu, column = grid.evaluate(args.wavelength, args.tau40, args.distance)
        response = {
            "distance_arcsec": args.distance, "tau40_abs": args.tau40,
            "sigma_dust_g_cm2": float(column[0]),
            "outer_thermal_spectrum": [
                {"wavelength_um": wave, "Fnu_erg_s_cm2_Hz": float(f), "nu_Fnu_erg_s_cm2": float(nf)}
                for wave, f, nf in zip(args.wavelength, fnu, nufnu)
            ],
        }
        if args.gas_to_dust is not None:
            if not np.isfinite(args.gas_to_dust) or args.gas_to_dust < 0:
                raise ValueError("The gas-to-dust mass ratio must be finite and non-negative.")
            response["gas_to_dust_mass_ratio"] = args.gas_to_dust
            response["sigma_gas_plus_dust_g_cm2"] = float(column[0] * (1 + args.gas_to_dust))
        print(json.dumps(response, indent=2))
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
