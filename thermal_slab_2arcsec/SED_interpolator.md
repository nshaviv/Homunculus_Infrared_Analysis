# Interpolate the slab SED

The program `interpolate_slab_sed.py` queries the calculated 0.10–0.20 μm silicate slab grid. Run it from the workspace root with Python, NumPy, SciPy, and Matplotlib:

```sh
python3 thermal_slab_2arcsec/interpolate_slab_sed.py query \
  --wavelength 40 100 --tau40 3 --distance 2.5

python3 thermal_slab_2arcsec/interpolate_slab_sed.py plot \
  --distance 2 --output thermal_slab_2arcsec/ir_slab_flux_contours_2arcsec.png
```

`query` returns the outer-face thermal \(F_\nu\) in erg s⁻¹ cm⁻² Hz⁻¹, \(\nu F_\nu\) in erg s⁻¹ cm⁻², and the total normal dust column \(\Sigma_{\rm dust}\) in g cm⁻². The flux is per unit emitting slab area, with no aperture or Earth-distance scaling. Scattered and directly transmitted stellar photons are excluded. Supply `--gas-to-dust 100` (or another mass ratio) to include the gas-plus-dust column separately. For a fixed grain population \(\Sigma_{\rm dust}=\tau_{40}/\kappa_{40,\mathrm{abs}}\), with \(\kappa_{40,\mathrm{abs}}=234.9406567\,\mathrm{cm^2\,g^{-1}}\); the column does not depend on wavelength or distance at fixed \(\tau_{40}\).

Distances must be between 0.5″ and 5″, \(\tau_{40}\) between 0.5 and 50, and wavelengths between 2 and 1,000 μm. The distance is the angular equivalent of the true star–slab separation at 2.3 kpc, without deprojection. `plot` defaults to 5–500 μm; use `--wavelength-range`, `--tau-range`, or `--quantity fnu` to change the display. Extrapolation is disabled. To use replacement data files with the same schema, pass `--spectra` and `--summary` before `query` or `plot`.

In Python, `SlabSED().evaluate(wavelength_um, tau40, distance_arcsec)` returns arrays of \(F_\nu\), \(\nu F_\nu\) and \(\Sigma_{\rm dust}\), broadcasting its three inputs. The program interpolates \(\ln F_\nu\) linearly in \(\ln\lambda\) on each archived wavelength mesh, then uses shape-preserving PCHIP interpolants in \(\ln\tau_{40}\) and \(\ln D\). The different wavelength grids for thin and thick slabs are handled separately.
