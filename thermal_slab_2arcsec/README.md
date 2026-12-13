# An illuminated dust slab near Eta Carinae

This directory contains the non-gray two-stream slab calculations and results. The 42-model grid spans star–slab separations of 0.5″, 1″, 2″, 3″, 4″, and 5″ and normal 40 μm absorption depths of 0.5, 1, 2, 5, 10, 20, and 50. The grid uses astronomical silicate with grain radii of 0.10–0.20 μm. Separate controls compare this population with larger grains.

- [Technical report (PDF)](report/thermal_slab_report.pdf): equations, boundary conditions, numerical method, grid results, and convergence checks.
- [Temperature and emergent-spectra figure](small_grain_distance_sweep.png), [temperature profiles](small_grain_distance_profiles.csv), [spectra](small_grain_distance_spectra.csv), and [numerical summary](small_grain_distance_summary.json).
- [IR dust opacities](ir_opacity.png), [9.7 μm grain-size and column comparison](silicate_feature.png), and [2″ wavelength–optical-depth contours](ir_slab_flux_contours_2arcsec.png).

## Eta Carinae and the Homunculus

The [mass and kinetic-energy manuscript](homunculus_report/homunculus_mass_history.pdf) describes the unified wall fit with a ±3″ torus and completed 10.3 and 24.5 μm major-axis profiles. See the [nominal model](homunculus_report/nominal_unified_wall_model.md) and the [archived differential corundum model](homunculus_report/archived_corundum_wall_model.md) for the equations, fixed inputs, and results. Rebuild the manuscript with `latexmk -pdf homunculus_mass_history.tex` from `homunculus_report` using AASTeX 6.3.1.

The conditional ±2.5″ corundum MCMC is available as [spectral fits](veined_wall_test/corundum_nominal_2p5_mcmc_spectra.pdf), [major-axis profiles](veined_wall_test/corundum_nominal_2p5_mcmc_profiles.pdf), [numerical results](veined_wall_test/corundum_nominal_2p5_mcmc.json), and [chains](veined_wall_test/corundum_nominal_2p5_mcmc.npz). The archived Python scripts document the calculation; rerunning the transfer and sampling requires the earlier model libraries and reference chains from the research workspace, plus the laboratory optical tables.

The [Homunculus technical report (PDF)](homunculus_report/homunculus_model.pdf) compares the integrated spectrum and Smith Areas 1 and 2, including the finite-ridge torus, the 21–23 μm mineral-placement tests, and the common-composition lobe mass profile. See the [mass profile](exposed_wall_mcmc/shared_dust_lobe_mass_profile.json), [direct-transfer checks](exposed_wall_mcmc/shared_dust_lobe_mass_direct_standard.json), and [report provenance](homunculus_report/homunculus_model_meta.md).

To rebuild the document from the included LaTeX source and figures, run `latexmk -pdf -interaction=nonstopmode -halt-on-error homunculus_model.tex` from `thermal_slab_2arcsec/homunculus_report`.

## Use the archived spectra

Run from the repository root, with Python 3, NumPy, SciPy, and Matplotlib. The query and contour commands use the included data and do not need the optical-constant download.

```sh
python3 thermal_slab_2arcsec/interpolate_slab_sed.py query \
  --wavelength 40 100 --tau40 3 --distance 2.5
python3 thermal_slab_2arcsec/interpolate_slab_sed.py plot \
  --distance 2 --output flux_at_2arcsec.png
```

The returned flux is per unit slab area, and the column is the total dust mass per unit area. See [SED interpolator usage](SED_interpolator.md) for units, ranges, and the optional gas-to-dust conversion.

## Reproduce the radiative-transfer runs

Use `python3 -m pip install numpy scipy matplotlib miepython==3.4.0`. The input table is the original astronomical silicate from [B. T. Draine's optical-properties archive](https://www.astro.princeton.edu/~draine/dust/dust.diel.html), associated with Draine & Lee (1984) and Laor & Draine (1993). Fetch and verify it as follows:

```sh
mkdir -p thermal_slab_2arcsec/data
curl --fail --location --retry 2 \
  https://www.astro.princeton.edu/~draine/dust/diel/eps_Sil.gz \
  -o thermal_slab_2arcsec/data/eps_Sil.gz
gzip -dc thermal_slab_2arcsec/data/eps_Sil.gz > thermal_slab_2arcsec/data/eps_Sil
printf '%s  %s\n' \
  77b7b916d1c189fc7a45295703a8ba1deeb09c1dff49c235a64b5a3ab57233e8 \
  thermal_slab_2arcsec/data/eps_Sil | shasum -a 256 -c -
```

After the checksum passes, these commands regenerate the principal runs and controls:

```sh
OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/solve_slab.py
OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/small_grain_column_sweep.py
OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/small_grain_distance_sweep.py
python3 thermal_slab_2arcsec/plot_ir_opacity.py
python3 thermal_slab_2arcsec/silicate_feature.py
```

The 42-case sweep can take several minutes. The report's [editable source and build instructions](report/thermal_slab_report_meta.md) are included.
