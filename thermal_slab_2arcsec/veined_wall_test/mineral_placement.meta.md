# Olivine and corundum placement

OpenCode session `ses_dc88dd39bffet6A69aPKAbJsTk`. Run from the workspace root in the established fit environment:

```sh
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/fit_lobe_corundum.py --placement /path/to/optical_tables
```

Uses the opacity inputs, reference posterior, ordered shell transfer and likelihood described in [the cool-wall corundum test](lobe_corundum_fit.meta.md), with the [reprocessed ISO bins](iso_22um_feature.meta.md). Reference dust in each component retains its original opacity. The added species use small-particle Mg–Fe olivine glass and the two-axis 300 K spherical corundum prescription. Both replace existing dust by mass; the corundum fraction is bounded by 1.2% and olivine can supply up to the full remaining dust fraction. Shell substitution is confined to the cool outer layer, with the reference warm inner layer and separate Area 1 olivine face retained in every fit. Torus substitution uses a homogeneous mixture in both the warm face and cool ridge. Each species uses the local torus layer temperature. Shortward of the corundum table, corundum has the respective component's reference opacity. The algebraic null test reproduces the original torus at its native wavelength nodes.

The shell gas-plus-dust mass and the pre-existing aperture and free–free terms are frozen at the knot-free 10%-open MAP. All eight trials refit the shell gap coverage, column, warm and cool temperatures, and the torus mass, projected area, warm temperature and ridge mass fraction. The torus direct opening is 10% and its ridge remains at 80 K. Both torus layers are carried through the finite screen and fixed foreground extinction. The two placements can have different abundances when both are enabled. Likelihood weights and spatial refinement follow the wall test, with equal wavelength bins across the new ISO interval and separate Area 1 and Area 2 constraints. The likelihood weights are provisional; score differences are descriptive. These are conditional transfer refits; temperatures are not solved in radiative equilibrium and no new posterior has been sampled.

The placement search combines seeded differential evolution with bounded local starts from the [previous shell-only refits](lobe_corundum_fit.meta.md) and the simpler placement models, to check for competing geometry solutions. Each trial selects its best solution on the coarse grid and reevaluates it on the fine grid.

The JSON records the parameters, fit diagnostics, Area 1 passband predictions and the transmitted torus flux in Jy at the check wavelengths. The whole-spectrum CSV is in Jy; the all-apertures CSV separately gives whole flux in Jy and area means in Jy arcsec⁻².
