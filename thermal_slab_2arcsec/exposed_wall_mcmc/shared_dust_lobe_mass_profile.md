# Shared-dust lobe mass profile

OpenCode session `ses_dc88dd39bffet6A69aPKAbJsTk`. Run from the workspace root in the joint-fit Python environment:

```sh
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/profile_shared_dust_mass.py
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/profile_shared_dust_mass.py --standard-resolution --direct free 6 5 4 3
```

The experiment uses the irradiated two-phase shell emulator (trained at gas-to-dust mass ratio 100 and the adopted binary illumination). The optical model shares the silicate/metallic-iron mass mixture and size exponent between the shell, warm torus face, 80 K torus ridge, and Area 1 exposed face. Iron and the exponent are refitted. The torus and exposed face use the absorption opacity of the shared mixture; the Area 1 section keeps an independent optical depth and temperature. The 10% direct torus opening, short-ISO likelihood, Smith passbands and Area 1 upper limit follow the knot-free reference. No separately composed dust populations, compact hot knot, or differential veined-wall correction enter this analysis. The profile uses the original broadband likelihood to assess the mass; it is not a refit to every 18–26 μm ISO bin.

The lobe mass is the sum of the physical rare and dense masses; the central torus is separate. At each imposed mass, bounded minimization profiles over other fit parameters, retaining the original parameter ranges and metallic-iron penalty. The results are conditional point fits, not posterior limits. The direct check reruns shell irradiation and transfer at the saved shell parameters, then optimizes the torus, free–free and Area 1 face without changing those shell parameters. The default direct mesh uses the higher-resolution settings of `show_exposed_wall_mcmc.py`; `--standard-resolution` uses a smaller mesh. `shared_dust_lobe_mass_direct_fixed_nuisance.json` records the free and 5-solar-mass high-resolution transfer check before adjustment of any nuisance parameters.

The likelihood contains no molecular-gas or extinction diagnostic. For a comparison based on the observed thickness and survival of the outer molecular layer, see [Smith & Ferland (2007), §V.1](https://arxiv.org/html/astro-ph/0610530#S5.SS1). Their 15–35 solar mass estimate scales the density from a stratified photoionization model by the adopted molecular-shell volume and filling factor. There is no direct identification of that radial zone with the two lateral column phases of this fit.

From the free-mass optimum down to 4 solar masses, the dense-phase column normalization is at the emulator ceiling (the column of a smooth 36-solar-mass shell). Lower lobe masses are achieved mainly by lowering its global filling parameter from 0.20 at the optimum to 0.089 at 5 solar masses and to its lower bound of 0.06 at 4 solar masses. This depends on the permitted column and filling ranges.

In the emulator refits, the transmitted torus supplies 62% of the integrated 100 μm flux at the free optimum, 72% at 5 solar masses in the lobes, and 74% at 4 solar masses. Its 18 μm share stays below 10% across these cases. The high-resolution 5-solar-mass check at fixed parameters raises the integrated 18 μm flux from 71.8 to 77.4 kJy, compared to 73.3 kJy for the directly evaluated free-mass fit and 57.4 kJy in the legacy ISO continuum.
