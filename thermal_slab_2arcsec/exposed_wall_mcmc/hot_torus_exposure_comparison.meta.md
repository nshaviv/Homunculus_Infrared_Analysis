# Hotter knot-free torus at three direct exposures

OpenCode session `ses_dc88dd39bffet6A69aPKabJsTk`. Extends the [finite-screen, short-ISO models](olivine_fit_torus_visible_0.1_finite_screen_knot_comparison_short_iso.meta.md). The opening is fixed independently to 0, 0.10, and 0.20, the knot area is exactly zero, and the warm face has a uniform 110–700 K prior (previously 110–430 K). The covered warm emission is transmitted through a dust column that retains the same total ridge mass over the covered part; the ridge remains at 80 K. The other priors, aperture likelihoods and transfer remain the same. No coupled dust heating solution was performed.

From the workspace root, in the existing MCMC environment:

```sh
python3 thermal_slab_2arcsec/mcmc_exposed_wall.py --torus-warm-visible-fraction 0 --torus-transmit-covered --no-knot --fit-short-iso --torus-warm-max 700 --pilot-steps 4200 --steps 14000 --seed 83171
python3 thermal_slab_2arcsec/mcmc_exposed_wall.py --torus-warm-visible-fraction .10 --torus-transmit-covered --no-knot --fit-short-iso --torus-warm-max 700 --pilot-steps 4200 --steps 14000 --seed 83181
python3 thermal_slab_2arcsec/mcmc_exposed_wall.py --torus-warm-visible-fraction .20 --torus-transmit-covered --no-knot --fit-short-iso --torus-warm-max 700 --pilot-steps 4200 --steps 14000 --seed 83191
python3 thermal_slab_2arcsec/mcmc_exposed_wall.py --torus-warm-visible-fraction 0 --torus-transmit-covered --no-knot --fit-short-iso --torus-warm-max 700 --reuse-pilot --steps 32000 --seed 83271
python3 thermal_slab_2arcsec/show_hot_torus_exposure.py
```

Each fit uses three 64-walker ensembles and discards the first half of production. The comparison JSON includes the slope of \(F_\nu\) as a function of wavelength between 5.164 and 8.009 μm: \(\ln(F_{\nu,8}/F_{\nu,5})/\ln(\lambda_8/\lambda_5)\). Slopes are transformed per draw before taking percentiles. The residual RMS uses the four fitted ISO continuum samples in this interval. All compared likelihoods use the same augmented data; the free-knot control retains its older temperature prior and is not a Bayes-factor comparison. `--direct-exposure .1` also runs the high-resolution shell validation for the 10% case.

The 32,000-step zero-opening run reuses its earlier production draws as a pilot for the independence proposal and reduces the maximum ensemble-mean rank split \(\hat R\) from 1.47 to 1.10. The corresponding maxima are 1.037 and 1.029 for 10% and 20%. The zero-opening intervals remain less stable than the other two.

As a cross-check on the best attained fit, optimize the same log likelihood without the iron prior penalty using constrained SLSQP in unit-scaled sampling coordinates. Keep the original parameter bounds and enforce the dense phase column ordering and optical-depth limits. Starting from the MAP and highest-likelihood predictive draw in each run (also from the best predictive draw above 560 K for the fully covered case), the best local log likelihoods are −23.45, −23.26 and −25.15 for 0%, 10% and 20%. The fully covered fit has two local solutions: about 378 K and 8.4 solar masses, or 618 K and 31.2 solar masses. Both overpredict 7 μm. The same check at 10% with a free knot and the 430 K limit gives −20.70. These are local optima; no evidence ratio was computed.

Holding the 10%-opening MAP columns and area fixed, raising the warm face from 414 K to 500 K flattens the 5–8 μm slope from 3.27 to 2.20, while raising 7 μm from 11.57 to 21.38 kJy. Thus the warmer color at fixed geometry also changes the normalization. The sampler refits area and the warm/ridge mass split to the full spectrum.
