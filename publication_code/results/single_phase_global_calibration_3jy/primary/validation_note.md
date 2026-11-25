# Single-phase global-calibration validation

This independent run preserves the archived fixed optical depths, composition,
power-law grain distribution, data, and LOS/radial mass calculation.  It adds
one positive global calibration amplitude shared by both areas and all
wavelengths.  Pointwise errors are `sqrt((0.05 F_obs)^2 + (3 Jy)^2)` and the
log-flux likelihood uses the exact moment-matched lognormal width
`sqrt(log(1+(sigma_F/F_obs)^2))/ln(10)`.

The posterior calibration amplitude is 0.3656
[0.3318, 0.4022].  Chi-square at the
posterior-median parameter vector is 191.902
(121.349 Area 1 and 70.553 Area 2).  There are 11 positive fluxes and
6 sampled coordinates, hence 5 ordinary residual degrees of freedom.  The
prediction Jacobian rank is 6/6.

The fitted amplitude is not credible as a 10%-20% device-calibration
correction: it requests a factor-of-2.7 reduction and lies more than four
prior standard deviations below unity.  It must therefore be interpreted as
evidence of single-phase normalization/model inadequacy, not as a measured
calibration offset.  The strongest posterior-median residuals are Area 1 at
10.25 microns (-7.44 sigma), 12.46 microns (+6.43 sigma), and 17.95 microns
(+4.89 sigma), plus Area 2 at 4.76 microns (-4.72 sigma) and 24.45 microns
(-5.00 sigma).  These five points contribute 168 of the total 192 chi-square.

LOS-corrected masses are
1.8555 Msun for Area 1
and 1.4672 Msun for
Area 2 (posterior medians).  Principal curves, bands, parameters, and masses
are posterior summaries; no MAP curve or MAP mass is used.

The archived LOS-corrected masses were 1.3781 and 1.0897 Msun.  The new
medians are 34.65% larger in both areas because the inferred median opacity at
18 microns falls from about 1208 to 897 cm2/g.  Temperatures rise from the
archived medians 152.8/213.7 K to 182.5/270.9 K as they trade strongly against
the global amplitude.  The amplitude correlations with the two temperatures
are -0.953 and -0.965.

Mean acceptance is 0.4517; estimated
autocorrelation times span 95.2-
103.8 steps, ESS spans
9636-
10504, and the
largest walker-split R-hat heuristic is
1.0064.  The sampler was
fixed-length and used no tau-based stopping rule.  Archived single-phase
source and result files were not overwritten.
