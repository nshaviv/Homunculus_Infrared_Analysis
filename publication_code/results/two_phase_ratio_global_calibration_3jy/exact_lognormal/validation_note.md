# Validation note: identifiable ratio model with global calibration

## Specification implemented

The fit has 11 sampled coordinates: 10 identifiable physical coordinates and
one positive global calibration amplitude `A`.  The same `A` multiplies the
complete predicted flux at every wavelength in Area 1 and Area 2.  For Area 2,
the independent foreground emission and foreground-attenuated rear emission
are physically formed and summed first.  `A` changes only the reported flux;
it does not enter optical depths, columns, temperatures, grain sizes,
LOS/radial conversions, or masses.  This is the literal interpretation of
"multiplies everything."

The prior is `A ~ Normal(1, 0.15^2)` with `A>0`.  Linear flux errors are
`sqrt((0.05 F_obs)^2 + (3 Jy)^2)` and are propagated into the adopted
log10-flux likelihood.  The temperature law remains beta=0, Area-2 front/rear
projected masks remain independent, and no post-fit scale correction is used.

## Principal posterior results

- `A` = 1.0415 (-0.139, +0.144).
- `log10(rho_dense/rho_rare)` = 2.103 (-0.102, +0.102).
- Posterior-median-parameter chi-square is 52.041; the posterior chi-square median and 16–84% interval are 59.146 [55.558, 63.967].
- LOS-corrected Area-1 mass = 1.9353 (-0.539, +0.855) Msun.
- LOS-corrected Area-2 foreground mass = 5.4114 (-1.56, +2.65) Msun.  The rear consistency value is not added as a second Homunculus.

The joint-fit figure and spectrum tables use posterior-predictive medians and
16–84% bands, not a MAP curve.  The mass table contains posterior medians and
16–84% intervals only; no MAP mass is used.

## Parameter count and calibration/column trade-off

The numerical prediction Jacobian has rank 11 for 11 fluxes
and 11 sampled coordinates, giving an ordinary residual count of
11-11=0.
The informative calibration prior still contributes information, so a reduced
chi-square interpretation is not appropriate.

The largest absolute Pearson correlation between `A` and the three fitted log
columns is 0.5342;
their joint linear R-squared for predicting `A` is
0.4035.
This is classified as moderate posterior degeneracy.  It is not an exact null
direction if the Jacobian remains full rank; optical-depth nonlinearity and
the two spectral shapes can break a pure amplitude-column scaling symmetry.

## Convergence

Mean acceptance fraction is 0.2907.
Estimated autocorrelation times span
249.6–406.8
steps; estimated ESS spans
2212–3606.
The largest walker-split Rhat heuristic is
1.0321.  The sampler used a
fixed step count and no autocorrelation-time stopping rule.
