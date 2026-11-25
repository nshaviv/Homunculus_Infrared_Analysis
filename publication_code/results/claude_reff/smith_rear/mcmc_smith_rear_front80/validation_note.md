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

- `A` = 1.0493 (-0.139, +0.142).
- `log10(rho_dense/rho_rare)` = 1.8973 (-0.127, +0.126).
- Posterior-median-parameter chi-square is 46.423; the posterior chi-square median and 16–84% interval are 53.663 [50.08, 58.561].
- LOS-corrected Area-1 mass = 2.437 (-0.772, +1.3) Msun.
- LOS-corrected Area-2 foreground mass = 4.2493 (-1.14, +1.86) Msun.  The rear consistency value is not added as a second Homunculus.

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
columns is 0.4422;
their joint linear R-squared for predicting `A` is
0.3246.
This is classified as weak pairwise posterior degeneracy.  It is not an exact null
direction if the Jacobian remains full rank; optical-depth nonlinearity and
the two spectral shapes can break a pure amplitude-column scaling symmetry.

## Convergence

Mean acceptance fraction is 0.2832.
Estimated autocorrelation times span
295.8–458.7
steps; estimated ESS spans
1962–3043.
The largest walker-split Rhat heuristic is
1.0385.  The sampler used a
fixed step count and no autocorrelation-time stopping rule.
