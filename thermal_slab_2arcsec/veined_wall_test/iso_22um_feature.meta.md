# ISO-SWS 21–23 μm feature

OpenCode session `ses_dc88dd39bffet6A69aPKabJsTk`. Observation TDT `07100250` (1996-01-27). Morris et al. (2017), [doi:10.3847/1538-4357/aa71b3](https://doi.org/10.3847/1538-4357/aa71b3) and [arXiv:1706.05112v1](https://arxiv.org/abs/1706.05112), report partial saturation at 19.5–29 μm and a 23% absolute photometric uncertainty over 12–26.5 μm. That uncertainty cannot be used as an independent point-wise noise model.

## Scan check and inputs

- The ESA ISO download endpoint `https://nida.esac.esa.int/nida-sl-tap/data?retrieval_type=OBSERVATION&tdt=07100250&product_level=FULLY_PROC` and the archive observation page returned HTTP 503. The scan directions should be identified using `SWAASDIR=+1/-1` in the SWAA table, as specified in the [SWS Handbook §9.4](https://www.ipac.caltech.edu/iso/sws/idum/node67.html). No direction-separated comparison has been made.
- IRSA's [Mizuno et al. atlas](https://irsa.ipac.caltech.edu/data/ISO/SWS_Atlas/overview.html) products [`07100250_newsws.tbl`](https://irsa.ipac.caltech.edu/data/ISO/SWS_Atlas/spectra/07100250_newsws.tbl) and [`07100250_newpws.tbl`](https://irsa.ipac.caltech.edu/data/ISO/SWS_Atlas/spectra/07100250_newpws.tbl) do not provide coverage over 18–26 μm for this observation. The merged curve stops at 9.138 μm; the intermediate product has no entries in segments 3C or 3D, even in its original unnormalized column.
- The fit uses the published vector paths in the Morris et al. source archive. Figure 9b gives the observed spectrum and the corundum and two augite template spectra; Figure 9c gives the full published emission Model A and a duplicate observed trace for an extraction check. These panels use absolute flux axes; no Fe-subtracted close-up was used. The templates are published modeled emergent component spectra, not independently evaluated laboratory opacities or independent validation data.

```sh
curl -fL https://arxiv.org/src/1706.05112 -o morris_arxiv_source.tar.gz
MPLBACKEND=Agg python3 thermal_slab_2arcsec/check_iso_22um_feature.py morris_arxiv_source.tar.gz
```

Source SHA-256 `b4be988a027641545541623192687fe5991c6339617edabba242223435fd8add`. Requires NumPy, SciPy, Matplotlib and PyMuPDF. The two figure axes are recovered from their labeled log-scale tick positions and checked by recovering the same binned observations within 1% between panels. Bin the vector samples in 0.1 μm bins with the median to suppress narrow features. Fit 18–26 μm in kJy with equal bin weights. Test linear and quadratic continua with nonnegative emission-template scales, with and without a Gaussian depression fixed at 22 μm and trial widths of 0.45–1.10 μm (Gaussian sigma). The partial holdout omits 21–23 μm. Gaussian amplitudes depend on the continuum choice and there is no fitted covariance or significance assessment. The figure displays the quadratic continuum and 0.75 μm Gaussian. The observed peak-to-trough change is 5.44 kJy (65.14 at 20.25 μm to 59.70 at 22.55 μm); the 21–23 μm mean decrement relative to a line through the adjacent shoulders is 2.95 kJy, and relative to the published Model A it is 1.00 kJy.
