# Wendelstein 7-X vacuum mapping at five applied field phases

In the low-field W7-X mapping configuration, changing the phase of an applied toroidal mode with a 100 A nominal peak changed the measured widths of both lobes of the ι = 1/2 island. Between 0° and 144°, the measured widths increased by 10.43 cm at lobe A and 9.25 cm at lobe B. An unweighted first harmonic of applied phase accurately predicted some settings but overestimated the B-lobe width at 0° by 6.36 cm when both observations at 0° were withheld. These measurements concern the physical device at about 0.3 T in vacuum. They contain no observations of the 5/12 island, plasma transport or the correction circuits in the proposed configuration. [Lazerson et al., Nuclear Fusion 56, 106005 (2016)](https://doi.org/10.1088/0029-5515/56/10/106005)

## Measurement and calibration

The electron-beam and swept fluorescent rod provided a flux-surface map viewed by a camera. The two widths come from the two lobes in the same composite image. In the original experiment a synthetic camera calibration gave 1/6 cm per **camera** pixel. Figure 11 shows the five experimental images. Figure 13 plots their extracted lobe widths against the applied phase of the external trim-coil waveform. The reference is the centre of the module-1 trim coil, with phase increasing counterclockwise viewed from above. Table 1 lists the seven fixed main-coil current settings. The in-vessel measuring plane is tilted. The two-lobe width observable includes the effects of the noncircular rational surface, image perspective and shadowing near the launcher. [EUROfusion accepted manuscript, Figs. 4 and 11–13](https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPS1PR1615074_accepted_merged.pdf)

The reported numbers are our digitization of the authors' circle centres and visible bar caps. We verified the annotations on the native 1024 × 768 figure images from two archives. Figure 13 has 31.25 **artwork** pixels per cm, set by the 2 and 22 cm ticks at image rows 683 and 58. Figure 12 has 27 artwork pixels per cm, using the 0 and 20 cm ticks at rows 684 and 144. On Fig. 13 one artwork pixel moves a readout by 0.032 cm, or a two-setting contrast by at most 0.064 cm if each endpoint shifts by one pixel. The digitization precision is separate from uncertainty in the original apparatus. The companion paper describes the bars on its amplitude plot as the range of widths compatible with the images. Here, all phase-scan endpoints are treated as plotted bounds of unspecified statistical coverage. We leave obscured caps blank, including the low-width cap of A at −72°. We retained every plotted centre, including the less clearly determined lobe. [Nuclear Fusion, Figs. 12 and 13](https://doi.org/10.1088/0029-5515/56/10/106005) [Sunn Pedersen et al., Nature Communications 7, 13493 (2016), Figs. 7 and 8](https://doi.org/10.1038/ncomms13493)

## Equal nominal peak and whole-phase holdouts

| Switch at 100 A | Width change at A, cm | Difference of plotted endpoints, cm | Width change at B, cm | Difference of plotted endpoints, cm |
|---|---:|---:|---:|---:|
| 0° to 144° | +10.43 | +7.46 to +13.41 | +9.25 | +6.08 to +12.38 |
| 288° to 216° | +4.03 | at least +1.54 | +0.13 | −4.03 to +4.29 |

The interval for a difference takes the smallest upper-state width minus the largest lower-state width, and conversely. These intervals allow both uncertainties to act in the adverse direction. At 0° and 144° the A/B widths were 8.34/5.04 and 18.77/14.29 cm. At 288° and 216° they were 10.61/12.27 and 14.64/12.40 cm. The five individually measured supply currents and their resistive loads are absent from these figures. Any assertion about a drive norm requires the documented coil-command convention and the hardware assignment.

We fit the first angular harmonic of width from Fig. 13, `w = c + a cos(phase) + b sin(phase)`, by unweighted least squares separately for each lobe. For each of five folds we withheld both lobes at one phase. For lobe A the cross-validated root-mean-square error was 1.92 cm against 4.62 cm for the constant trained on the same four phases. For B it was 4.70 against 3.98 cm. Across both lobes, errors were 3.59 and 4.31 cm. The individual harmonic residuals can move by at most 0.104 cm for independently displaced one-artwork-pixel centre annotations, holding the axis calibration fixed. We did not use values from the authors' fitted curves.

We also withheld each possible *pair* of phases, fitted the three-parameter curve on the remaining three settings, and predicted the sign and size of the withheld contrast. Eight of ten directions were correct at each lobe. On the 0° to 144° switch, the predicted increases were 6.52 and 0.21 cm for A and B. On the 288° to 216° switch they were 6.45 and 5.72 cm. The second lobe's observed change on the latter switch has indeterminate sign within the source bars. The ten comparisons reuse five images. Among all 120 permutations of phase labels applied jointly to the two lobes, ten attain the observed leave-one-phase-out pooled error or lower. Rotations and reflections give equivalent permutations. This is a descriptive comparison of a small fixed phase scan.

**An interval test for the first harmonic.** All visible A-lobe bounds permit a common first harmonic. For B, even the best possible harmonic needs the plotted interval at each phase to be permitted a uniform additional 0.501 cm on each side. The value is the minimum uniform allowance, and the optimum has different residuals at different phases. An explicit verification uses phases (−144°, −72°, 0°, 72°) with respective weights (−0.190983, 0.309017, −0.309017, 0.190983). The weights sum to zero and annihilate both trigonometric columns. The minimum allowed contrast from the four observed intervals is +0.50096 cm. Because the absolute weights sum to one, this lower bound changes by at most 0.032 cm under independent one-pixel shifts in the endpoints at fixed calibration. A linear program attains the same bound with all five observations. Width at a camera section includes the local geometry and the influence of image coverage. This test establishes a limitation on using a sinusoidal *local width* as a predictor.

**An amplitude check at fixed 72°.** We extracted the 50, 100 and 200 A circle markers from Fig. 12. Using only the 50 and 200 A widths to interpolate linearly in the square root of peak current gives 15.79 and 12.37 cm at 100 A. The plotted values there are 15.11 and 11.81 cm. Interpolating directly in current gives 15.11 and 11.90 cm. Three amplitude settings lack discriminatory power for a scaling exponent. The 72°/100 A setting appears in both scans, whose separate plot readouts differ. The Nature Communications amplitude comparison is from the same experiment. We kept these measurements separate from the five-phase validation.

![W7-X measured lobe widths and whole-phase prediction errors](validation.png)

The bars show visible source-figure caps. In the first panel only the upper cap is separately readable for lobe A at −72°. Markers are offset by ±3° on the page for legibility. Both lobes use the nominal integer phases in every fit.

## Public data search and provenance

The EUROfusion and US DOE archives both supplied complete manuscripts with identical decoded RGB pixel arrays for Figs. 12 and 13. In the EUROfusion PDF the figures are on document pages 16 and 17, respectively, or manuscript pages 15 and 16. In the retrieved OSTI PDF they occur on document pages 15 and 16. The Nature Communications paper includes the actual composite images in Fig. 7 and the amplitude scan with distinctly labelled measured circles and simulated triangles in Fig. 8. Its data availability section provides author-request access. Europe PMC's supplementary file is the peer-review record. We checked DataCite for related identifiers for both article DOIs and searched titles for the papers and W7-X flux-surface mapping on 2026-12-11. These searches found no public shot-level dataset tied to these exact five images. The measurements here are graph-derived. No author contact was made. [OSTI manuscript](https://www.osti.gov/servlets/purl/1335163) [EUROfusion manuscript](https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPS1PR1615074_accepted_merged.pdf) [Nature Communications article, data availability](https://doi.org/10.1038/ncomms13493) [Europe PMC full-text metadata](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5141350/fullTextXML) [DataCite dataset index](https://api.datacite.org/dois)

| Source artifact | SHA-256 |
|---|---|
| EUROfusion accepted PDF | `e71f2fde16735aab454db740cb432cbf065da768de685174635ea5250731a872` |
| OSTI PDF | `a91c29289aa05381f1e9e0a19149b9df749bd60197d48f008494be743b9babbe` |
| Nature Communications PDF from co-author site | `bc3c12823e0ef5ef0592f7dfdc8d8fc59c3e51e6827fae01dba2e7a95ebb47f5` |
| Fig. 12, row-major RGB bytes | `b5a9f859508df286a4da15f4bf4cd258f810535cf32021d18911ab03b24c6b91` |
| Fig. 13, row-major RGB bytes | `be77868256ab0de646b1698e3624211446a3ed0a4f40eff8ab7c6983f4168fc2` |

## Reproduce

Run the following commands from this directory. NumPy and SciPy are used for the numerical results. The optional PDF audit additionally requires PyMuPDF and Pillow. The graph requires Matplotlib.

```bash
python digitize.py
python analyse.py
python plot.py
# Optional audit against an archived copy of the article
python digitize.py --pdf /path/to/WPS1PR1615074_accepted_merged.pdf
```

`markers.csv` preserves the source figure number, current, signed phase and modulo-360 equivalent, lobe identity, readout in centimetres and original pixel positions. `leave_phase_out.csv` and `leave_two_phases_out.csv` retain every prediction. The latter also propagates each independently visible training interval through the fitted linear contrast. A missing interval endpoint propagates on the affected side only. `results.json` includes the fitted feasible coefficients and independent lower-bound certificate for the interval test. No original paper graphics are redistributed.
