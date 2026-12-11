# A held-out magnetic mapping experiment on the Columbia Non-neutral Torus

At the measured interlocked-to-poloidal coil current ratio 3.18, an electron beam illuminated a fluorescing rod in the 90-degree toroidal section of CNT. The experimenters found a three-island structure. Separate gas-filled visualizations below current ratio 3.5 showed beam return to the electron gun after three toroidal circuits. They fitted rigid displacements of the two interlocked coils using only a different current ratio, 3.68. This directory tests whether the published fit improves a three-turn return statistic of the held-out measurements using an independent filament tracer. It also reports the less favorable one-turn result. [Hammond et al., Plasma Physics and Controlled Fusion 58, 074002 (2016)](https://doi.org/10.1088/0741-3335/58/7/074002)

## Measured section and coil reconstruction

The raw exposures and shot-by-shot ordered punctures were unavailable in the sources inspected. We extracted the original 2400 × 3000 pixel images from Figs. 2b and 13b of the versioned source archive. These are two presentations of the **same scan**. Figure axes separately register each image to millimetres. Adjacent measured surfaces alternate red and blue. The center of a 2 mm cell enters the return test only when both images contain the same color and the cell has a unique common color. There are 4,445 such cells, including many from the same surface and exposure. They must not be treated as independent observations. Rod reach, gun shadow and a possible 3 mm camera registration shift limit comparisons. [Versioned publication and source](https://arxiv.org/abs/1602.04867v2)

The two circular IL filaments have nominal centers at x = ±0.313 m, radius 0.405 m, and angular orientations from the published sine coefficients 0.255 m and 0.315 m. We normalize those rounded coefficients to keep exact circular windings. The two PF filaments have radius 1.08 m and lie at z = ±0.405 m. For the inferred-IL model we add the final three translations and two components of the normal of each IL coil from the ten vector paths in Hammond et al. Fig. 11a, with the local frames in Fig. 7 and projection rule in Sec. 5. We use the plotted signs and components where the approximate prose description differs. We leave the PF coils nominal because the direction-resolved survey poses were unavailable. The authors report upper/lower PF translation magnitudes of 5/22 mm and tilt magnitudes of 1.0/1.3 degrees. Their Figs. 13 and 14 include those PF displacements. The CSV of filament centers, normals, radii and current ratios specifies our complete simulation input. Current is normalized to one PF ampere-turn. Overall current scale cancels in vacuum tracing and shot-specific absolute currents are undetermined here. [CNT nominal coil coefficients, Yu et al. Table II](https://arxiv.org/abs/2106.05576)

## Quantitative result

Both models launch from identical measured cell centers. After one or three full toroidal turns, we measure the distance to the nearest occupied cell center of the launch color in the original experimental section. The colors repeat across flux surfaces and contain no passage index. This statistic measures consistency with the observed spatial support. It cannot assign points to a single trajectory, establish island width, or validate feedback currents.

| Forward turns | Model | Median distance (mm) | 90th percentile (mm) | Fraction within 5 mm |
| ---: | --- | ---: | ---: | ---: |
| 1 | Nominal | 4.744 | 23.405 | 0.5217 |
| 1 | Fitted IL only | 3.796 | 41.117 | 0.6018 |
| 3 | Nominal | 3.207 | 14.076 | 0.6414 |
| 3 | Fitted IL only | 1.673 | 6.289 | 0.8513 |

All 4,445 launches returned in both models. In reverse, the three-turn medians were 3.408 and 1.670 mm. With 4 mm cells in the forward direction they were 4.471 and 2.680 mm. With a common translation of the measured starts and target over eight directions of magnitude 3 mm and the unshifted origin, the three-turn median ranges were 3.033–3.316 and 1.652–1.729 mm. This tests rigid registration uncertainty. The baseline integration uses 256 fourth-order Runge–Kutta steps per turn. At 128 steps the forward three-turn medians are 3.2068 and 1.6727 mm.

Shorter three-turn travel can improve the score because the launch cell itself belongs to the target set. Across the full sample, median return distances from the initial position were 33.82 and 13.17 mm. In 494 paired cells both model trajectories moved at least 10 mm and their travel lengths agreed within a factor of 1.25. Their median travels were 15.80 and 15.84 mm, and the median distances to the measured support were 1.981 and 1.500 mm. The corresponding 90th percentiles were 5.154 and 4.991 mm. This selected subset tests sensitivity to travel and has less leverage on shape than the full-sample contrast might suggest.

The independently traced magnetic axis at ratio 3.18 has rotational transform 0.3395035 in the nominal geometry and 0.3130379 with the fitted IL shifts. At that ratio, the authors’ nominal numerical surface markers span 0.339985–0.372965 and their fully corrected markers span 0.316629–0.343120. We recovered these ranges from 18 and 13 circle centers in their vector Fig. 14. At 3.33, the corresponding ranges are 0.349735–0.376852 and 0.326222–0.353842. Only the latter brackets the laboratory three-turn resonance at each of these ratios. The source explicitly reports unresolved edge island chains for 2.92 and 3.04 in the full model. A range of closed-surface markers that excludes a rational does not generally prove absence of that island.

In the fitted-IL-only reconstruction, root solves of the third iterate at ratio 3.18 resolved two elliptic and two hyperbolic period-three orbits, each with three distinct section points. One forward map cycles each triplet. The measured data establish a three-island feature. Their coverage is insufficient to establish the two calculated elliptic families individually. The two independently traced panels use identical seeds, including six selected near computed elliptic points to illustrate the islands.

![Held-out CNT beam section and independent model traces](cnt_heldout_map.png)

An auxiliary comparison measures the distance from the registered experimental support directly to **displayed** black numerical marks in Figs. 2b and 13b. Its 2 mm common-cell median falls from 2.345 to 2.160 mm, while its RMS rises from 3.220 to 4.543 mm. The plotted sections contain different numerical start points, sampling densities and overplotting. The same-launch return test above avoids these numerical sampling differences.

## Reproduction and files

Use Python 3.12 with NumPy, SciPy, Numba, Pillow, pypdf and Matplotlib. Run the following commands in this directory. The first command verifies SHA-256 `89b0a339cd87ff51fe6517b55fad8c59cda502f45faef533a79dc8e9bfdbf57a` before opening the [arXiv v2 source archive](https://arxiv.org/src/1602.04867v2). An existing copy may be supplied with `--source PATH`. The original artwork is not redistributed.

```
python cnt_archive.py
python cnt_coils.py
python cnt_beam_return.py
python cnt_registration.py
python cnt_plot.py
python verify.py
```

- `cnt_IL_fit.csv`, `cnt_device_filaments.csv` specify the digitized displacement parameters and signed model poses. Translations and lengths are metres, normal components are dimensionless.
- `cnt_beam_cells.csv` contains registered red/blue measurement cell centers at 2 and 4 mm. `cnt_measured_return.csv`, `cnt_return_travel_control.csv` and `cnt_registration.csv` contain the equal-start comparisons, travel control and registration shifts.
- `cnt_retraced_axis.csv` and `cnt_retraced_period3.csv` provide independent axis and periodic-point convergence, monodromy and closure measurements. The loop field uses the complete elliptic integrals for a circular filament. Their arithmetic-geometric-mean evaluation is checked against SciPy.
- `cnt_iota_markers.csv` contains 298 published numerical profile markers across both panels of Fig. 14. `cnt_iota_ranges.csv` summarizes their sampled range. `cnt_map_common_2mm.csv` and `cnt_map_sensitivity.csv` compare the displayed numerical overlays.

## Other device sources examined

The H-1 heliac has published electron-beam wire-tomography measurements. A newer open coil repository contains both `coils.h1_design` and `coils.h1_measure_raw`. Historical H-1NF and reconstructed CN-H1 device versions must be distinguished. We could not establish the scan-to-file correspondence needed to treat those historical images and this survey as one discharge-matched benchmark. [ANU magnetic mapping](https://momentum.anu.edu.au/research/mp/eps/magnetic_confinement/magnetic_flux.php) · [CN-H1 equilibrium comparison](https://doi.org/10.1088/1741-4326/ae9bd6) · [Pinned example coil files](https://github.com/cdfantasy/coils2vmec/tree/98f2db5764799c2b339334b365e0225890341698/examples)

Proto-CIRCUS has reported direct electron-gun experiments with six tilted planar coils. The sources located did not include an independently identifiable matched digital scan and winding survey. [APS experiment abstract](https://meetings-archive.aps.org/mar/2018/g60/383/) · [Design and preliminary calculations](https://arxiv.org/abs/1410.2309)
