# MUSE optical section measurements and held-out spot locations

Chu, Zarnstorff and Hammond archived the electron-beam photographs, acquisition logs and figure-specific analysis for the MUSE permanent-magnet stellarator. We used the original fluorescent images for two independent numerical reanalyses. The experiment measured electron trajectories near the 1/5 resonance. P1's simulated 5/12 switch uses a different device geometry, actuator system, rotational transform and observable. [Paper, *Plasma Physics and Controlled Fusion* 67, 125016 (2025)](https://doi.org/10.1088/1361-6587/ae1870) · [Princeton dataset](https://doi.org/10.34770/sdmb-h590) · [US DOE data record](https://www.osti.gov/biblio/2589044)

## Inputs and source identity

| Figure in Chu et al. | Raw frame folder inside Data_Paper/Data/RawImages | TF current | Beam voltage from log | Direction and condition |
|---|---|---:|---:|---|
| 17(c) | 0426/373 | 373 A | 177.6 V | Co, before resonant correction |
| 11(b), reproduced in 17(d) | 0515/360 | 360 A | 177.6 V | Counter, before resonant correction |
| 18(c) | 241106/367 | 367 A | 170.7 V | Co, after resonant correction |
| 18(d) | 0719/355 | 355 A | 175.8 V | Counter, after resonant correction |

“Before” refers to the resonant correction in the paper's comparison. The acquisition logs for the earlier scans already mention alignment. Each condition has a published VMEC equilibrium, calibration-fiducial coordinates and figure-specific constant image registration. Table entries refer to the common TF supply. The index following Y in a frame name identifies the launcher scan setting. The suffix distinguishes exposures. The release contains 51 first exposures and seven additional exposures for these conditions. The 360 A log additionally mentions exposures numbered 14–19, including “immediate in” and “immediate out” settings. The public directory ends at index 13. Figure 18 describes the post-correction fitted islands as upper limits set by beam self-shadowing. We do not have a resolved post-correction width or a turn number for each fluorescent spot.

The MUSE experiment archive includes TF coil and permanent-magnet sources. The Git blob identifiers and SHA-256 hashes in `geometry_identity.json` establish that both source files are byte-identical to Qian's 2023 nominal MUSE design at commit `c9135d4de3dba54640b1d693057fd048054a424f`. This identifies which geometry was released. An exposure-specific as-built pose of every magnet cannot be inferred from those two files. [Qian et al., *Journal of Plasma Physics* 89, 955890502 (2023)](https://doi.org/10.1017/S0022377823000880) · [Versioned design source](https://github.com/tmqian/Muse-Design-Paper/tree/c9135d4de3dba54640b1d693057fd048054a424f)

`pdc_record.json` contains the official file list and public download endpoints. The 7.93 GB ZIP contains experimental and simulated data and code. `archive_inventory.csv` records its indexed members, byte counts and CRCs. `source_manifest.json` records 81 members: 77 for these optical analyses, geometry identification and attribution (142,832,100 uncompressed bytes), plus four Fig. 9 images used by the beam-direction check. Princeton's catalog assigns CC BY 4.0 to the deposit. The author-supplied README and ZIP License identify the MIT license, and Qian's original software repository lists GPL-3.0. The download list includes the deposit license. The repository distributes derived measurements and provenance; upstream camera files and source code are retrieved separately. [Machine-readable Princeton record](https://datacommons.princeton.edu/discovery/catalog/doi-10-34770-sdmb-h590.json) · [DataCite metadata](https://api.datacite.org/dois/10.34770/sdmb-h590)

## Repeat exposures and neighboring launcher indices

`optical_repeatability.py` converts image coordinates to physical section coordinates. It reads the six numerical fiducial positions per case from the calibration source as literal data, fits the calibrated rod tilt using a 115.58 mm reference length and a 20.39 mm lever arm, and projects camera rays onto the fluorescent sweeping plane. The inferred horizontal/vertical scales at the optical center range from 0.070 to 0.082 mm per pixel. These are geometric pixel scales. The optical footprint, background, calibration errors, beam drift and self-shadowing also affect any inferred trace position.

For every exposure we select fluorescent pixels with green intensity at least 100 and green excess over the larger red or blue channel at least 35, both on the original 8-bit scale. Pixels lie within the nominal 72 mm vessel radius. We divide the section into 180 geometric azimuthal intervals about the current-specific registered VMEC axis. The median radius in each interval requires at least five selected pixels. In each image pair we calculate the absolute difference between median radii at common angles. Comparison summaries require at least twelve common intervals. We use the median separation for the repeated index and the median across its available immediately preceding/following first-exposure indices. Neighboring scan indices can differ in physical launch spacing.

At the primary threshold, seven additional exposures at six nominal settings provide a comparison. The median within-index separation is **0.547 mm**, against **1.993 mm** for neighboring indices. Six of seven nominal repeats are closer than their neighboring controls. A looser intensity/excess threshold of 80/20 gives 0.329 and 1.854 mm and the same six of seven ordering. At 120/50, only one comparison retains enough angle coverage (1.041 and 3.455 mm). These values describe the selected photographs and sampling rule. They combine beam, optical and acquisition variability. The archive records one exposure per index at 355 A.

## Prediction of omitted fluorescent spots

`five_spots.py` surveys all 51 first exposures. Its exploratory selection uses fluorescent green >120 and green excess >35, merges pixels on a 4 × 4 grid with >25% occupancy, and retains four-connected components of at least five grid cells inside a 65 mm radius about the nominal vessel centre. A frame is eligible when it contains five components, each at least 6% of the largest, with consecutive angular gaps of 18° to 130° about the registered axis. Eight frames satisfy the rule, two at 373 A, four at 360 A, two at 367 A and none at 355 A. Every surveyed frame and eligibility decision is tabulated.

For each eligible frame the observed cyclic order and the number five are given. On each fold, four spots constrain two current-specific VMEC model parameters, the surface label and the initial poloidal phase. We space the samples by 2π/5 in the straight-field-line angle θ + λ and predict the omitted physical R,Z position. The registered calculations use the paper's fixed image translations, between 1.5 and 4.5 mm radially and −5 and +0.5 mm vertically across the four setups. The original registration may have used the same image series. Only the fit of the two model parameters excludes the held-out spot. Frame selection also uses the complete image. Five spots do not by themselves establish the existence, width or flux of a magnetic island.

| Held-out position model | Pooled median Euclidean error across 40 folds |
|---|---:|
| Published VMEC equilibrium and registration, straight-field-line angle | 1.304 mm |
| Same equilibrium and registration, native VMEC poloidal angle | 2.594 mm |
| Ellipse with fixed registered center and four fitted linear shape parameters | 3.364 mm |
| VMEC, straight-field-line angle, zero image translation | 4.728 mm |
| Circle with fixed registered center, fitted radius and phase | 6.393 mm |

The registered VMEC median errors are 1.173 mm at 373 A, 1.734 mm at 360 A and 0.970 mm at 367 A. Each image contributes five correlated prediction errors. The small sample and the selection of isolated bright spots limit transfer of these values to other sections and currents. The 355 A images contribute no five-spot prediction. Local electron drift, camera registration and the fitted surface label affect physical interpretation. A comparison with an unregistered model quantifies the dependence on the published translation.

The command `python plot_audit.py` creates `muse_optical_test.png` from the fetched 360 A exposure and the model comparisons.

## Reproduction and columns

Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, netCDF4 1.7.5.1.post1 and Matplotlib 3.11.2 were used. The fetcher uses the Python standard library. It requests individual ZIP members by range, checks their CRC and SHA-256 and never runs upstream scripts or loads pickled calibration objects. With the listed members present, both optical analyses and the Fig. 9 beam-direction check run offline. To work from a complete local deposit use `python archive_access.py --local-zip PATH`.

```sh
python archive_access.py --fetch-inputs
python optical_repeatability.py
python five_spots.py
python plot_audit.py
```

| File | Reconstructed quantities |
|---|---|
| `calibration.csv` | Fitted tilt, length scale, optical-center millimetres per pixel and registered axis for each condition |
| `trace_profiles.csv` | Median radius in each measured angular interval. Keys are `current_A, shot_index, exposure, green_excess_min, angle_bin` |
| `repeat_pairs.csv` | Number of common angular intervals and median/90th-percentile trace separations for each repeat/adjacent comparison |
| `spot_frame_selection.csv` | Every first-exposure filename, operating condition, segmented component count and eligibility |
| `spot_predictions.csv` | Observed and predicted R,Z in mm, held-out order, fitted surface/phase and positional error of each model; columns end in `_error_mm` |
| `muse_optical_test.png` | Section-plane measurements and predicted held-out positions with per-frame and pooled model errors |
