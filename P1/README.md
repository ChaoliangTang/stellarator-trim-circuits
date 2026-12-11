# Reproducing the full-torus circuit study

The reference figures and computed tables are included. The example uses public Fourier coil geometry and a new circular trim-coil layout. All geometry and field-line calculations run locally on a CPU. The scripts read inputs relative to their own directory, and the reference calculation includes all three geometry inputs.

## Inputs

Three unchanged files in `input/` contain the Giuliani configuration with a 24 m base-coil length setting and nine optimization surfaces. They come from [SIMSOPT, commit 05258a65d5673ae66475fa7eef951bca0e6d123b](https://github.com/hiddenSymmetries/simsopt/tree/05258a65d5673ae66475fa7eef951bca0e6d123b/src/simsopt/configs). The upstream licence is in `SIMSOPT-LICENSE.txt`. Bytewise SHA-256 hashes are recorded in `results/design.json`. The names of ranks and case numbers in the arrays and CSVs use zero-based indexing.

## Run order

Use Python 3.12 and install `requirements.txt` in a virtual environment. For the reference run, BLAS and OpenMP were each limited to one thread. The public geometry is evaluated by direct Fourier reconstruction and Biot–Savart quadrature, so SIMSOPT itself is optional.

```sh
python -m pip install -r requirements.txt
python experiment.py
python correlation.py
python validation.py
python resonance.py
python target_return.py
python fixed_points.py
python manifold.py
python harmonic_control.py
python harmonic_orbits.py --workers 4
python check_harmonics.py
python figures.py
```

`experiment.py` creates the working files used by all later scripts. `resonance.py` must run before `target_return.py`. `fixed_points.py` requires the nominal return Jacobian from `target_return.py`. The unbounded covariance calculation ranks differential control fields, and the subsequent active-set solves enforce the actual circuit limits.

## Numerical outputs

- `results/design.json` records the geometry-grid indices of the trim pairs, rank ordering, empirical linearization errors, numerical projector check and hashes. `results/fields.npz` stores the full weighted error and response matrices, nominal fitted surface, trim geometry, translation draws and the physical currents for the field-line benchmarks.
- `results/correction.csv` contains all 672 cases from the three ceilings, seven layouts and 32 displacements. The rows of `correction_currents.npz` correspond in order to that table. `random_layouts.csv` gives every comparison across 16 randomly selected layouts and all 32 translations. `correlated_shifts.csv` shows the analytic and measured variance decomposition.
- `results/fieldlines.csv` stores section coordinates and displacements for direct field-line tests. `refined_fields.csv` repeats the normal-field comparison on a finer independent surface representation. `validation.json` reports wire distances and temporal and spatial resolution checks.
- `results/twelve_return.csv` contains the two-section return observable with currents chosen by the surface objective. `periodic_orbit.json` contains the nominal shooting result. `joint_objective.csv` gives independently traced twelve-turn measurements after joint correction. The rows of `joint_currents.npz` correspond to this table. `return_jacobian_m_per_At.npy` and `joint_diagnostics.json` document the derivative and the current-step refinement.
- `results/periodic_points.csv` and `periodic_point_trials.csv` contain shooting diagnostics for the representative 5/12 orbit test. `manifold_paths.csv` and `manifold_crossings.csv` record forward unstable and backward stable trajectories and their intersections with the radial section through the corrected elliptic point.
- `results/harmonic_control.csv` contains independent full-field evaluations after augmenting the surface and return objectives with two real resonant harmonic pairs. `harmonic_controls.npz` stores the physical currents in matching row order, as well as the design and validation operators and right-hand sides. `harmonic_grid.csv` gives the representative-case Fourier coefficients on three angular grids and for an alternative radial interpolation bracket. `harmonic_periodic_points.csv` records the separate nonlinear shooting test. Periodic trajectories are identified by comparing all twelve intersections at the same time resolution.

The plotting calls in `figures.py` reproduce the five figures from the initial calculation. The scripts below produce the additional figures. `check_harmonics.py` audits the archived response matrices, currents, projection norms and shooting refinements. `geometry.py` contains a standalone magnetic-axis and section-trace diagnostic. The CSVs generally give per-realization values, so the ratio of the tabulated medians can differ from the median of the paired ratios.

## Matched switches and calibrated returns

Run the commands below from `P1/` after the initial calculations. Each active and sham switch uses the same 64-pair physical array, with eight pairs split into independent circuits. The archived `currents_At` arrays contain 128 physical loop currents. The squared-current sum counts every loop. The case numbers refer to fixed main-coil displacement realizations.

```sh
python matched_switch.py
python switch_sham.py
python switch_exact_return.py
python switch_validation.py field
python switch_validation.py field --sham
python switch_validation.py field --exact
python switch_validation.py orbits --workers 1
python switch_validation.py orbits --sham --workers 1
python switch_validation.py orbits --exact --workers 1
python switch_widths.py --workers 1
python switch_widths.py --sham --workers 1
python switch_widths.py --exact --workers 1
python ribbon_flux.py original --workers 1
python ribbon_flux.py switch --workers 1
python ribbon_flux.py sham --workers 1
python ribbon_flux.py exact --workers 1
python switch_results.py
python switch_symmetry.py
python switch_tolerance.py
```

| Current set | Surface field and 5/12 harmonic | Closed-orbit flux | Forward/backward branch cuts |
|---|---|---|---|
| Active, matched linear return | Cases 0–11 | 0, 2, 11 | 0, 2, 11 |
| Sham, zero design fundamental drive | Cases 0–11 | 2 | 2 |
| Calibrated actual return | 0, 2, 11 | 0, 2, 11 | 2 |

`switch_exact_return.py` independently calibrates each active pair at the original seed using the difference of the two directly traced section-return vectors. It saves each completed alignment in order 2, 0, 11. Wait for all three before running the exact-arm field, orbit and synthetic-probe commands. `switch_exact_design.csv` gives the two components and their arm difference at 192, 384 and 768 steps per turn. `switch_exact_iterations.csv` records the current search. Equality of the design-surface RMS is checked on the original 96 × 48 grid. The `*_validation.csv` tables independently evaluate the area-weighted RMS on a 144 × 72 grid, the full-field drift harmonics on a 192 × 128 chart, and the two-section return.

`ribbon_flux_*.csv` reports signed O-minus-X line actions and the independently integrated magnetic flux through the oriented connecting ribbon. Both closed orbits make twelve full toroidal turns. The columns also record the cyclic shift of the X trajectory used to align the endpoints, the toroidal step count and the transverse Gauss order. `switch_summary.csv` uses 384 steps and order 8 for flux and 384 steps with a 10 µm launch for each reported branch separation. A shared-cut width is available only when both branches reach that cut. The calibrated-arm width entries for cases 0 and 11 are empty. `switch_symmetry.json` contains the single undisplaced, half-torus-rotation control constructed from the case-2 current direction.

`switch_tolerance.csv` contains measurements from 4,096 seeded hardware draws per perturbation level, applied to both arms of each of the twelve fixed active pairs. The translation response uses the nominal field derivative and has a direct finite-translation check on one displacement pattern at both amplitudes. Current gains are applied once per circuit, including both loops of every series pair. Separate rows give unconstrained delivery and ±1,000 At hard limiting. The harmonic under gain error uses the refined linear response model. The output reports the fraction of trials that preserve the plus/minus ordering.

## Local manifold intersections for the original corrections

```sh
python island_experiment.py --cases 2 0 11 --layouts joint8 harmonic8 untrimmed --workers 1
python island_experiment.py --report
python island_experiment.py --check-source
```

`island_*_shooting.csv`, `*_paths.csv` and `*_crossings.csv` contain the forward and reverse shooting results, the traced manifold branches and their section crossings. The reported separation is the distance in R between the two intersections at a specified Z. The two-resolution and seed-amplitude comparisons are in `island_comparison.csv`. The reverse saddle solve for untrimmed case 0 exceeded its closure tolerance, recorded in `island_0_untrimmed_failure.csv`. Its fine-grid widths remain empty. `--check-source` independently doubles the source-filament quadrature at the archived elliptic, hyperbolic and intersection coordinates for all eight resolved case/layout combinations. `ribbon_flux.py original` evaluates original joint and harmonic currents in cases 0, 2 and 11 and the untrimmed field in case 2.

## Synthetic finite-section probe and readout noise

```sh
python return_probe.py --workers 1
python return_probe_analysis.py --selected-only --workers 1
python return_probe_analysis.py --sham-only --workers 1
python return_probe_analysis.py --exact-only --workers 1
python return_probe_analysis.py
python return_probe_noise.py
python return_probe_verify.py
python verify_revision.py
```

The trace runner reuses existing phase-scan files in `results/probe_traces/`. To repeat the integrations from scratch, run in a copy with a fresh trace directory. Each row contains the physical launch and return coordinates (R,Z), the inferred radial displacement and the launch phase. The design sample has 31 phases. The independent sample has 43 offset phases. Numerical refinement doubles the steps per toroidal turn for the designated traces. `--selected-only` takes the current fraction chosen from the two design endpoints and traces it on the validation grid. It also traces both active switch arms. The `--sham-only` and `--exact-only` commands add the appropriate arm pair in cases 2, 0 and 11. The final analysis reconstructs coefficient vectors and tests the previously selected current fraction. `probe_exact_comparison.csv` gives the three calibrated-arm contrasts, their matched linear and sham comparisons, and the effect of coherent readout errors on statistical power. `probe_noise.csv` and `probe_coherent_error.csv` give detection power under the stated readout models. `return_probe_noise.py` perturbs the archived coordinate pairs and inverts the section chart to test the analytic noise calculation. These are synthetic observations with assumed noise amplitudes.

`return_probe_verify.py` checks the section records, Fourier coefficients and byte hashes against the delivered manifest. Use `python return_probe_verify.py --write-manifest` only when intentionally creating a new manifest after a fresh numerical run or platform-dependent figure regeneration. `verify_revision.py` independently computes current norms and surface errors, checks actual return differences, signed Stokes fluxes, orbit closures, locally resolved widths, tolerance metadata and the synthetic section coordinates and coefficients. It can be run directly on the delivered results without running the expensive field-line calculations. During a partial recomputation, `python verify_revision.py --allow-pending` lists missing validation products. The ordinary command requires all of them.
## Archived device measurements

Section 11 uses W7-X trim-coil phase scans, original MUSE electron-beam images and a held-out CNT current setting. The measured records, digitized coordinates, hardware assumptions and reconstruction scripts are described in `device_validation/README.md` and its instrument-specific subdirectories. Run `python device_validation/verify_device.py --tables-only` from this directory to check the delivered tables offline. After restoring the MUSE members, omit the flag to verify the original image inputs. Run `python verify_revision.py` to check the numerical switch prediction in Sections 1–10.

