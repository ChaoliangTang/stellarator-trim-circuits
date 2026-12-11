# Stellarator trim circuits

This repository tests how the wiring of planar trim coils changes the correction of symmetry-breaking field errors in a stellarator. The reference calculation uses the public two-field-period Giuliani vacuum configuration, 128 circular trim loops arranged in 64 pairs, and prescribed displacements of the main coils. It evaluates the normal field, finite-turn returns, periodic orbits, local manifold intersections and magnetic flux through an O–X ribbon. Archived observations from W7-X, MUSE and CNT test individual diagnostics on real devices. None of those devices operated the matched-current switch constructed for the reference geometry.

## Quick start

Use 64-bit Python 3.12 and run from the repository root. On Linux or macOS, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`. On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. If local activation is disabled, invoke `.\.venv\Scripts\python.exe` directly.

```sh
python -m pip install -r requirements.txt
python scripts/fetch_public_inputs.py
python P1/verify_revision.py
python P1/return_probe_verify.py
python P1/check_harmonics.py
python P1/device_validation/verify_device.py --tables-only
python P1/device_validation/other/verify.py
```

After dependency installation, all six checks run offline. The first verifies four input hashes and two license notices. The numerical audits check the archived current solutions, action–flux identity, shooting residuals, tolerances, section coordinates and Fourier coefficients. The device checks verify the matched W7-X commands and tabulated widths, MUSE spot-coordinate residuals and direction comparisons, and CNT return and periodic-orbit results. To recompute MUSE observables from the camera files, follow the dataset instructions below.

## Recompute the reference calculation

```sh
python verification/replay_baseline.py --core-only --output new-core-run
```

This creates a fresh calculation from the three supplied coil/axis files and compares its numerical tables and arrays against the deposited results. On the tested Windows machine the core calculation took about 95 seconds with one BLAS thread. The 672 controlled cases and 512 random-layout rows reproduced the archived normal-field ratios exactly. Omit `--core-only` to replay the original baseline through the five figures. The destination must be new. The script sets one thread per numerical library and accepts `--workers` for independent orbit solves. `--exact` additionally checks CSV bytes and figure pixels, which may vary with fonts or numerical libraries. The [historical baseline comparison](verification/baseline_reference.json) records a separate clean replay of 14 tables and five figures.

The [calculation guide](P1/README.md) gives the commands for the matched switches, strict return calibration, noise study, tolerance sampling and expanded figures. Most standalone scripts anchor their paths to their own location. Detailed run-order examples in that guide use `P1/` as the working directory. To generate the engineering current-schedule tables from the archived currents, run `python P1/circuit_schedule.py`. Standard simulation and plotting commands may replace numerical outputs; the clean replay keeps those outputs separate.

## Data and device checks

| Input or analysis | Included for offline use | Regeneration |
| --- | --- | --- |
| Reference device and W7-X main coils | Original inputs and the corresponding MIT notices | `python scripts/fetch_public_inputs.py --fetch` restores missing or damaged files from fixed commits. |
| W7-X phase scans | Calibrated marker values and visible error-bar endpoints, command pairs and derived fits | `python P1/device_validation/w7x/digitize.py` writes the calibrated marker table. To verify the actual figure pixels, install `requirements-pdf.txt` and run `python scripts/verify_w7x_source.py`. |
| MUSE fluorescent-rod scans | Derived spot locations, profiles, calibration, predictions and member hashes | `python P1/device_validation/muse/archive_access.py --fetch-inputs` fetches 81 selected files, approximately 143 MB uncompressed, using ranges against the public 7.93 GB ZIP. Use `--local-zip PATH` to extract and verify the same files from an existing deposit. `--direction-only` fetches the four direction-control images alone. After the full fetch, run `python P1/device_validation/verify_device.py` for SHA-256/CRC checks of all inputs and an independent image-profile comparison. |
| CNT electron-beam maps | Registered numerical beam-support cells, inferred coil poses, source-figure transform markers and independent filament-tracing results | `python P1/device_validation/other/cnt_archive.py` reconstructs the tables from a SHA-256-pinned arXiv source. `--source PATH` uses a local archive. The remaining tracing and plotting commands run offline on the shipped tables. |

For exact current conventions and experimental limitations see the [device experiments](P1/device_validation/README.md), [MUSE calibration](P1/device_validation/muse/README.md) and [CNT return tests](P1/device_validation/other/README.md). Some source files are available only from the cited publishers or repositories. This release contains derived numerical observations and original graphics; the source journal PDFs and camera exposures are retrieved separately.

## License and citation

Original software is licensed under [MIT](LICENSE). Consult [third-party notices and data attribution](THIRD_PARTY.md) for the upstream files and experimental datasets. Cite the underlying device publications when using their measurements. Each device guide links to the source publication and describes the extraction.
