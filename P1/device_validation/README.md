# Device data used in Section 11

Three operating stellarators provide experimental checks of different parts of the proposed test. Only the two-period reference geometry was used to construct the currents satisfying all three matching constraints.

| Device | Experimental data | Model inputs | What this comparison tests |
|---|---|---|---|
| W7-X | Published lobe widths and plotted uncertainty endpoints from five nominal 100 A phase settings. | Public 70-coil polygons, published seven superconducting supply settings, separate documentation of trim winding turns, module assignment and commanded phase convention. | Local island width at matched **commanded** winding loading. These images do not provide measured normal-field RMS, the reference twelve-turn return or the O–X flux. |
| MUSE | Princeton archive, experimental images at both beam directions, raw fluorescent-rod exposures and associated calibration recipes. | Archived equilibrium, guiding-centre and emitter-shadow calculations, plus public MUSE coil and magnet design. | Sensitivity of apparent crossing patterns to the probe; section-coordinate reconstruction against held-out spots. |
| CNT | Published calibrated electron-beam cross-sections and evidence of a three-turn resonance. | Analytical four-circle coil geometry and a coil-position fit calibrated at current ratio 3.68. | Transfer of a coil model to the 3.18 setting and comparison with the observed rational topology. |

## Reproduce the key numbers

Use Python 3.12 and the repository requirements. Run the commands from this directory. The table audit and W7-X calculations run offline. Fetch the selected MUSE files before running the beam-direction analysis.

~~~sh
python verify_device.py --tables-only
python w7x_main/main_field.py
python w7x_main/matched_commands.py
python muse/archive_access.py --fetch-inputs
python verify_device.py
python muse_direction/beam_direction.py
python device_figure.py
~~~

The w7x, muse and other subdirectories document their detailed reconstruction commands, provenance and limits. The two W7-X companion publications describe the same campaign. The local comparisons use one five-phase experiment. The MUSE archive includes camera images and numerical results in separate files. The full verifier independently checks the 81 downloaded upstream members against their SHA-256 records and the CRCs in the official archive index.

## W7-X geometry and current commands

The file w7x_main/coils.w7x is the unmodified VMEC++ reference geometry. Its MIT license is included. The file represents all 70 superconducting windings with oriented polygons and turn counts. The kernel integrates the finite straight segments and traces the magnetic field through successive 72-degree field periods. The magnetostatic model uses the seven settings in Table 1 of the experimental paper. The winding polygons exclude the external trim coils. The nominal geometry check verifies access to the 1/2 rational surface. It does not supply a full as-built island prediction.

- [Public main-winding file at the fixed repository commit](https://github.com/proximafusion/vmecpp/blob/70e9b8bf5fd6bda836c89c012bc06a465be32e80/src/vmecpp/cpp/vmecpp_large_cpp_tests/test_data/coils.w7x)
- [Lazerson et al., W7-X measurements, Table 1 and figures 11–13](https://doi.org/10.1088/0029-5515/56/10/106005)
- [Sunn Pedersen et al., W7-X diagnostic and companion measurements](https://doi.org/10.1038/ncomms13493)
- [Lazerson et al., W7-X trim waveform convention](https://doi.org/10.1088/1361-6587/aae96b)
- [Freundt et al., type-B trim winding in module 2](https://doi.org/10.1016/j.fusengdes.2013.02.031)
- [Rummel et al., 48 and 72 turns](https://doi.org/10.1080/15361055.2019.1629248)

The matched_commands script enumerates the ten possible phase pairs before using the widths. It selects all pairs for which the signed type-B current is unchanged and the four type-A currents are permuted. A nominal waveform reconstruction cannot certify simultaneous current readback or dissipated power in individual coils. The observed widths depend on the noncircular cross-section and the angular location of the lobe.

## MUSE direction control

The comparative input consists of co365exp.jpg and counter365exp.jpg (experimental composites), and co365.png and counter365.png (model-only panels). They are Fig. 9 members of the authors' ZIP, retrieved with the documented download command. They are independent of the raw-photo experiment in the muse subdirectory. Two beam directions do not give independent magnetic realizations; the purpose is a diagnostic control at one fixed magnetic setting. The paper gives 365.5 A in the caption and approximately 365 A in the text, which also identifies the counter-travelling panel. [Experimental paper](https://doi.org/10.1088/1361-6587/ae1870) · [Princeton Data Commons original archive and license](https://doi.org/10.34770/sdmb-h590).

The image statistic uses nine radial bins in an ellipse scaled to the illuminated region of each image. The nominal threshold is 35% of the 99.5th percentile of green intensity. The sensitivity table varies the threshold (20%, 35%, 50%), ellipse-tail quantile (0.5%, 1%, 2%), angular bin count (24, 36, 48) and centre shift (−0.06, 0, +0.06 ellipse semiaxes in each coordinate). All nine profile bins enter the model score. Each setting uses the same algorithm across both directions and models. The reference origin, independent image crops, model marker density, different launch populations and optical point-spread function restrict the interpretation. The comparison measures relative pixel coverage without inter-image spatial registration. It supplies neither flux units nor a measured magnetic-island width.

The original source for the CNT check is [Hammond et al., PPCF 58, 074002 (2016)](https://doi.org/10.1088/0741-3335/58/7/074002). Further details and model provenance are provided in other/.

