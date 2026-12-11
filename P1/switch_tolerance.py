"""Fixed-current tolerance audit for the 12 matched magnetic switches.

Run from the repository root with ``python P1/switch_tolerance.py`` after
producing fields.npz, design.json, switch_currents.npz and harmonic_controls.npz.
The only output is results/switch_tolerance.csv. All RMS values refer to the
same area-weighted incremental normal field as matched_switch.py (96 x 48).
One hardware draw is common to both arms, both scales and all 12 archived cases.
The two error mechanisms are sampled separately, with no current re-optimization.
Gain cases report both unbounded delivery and a hard cap on the 72 delivered
circuit currents. Pooled quantiles weight the 12 fixed benchmark cases equally.
"""
import os

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import csv
import json
import numpy as np

from experiment import OUT, circuits, columns
from geometry import public_coils

SEED = 5122026
DRAWS = 4096


def norms_under_response(residual, response, errors):
    """Evaluate ||r + D e|| for each draw using the small matrix D.T @ D."""
    gram = response.T @ response
    squared = (residual @ residual + 2 * (errors @ (response.T @ residual))
               + np.sum((errors @ gram) * errors, axis=1))
    return np.sqrt(np.maximum(0., squared))


def field_samples(rminus, rplus):
    mean = (rminus + rplus) / 2
    return {'abs_gap_uT': 1e6 * np.abs(rplus - rminus),
            'signed_gap_uT': 1e6 * (rplus - rminus),
            'abs_gap_pct': 100 * np.abs(rplus - rminus) / mean,
            'pair_mean_uT': 1e6 * mean}


def summary(case, cause, sigma, unit, sample):
    row = dict(case=case, cause=cause, sigma=sigma, sigma_unit=unit,
               draws=len(sample['abs_gap_uT']), seed=SEED)
    for key in ('abs_gap_uT', 'abs_gap_pct', 'pair_mean_uT'):
        row[key+'_median'], row[key+'_p95'] = np.quantile(sample[key], [.5, .95])
    row['signed_gap_uT_median'] = np.median(sample['signed_gap_uT'])
    if 'harmonic_gap_um_rad' in sample:
        gap = sample['harmonic_gap_um_rad']
        row['linear_hplus_gt_hminus_fraction'] = np.mean(gap > 0)
        row['linear_hplus_minus_hminus_um_rad_p05'] = np.quantile(gap, .05)
        row['linear_gap_over_nominal_p05'] = np.quantile(sample['gap_over_nominal'], .05)
        row['linear_gap_over_nominal_median'] = np.median(sample['gap_over_nominal'])
        row['either_arm_above_1000At_fraction'] = np.mean(sample['above_cap'])
        row['either_arm_prelimit_above_1000At_fraction'] = np.mean(sample['prelimit_above_cap'])
    return row


def hardware_currents(C, physical):
    command = (C.T @ physical) / C.sum(axis=0)
    np.testing.assert_allclose(C @ command, physical, rtol=0, atol=1e-10)
    return command


def gain_samples(field_circuit, h_circuit, residuals, h0, nominal_gap, commands, gains, hard_cap):
    rms, harmonic = [], []
    prelimit = np.zeros(len(gains), dtype=bool)
    delivered_above = np.zeros(len(gains), dtype=bool)
    for r, base_h, cmd in zip(residuals, h0, commands):
        delivered = (1 + gains) * cmd
        prelimit |= np.any(abs(delivered) > 1000., axis=1)
        if hard_cap:
            delivered = np.clip(delivered, -1000., 1000.)
        delivered_above |= np.any(abs(delivered) > 1000., axis=1)
        delta = delivered - cmd
        rms.append(norms_under_response(r, field_circuit, delta))
        harmonic.append(np.linalg.norm(base_h + delta @ h_circuit.T, axis=1))
    gap = harmonic[1] - harmonic[0]
    sample = field_samples(*rms)
    sample.update(harmonic_gap_um_rad=gap * 1e6, gap_over_nominal=gap / nominal_gap,
                  above_cap=delivered_above, prelimit_above_cap=prelimit)
    return sample


def direct_spot_checks(dat, residuals, E, standard_draw):
    # Independent nonlinear finite translations of the 16 original displaced
    # filaments, holding trim loops, injection currents and the normal grid fixed.
    x = np.ascontiguousarray(dat['X'].reshape(-1, 3))
    n = np.ascontiguousarray(dat['N'].reshape(-1, 3))
    area = dat['area'].ravel()
    w = np.sqrt(area / area.sum())
    p, v, i = public_coils()
    displaced = p + dat['shifts'][0, :, None, :]
    base = columns(x, n, displaced, v, i).sum(axis=1)
    rows = []
    for mm in (.1, .25):
        delta = standard_draw.reshape(16, 3) * (mm * 1e-3)
        shifted = columns(x, n, displaced + delta[:, None, :], v, i).sum(axis=1)
        direct = (shifted - base) * w
        linear = E @ delta.ravel()
        exact_rms = [np.linalg.norm(r + direct) for r in residuals]
        linear_rms = [np.linalg.norm(r + linear) for r in residuals]
        stats = field_samples(*[np.array([x]) for x in exact_rms])
        row = summary(0, 'translation_direct_draw0', mm, 'mm_per_axis', stats)
        row['direct_minus_linear_signed_gap_uT'] = 1e6 * (
            (exact_rms[1]-exact_rms[0]) - (linear_rms[1]-linear_rms[0]))
        row['linear_delta_vector_relative_error'] = np.linalg.norm(direct-linear) / np.linalg.norm(direct)
        rows.append(row)
    return rows


def main():
    rng = np.random.default_rng(SEED)
    geometry_draws = rng.standard_normal((DRAWS, 48))
    gain_draws = rng.standard_normal((DRAWS, 72))
    conf = json.loads((OUT / 'design.json').read_text())
    C = circuits(conf['pair_count'], conf['split_order'][:8])
    assert C.shape == (128, 72) and np.all(C.sum(axis=1) == 1)
    assert np.count_nonzero(C.sum(axis=0) == 2) == 56
    rows, groups = [], {}
    with np.load(OUT / 'fields.npz') as dat, np.load(OUT / 'switch_currents.npz') as currents, \
            np.load(OUT / 'harmonic_controls.npz') as hdata:
        A, E, y = dat['A'], dat['E'], dat['y']
        H, offsets = hdata['validation_H'][:2], hdata['validation_rhs'][:, :2]
        field_circuit, h_circuit = A @ C, H @ C
        cases, arms, published = currents['case'], currents['arm'], currents['currents_At']
        assert np.array_equal(np.unique(cases), np.arange(12))
        for case in range(12):
            ids = [np.flatnonzero((cases == case) & (arms == arm)).item() for arm in ('minus', 'plus')]
            physical = published[ids]
            residuals = [y[case] + A @ u for u in physical]
            nominal_rms = [np.linalg.norm(r) for r in residuals]
            np.testing.assert_allclose(*nominal_rms, rtol=1e-12, atol=1e-20)
            commands = [hardware_currents(C, u) for u in physical]
            h0 = [offsets[case] + H @ u for u in physical]
            nominal_gap = np.linalg.norm(h0[1]) - np.linalg.norm(h0[0])
            assert nominal_gap > 0
            if case == 0:
                checks = direct_spot_checks(dat, residuals, E, geometry_draws[0])
            for sigma in (.1, .25):
                # E is the nominal-geometry translation derivative in T/m;
                # y[case] retains the exact, originally imposed displacements.
                errors = geometry_draws * (sigma * 1e-3)
                rms = [norms_under_response(r, E, errors) for r in residuals]
                sample = field_samples(*rms)
                key = ('main_translation_linear', sigma, 'mm_per_axis')
                rows.append(summary(case, *key, sample))
                groups.setdefault(key, []).append(sample)
            for sigma in (.1, 1.):
                errors = gain_draws * (sigma * .01)
                for name, hard_cap in [('circuit_gain', False), ('circuit_gain_hard_cap', True)]:
                    sample = gain_samples(field_circuit, h_circuit, residuals, h0, nominal_gap,
                                          commands, errors, hard_cap)
                    key = (name, sigma, 'percent_per_circuit')
                    rows.append(summary(case, *key, sample))
                    groups.setdefault(key, []).append(sample)
    for key, group in groups.items():
        pooled = {name: np.concatenate([s[name] for s in group]) for name in group[0]}
        rows.append(summary('all', *key, pooled))
    rows.extend(checks)
    with (OUT / 'switch_tolerance.csv').open('w', newline='', encoding='utf-8') as file:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
