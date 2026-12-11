"""Audit current mapping, response norms and resolved shooting classifications."""
import numpy as np
import pandas as pd
from experiment import OUT


def run():
    fields = np.load(OUT / 'fields.npz')
    controls = np.load(OUT / 'harmonic_controls.npz')
    table = pd.read_csv(OUT / 'harmonic_control.csv')
    assert len(table) == 36 and table.groupby('case').layout.nunique().eq(3).all()
    for i, row in table.iterrows():
        current = controls['physical_currents_At'][i]
        case = int(row['case'])
        error = fields['y'][case]
        ratio = np.linalg.norm(error + fields['A'] @ current) / np.linalg.norm(error)
        np.testing.assert_allclose(ratio, row.total_field_ratio, atol=1e-13)
        np.testing.assert_allclose(np.abs(current).max(), row.max_At, atol=1e-10)
        assert np.abs(current).max() <= 1000 + 1e-9
        for grid, column in [('design', 'surrogate_norm_m'), ('validation', 'fine_surrogate_norm_m')]:
            residual = controls[grid + '_rhs'][case] + controls[grid + '_H'] @ current
            np.testing.assert_allclose(np.linalg.norm(residual), row[column], atol=1e-17)
        np.testing.assert_allclose(np.hypot(row.fundamental_nonlinear_m, row.second_nonlinear_m),
                                   row.fine_nonlinear_norm_m, atol=2e-17)
    piv = table.pivot(index='case', columns='layout', values='fine_nonlinear_norm_m')
    assert (piv.harmonic8 < piv.joint8).all()
    roots = pd.read_csv(OUT / 'harmonic_periodic_points.csv')
    assert (roots.closure_m < 5e-10).all()
    assert ((roots.determinant - 1).abs() < 1e-5).all()
    for (case, layout), subset in roots.groupby(['case', 'layout']):
        fine = subset[subset.steps == 384]
        coarse = subset[subset.steps == 192]
        assert set(fine.orbit) == set(coarse.orbit)
        for i in fine.orbit:
            r1 = float(coarse.loc[coarse.orbit == i, 'Greene_residue'].iloc[0])
            r2 = float(fine.loc[fine.orbit == i, 'Greene_residue'].iloc[0])
            assert np.sign(r1) == np.sign(r2)
            assert abs(r1 - r2) < max(2.e-6, .02 * abs(r2))
        print('5/12 roots', case, layout, list(fine.Greene_residue))
    print('Harmonic response and periodic-point checks passed.')


if __name__ == '__main__':
    run()
