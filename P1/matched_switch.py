"""Construct paired current switches with matched field RMS and current loading."""
import json

import numpy as np
from scipy.optimize import linprog

from experiment import OUT, write_csv

CAP_AT = 1000.


def positive_and_negative_arms(A, y, J, H, offset, bias, splits):
    """Steer the fundamental, cancelling its in-phase and quadrature drives in the minus arm if accessible."""
    count = len(bias) // 2
    diff = np.eye(2 * count)[:, splits] - np.eye(2 * count)[:, count + splits]
    slack = CAP_AT - np.maximum(np.abs(bias[splits]), np.abs(bias[count + splits]))
    shape = diff * slack
    norm_gradient = (y + A @ bias) @ (A @ shape)
    loading_gradient = bias @ shape
    response = H[:2] @ shape
    target = offset[:2] + H[:2] @ bias
    rows = np.vstack((norm_gradient, loading_gradient, J @ shape, response))
    scales = np.linalg.norm(rows, axis=1)
    if np.any(scales == 0.):
        raise ValueError("A prescribed constraint row vanished")
    equalities = rows / scales[:, None]
    rhs = np.r_[np.zeros(4), target] / scales
    # The epigraph variable bounds the largest fraction of a split circuit's available current.
    n = len(splits)
    bound = np.column_stack((np.vstack((np.eye(n), -np.eye(n))), -np.ones(2*n)))
    fit = linprog(np.r_[np.zeros(n), 1.], A_ub=bound, b_ub=np.zeros(2*n),
                  A_eq=np.column_stack((equalities, np.zeros(len(rhs)))), b_eq=rhs,
                  bounds=[(None, None)]*n + [(0., None)], method='highs')
    if not fit.success:
        raise RuntimeError(fit.message)
    demand = fit.x[-1]
    fraction = min(1., 1./demand) if demand > 0. else 1.
    change = shape @ (fit.x[:-1] * fraction)
    return bias-change, bias+change, demand, fraction


def design():
    dat = np.load(OUT/'fields.npz')
    estimates = np.load(OUT/'harmonic_controls.npz')
    J = np.load(OUT/'return_jacobian_m_per_At.npy')
    split = np.array(json.loads((OUT/'design.json').read_text())['split_order'][:8])
    cases, arms, currents = [], [], []
    rows = []
    for case in range(12):
        y = dat['y'][case]
        A = dat['A']
        bias = .5 * estimates['physical_currents_At'][3*case+1]
        h = estimates['design_H']
        b = estimates['design_rhs'][case]
        minus, plus, demand, fraction = positive_and_negative_arms(A, y, J, h, b, bias, split)
        for name, u in [('minus', minus), ('plus', plus)]:
            cases.append(case)
            arms.append(name)
            currents.append(u)
            hv = estimates['validation_rhs'][case] + estimates['validation_H'] @ u
            rows.append(dict(case=case, arm=name, peak_At=np.max(np.abs(u)), sum_squared_At2=u@u,
                             field_ratio=np.linalg.norm(y+A@u)/np.linalg.norm(y),
                             requested_peak_fraction=demand, fraction_delivered=fraction,
                             fit_fundamental_m_rad=np.linalg.norm(b[:2]+h[:2]@u),
                             refined_linear_fundamental_m_rad=np.linalg.norm(hv[:2]),
                             linear_paired_return_difference_mm=1000*np.linalg.norm(J@(plus-minus))))
        np.testing.assert_allclose(np.linalg.norm(y+A@plus), np.linalg.norm(y+A@minus), rtol=1e-12)
        np.testing.assert_allclose(plus@plus, minus@minus, rtol=1e-12)
        assert max(np.abs(plus).max(),np.abs(minus).max()) < CAP_AT+1e-8
    write_csv('switch_design.csv', rows)
    np.savez_compressed(OUT/'switch_currents.npz',case=np.array(cases),arm=np.array(arms),
                        currents_At=np.stack(currents))


if __name__=='__main__':
    design()
