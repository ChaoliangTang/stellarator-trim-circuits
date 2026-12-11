"""Pair a drive-free first-harmonic control with each active current switch."""
import json

import numpy as np
from scipy.linalg import null_space

from experiment import OUT, write_csv


def run():
    data=np.load(OUT/'fields.npz')
    act=np.load(OUT/'switch_currents.npz')
    estimates=np.load(OUT/'harmonic_controls.npz')
    J=np.load(OUT/'return_jacobian_m_per_At.npy')
    A=data['A']; H=estimates['design_H']
    ids=np.array(json.loads((OUT/'design.json').read_text())['split_order'][:8])
    count=A.shape[1]//2
    B=np.eye(2*count)[:,ids]-np.eye(2*count)[:,count+ids]
    AB=A@B
    cases=[]; arms=[]; currents=[]; rows=[]
    for case in range(12):
        arms_active=act['currents_At'][act['case']==case]
        bias=(arms_active[1]+arms_active[0])/2
        change=(arms_active[1]-arms_active[0])/2
        headroom=1000.-np.maximum(abs(bias[ids]),abs(bias[count+ids]))
        target_norm=np.linalg.norm(change[ids])
        matrix=np.vstack(((data['y'][case]+A@bias)@AB,bias@B,J@B,H[:2]@B))
        basis=null_space(matrix/np.linalg.norm(matrix,axis=1)[:,None],rcond=1e-11)
        if basis.shape[1]!=2: raise ValueError((case,basis.shape))
        phase=np.linspace(0,np.pi,4096,endpoint=False)
        candidates=basis@np.array([np.cos(phase),np.sin(phase)])
        scale=np.minimum(target_norm,np.min(headroom[:,None]/np.maximum(1e-14,np.abs(candidates)),axis=0))
        # First match the RMS switch current. Among ties choose the closest surface-field norm.
        best=np.flatnonzero(scale>=scale.max()*(1-1e-12))
        normalized=candidates[:,best]*scale[best]
        gram=AB.T@AB
        rms2=np.sum(normalized*(gram@normalized),axis=0)
        j=int(np.argmin(abs(rms2-np.linalg.norm(A@change)**2)))
        sham=B@normalized[:,j]
        for name,u in [('sham_minus',bias-sham),('sham_plus',bias+sham)]:
            cases.append(case);arms.append(name);currents.append(u)
            h=estimates['validation_rhs'][case]+estimates['validation_H']@u
            rows.append(dict(case=case,arm=name,max_At=np.abs(u).max(),sum_squared_At2=u@u,
                             field_ratio=np.linalg.norm(data['y'][case]+A@u)/np.linalg.norm(data['y'][case]),
                             switch_amplitude_fraction=np.linalg.norm(sham)/np.linalg.norm(change),
                             surface_switch_norm_fraction=np.linalg.norm(A@sham)/np.linalg.norm(A@change),
                             first_harmonic_m_rad=np.linalg.norm(h[:2])))
        np.testing.assert_allclose(J@sham,0.,atol=2.e-15)
        np.testing.assert_allclose(H[:2]@sham,0.,atol=2.e-16)
    write_csv('switch_sham_design.csv',rows)
    np.savez_compressed(OUT/'switch_sham_currents.npz',case=np.array(cases),arm=np.array(arms),
                        currents_At=np.stack(currents))


if __name__=='__main__':
    run()
