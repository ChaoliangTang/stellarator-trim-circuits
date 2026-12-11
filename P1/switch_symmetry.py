"""Verify the half-period rotation control in an exactly symmetric magnetic configuration."""
import json

import numpy as np

from experiment import OUT
from geometry import multi_b, public_coils, track
from validation import magnetic_source


def run():
    fields = np.load(OUT/'fields.npz')
    switches = np.load(OUT/'switch_currents.npz')
    arms = switches['currents_At'][switches['case']==2]
    bias = arms.mean(axis=0)
    bias = (bias + np.roll(bias, len(bias)//2))/2
    odd = (arms[1]-arms[0])/2
    minus,plus = bias-odd,bias+odd
    assert np.max(np.abs(plus-np.roll(minus,len(plus)//2)))<1.e-11
    p,v,i = public_coils()
    def field(u):
        return magnetic_source(p,v,i,fields['trim_xyz'],fields['trim_dl'],u)
    pos = np.ascontiguousarray(fields['X'][1::7, 2::5, :].reshape(-1,3))
    rotation = np.array([-1.,-1.,1.])
    a,b = field(minus),field(plus)
    bm = multi_b(pos*rotation,*a)
    bp = multi_b(pos,*b)*rotation
    discrepancy = np.linalg.norm(bm-bp,axis=1)/np.linalg.norm(bp,axis=1)
    orbit = json.loads((OUT/'periodic_orbit.json').read_text())
    seed = orbit['seed_R_m']
    same = track(seed,0.,0.,12,384,*a)[-1]
    rotated = track(seed,0.,np.pi,12,384,*a)[-1]
    regular = track(seed,0.,0.,12,384,*b)[-1]
    report=dict(case_current_direction=2,undisplaced_main_coils=True,point_count=len(pos),
                maximum_relative_rotated_B=float(np.max(discrepancy)),
                same_section_endpoint_difference_mm=float(1000*np.linalg.norm(same-regular)),
                rotated_section_endpoint_difference_mm=float(1000*np.linalg.norm(rotated-regular)))
    (OUT/'switch_symmetry.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['maximum_relative_rotated_B']<1e-12
    assert report['rotated_section_endpoint_difference_mm']<1e-7


if __name__=='__main__':
    run()
