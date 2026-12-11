"""Trace periodic orbits in the matched-switch fields and validate their normal-field response."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

from experiment import OUT, surface, write_csv
from geometry import multi_b, pack, public_coils
from harmonic_control import actual_kick, response
from island_experiment import return_map
from validation import magnetic_source


def cross_check(prefix):
    data = np.load(OUT/'fields.npz')
    control = np.load(OUT/(prefix+'_currents.npz'))
    ref = json.loads((OUT/'periodic_orbit.json').read_text())
    pp, vv, ii = public_coils(144)
    _, _, _, chart = response(192,128,384,180,144,.07,.09,data,ref)
    x, radial, toroidal, harmonics = chart
    edge, normal, area, _ = surface(.07,nphi=144,ntheta=72,nq=144,steps=576,turns=180)
    pos = np.ascontiguousarray(edge.reshape(-1,3))
    normal = normal.reshape(-1,3)
    weight = np.sqrt(area.flatten()/area.sum())
    nominal = multi_b(pos,*pack(pp,vv,ii))
    rows = []
    for case, arm, current in zip(control['case'],control['arm'],control['currents_At']):
        p = pp+data['shifts'][case,:,None,:]
        q,d = magnetic_source(p,vv,ii,data['trim_xyz'],data['trim_dl'],current)
        perturbation = multi_b(pos,q,d)-nominal
        surface_rms = np.linalg.norm(np.einsum('ij,ij->i',perturbation,normal)*weight)
        bt = multi_b(x,q,d).reshape(radial.shape)
        numerator = np.einsum('...i,...i->...',bt,radial)
        denominator = np.einsum('...i,...i->...',bt,toroidal)
        coeff = harmonics @ (numerator/denominator).ravel()
        kick = actual_kick(case,current,data,pp,vv,ii,384)
        rows.append(dict(case=int(case),arm=arm,surface_rms_uT=1e6*surface_rms,
                         fundamental_m_rad=np.linalg.norm(coeff[:2]),second_m_rad=np.linalg.norm(coeff[2:]),
                         cos1_m_rad=coeff[0],sin1_m_rad=coeff[1],cos2_m_rad=coeff[2],sin2_m_rad=coeff[3],
                         return_R_mm=1e3*kick[0],return_Z_mm=1e3*kick[1],return_norm_mm=1e3*np.linalg.norm(kick)))
    write_csv(prefix+'_validation.csv',rows)


def shoot(job):
    case, arm = job
    data = np.load(OUT/'fields.npz')
    prefix = 'switch_' + arm.split('_')[0] if '_' in arm else 'switch'
    controls = np.load(OUT/(prefix+'_currents.npz'))
    select = (controls['case']==case) & (controls['arm']==arm)
    current = controls['currents_At'][select][0]
    pp,vv,ii = public_coils()
    q,d = magnetic_source(pp+data['shifts'][case,:,None,:],vv,ii,data['trim_xyz'],data['trim_dl'],current)
    fil = np.ascontiguousarray(np.column_stack((q,d)).T)
    ref = json.loads((OUT/'periodic_orbit.json').read_text())['offset_m']
    def section(grid):
        return np.column_stack((np.hypot(grid[0,:,0],grid[0,:,1]),grid[0,:,2]))
    inner = section(data['X'])
    direction = (section(surface(.09)[0])-inner)/.02
    ring = inner+(ref-.07)*direction
    phase = np.linspace(0,2*np.pi,len(ring)+1)
    def periodic(a):
        return CubicSpline(phase,np.vstack((a,a[0])),bc_type='periodic')
    curve,radial = periodic(ring),periodic(direction)
    def flow(n):
        phi = np.arange(2*n+1)*np.pi/n
        return (fil,np.cos(phi),np.sin(phi))
    def radial_scan(theta, n, constants):
        c=curve(theta); grad=radial(theta); tangent=curve(theta,1)
        tangent=tangent/np.linalg.norm(tangent)
        def defect(delta):
            seed=c+grad*delta
            return return_map(seed,n,1,*constants)-seed
        offset=brentq(lambda delta:tangent@defect(delta),-.012,.012,xtol=1.e-12)
        return c+grad*offset, np.array([tangent[1],-tangent[0]])@defect(offset)
    coarse=96
    constants=flow(coarse)
    angles=np.linspace(-.065,2*np.pi/12+.065,22)
    signs=[radial_scan(theta,coarse,constants)[1] for theta in angles]
    brackets=[(a,b) for a,b,u,v in zip(angles[:-1],angles[1:],signs[:-1],signs[1:]) if u*v<0]
    out=[];seen={192:[],384:[]}
    for lo,hi in brackets:
        coarse_phase=brentq(lambda theta:radial_scan(theta,coarse,constants)[1],lo,hi,xtol=2.e-10)
        trial=radial_scan(coarse_phase,coarse,constants)[0]
        for n in (192,384):
            args=flow(n)
            def defect(x):
                return return_map(x,n,1,*args)-x
            sol=root(defect,trial,tol=1.e-11)
            point=sol.x
            if np.linalg.norm(defect(point)) > 2.e-11 or np.linalg.norm(point-trial)>.006:
                ff=lambda th:radial_scan(th,n,args)[1]
                if ff(lo)*ff(hi)>=0:
                    raise ValueError((case,arm,lo,hi,'lost bracket'))
                theta=brentq(ff,lo,hi,xtol=2.e-11)
                point=radial_scan(theta,n,args)[0]
            trial=point
            if any(np.min(np.linalg.norm(orb-point,axis=1))<2.e-4 for orb in seen[n]):
                continue
            orbit=[point]
            for _ in range(12):
                orbit.append(return_map(orbit[-1],n,1,*args,1))
            orbit=np.array(orbit);seen[n].append(orbit[:-1])
            ms=[]
            for h in (2.e-6,1.e-6):
                ms.append(np.column_stack([(return_map(point+h*di,n,1,*args)-return_map(point-h*di,n,1,*args))/(2*h)
                                           for di in np.eye(2)]))
            G=(2-np.trace(ms[0]))/4
            out.append(dict(case=case,arm=arm,steps=n,orbit='elliptic' if 0<G<1 else 'hyperbolic',
                            R_m=point[0],Z_m=point[1],closure_m=np.linalg.norm(orbit[-1]-point),
                            nearest_earlier_m=np.min(np.linalg.norm(orbit[1:-1]-point,axis=1)),
                            residue=G,determinant=np.linalg.det(ms[0]),
                            derivative_sensitivity=abs(np.trace(ms[0])-np.trace(ms[1]))/4))
    if {r['orbit'] for r in out if r['steps']==384} != {'elliptic','hyperbolic'}:
        raise RuntimeError((case,arm,out))
    print('finished',case,arm,flush=True)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calculation',choices=['field','orbits'])
    ap.add_argument('--workers',type=int,default=3)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--sham',action='store_true')
    group.add_argument('--exact',action='store_true')
    opts=ap.parse_args()
    tag='sham' if opts.sham else 'exact' if opts.exact else ''
    prefix='switch_'+tag if tag else 'switch'
    if opts.calculation=='field':
        cross_check(prefix)
    else:
        cases=(2,) if opts.sham else (2,0,11)
        jobs=[(case,tag+'_'+arm if tag else arm) for case in cases for arm in ('minus','plus')]
        with ProcessPoolExecutor(opts.workers) as pool:
            rows=[row for batch in pool.map(shoot,jobs) for row in batch]
        write_csv(prefix+'_orbits.csv',rows)
