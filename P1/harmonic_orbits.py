"""Resolve elliptic/hyperbolic branches after the harmonic intervention by shooting."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from experiment import OUT,surface,write_csv
from geometry import public_coils,track
from validation import magnetic_source


def evaluate(job):
    case,name=job
    dat=np.load(OUT/'fields.npz')
    idx=pd.read_csv(OUT/'harmonic_control.csv')
    ix=idx.index[(idx.case==case)&(idx.layout==name)][0]
    current=np.load(OUT/'harmonic_controls.npz')['physical_currents_At'][ix]
    pp,vv,ii=public_coils()
    ps,ds=magnetic_source(pp+dat['shifts'][case,:,None,:],vv,ii,dat['trim_xyz'],dat['trim_dl'],current)
    r0=json.loads((OUT/'periodic_orbit.json').read_text())['offset_m']
    def section(n):
        q=n[0]
        return np.column_stack((np.hypot(q[:,0],q[:,1]),q[:,2]))
    inn=section(dat['X']);out=section(surface(.09)[0]);grad=(out-inn)/.02
    sec=inn+(r0-.07)*grad
    phases=np.arange(len(sec)+1)*2*np.pi/len(sec)
    curva=CubicSpline(phases,np.vstack((sec,sec[0])),axis=0,bc_type='periodic')
    dr=CubicSpline(phases,np.vstack((grad,grad[0])),axis=0,bc_type='periodic')
    def hist(v,n):
        return track(*v,0.,12,n,ps,ds)[::n]
    def radial_zero(th,n):
        c=curva(th); d=dr(th); tangent=curva(th,1);tangent/=np.linalg.norm(tangent)
        def defect(a):
            x=c+a*d
            return hist(x,n)[-1]-x
        offs=brentq(lambda a:tangent@defect(a),-.012,.012,xtol=1.5e-13)
        normal=np.array([tangent[1],-tangent[0]])
        return c+offs*d,normal@defect(offs)
    # Search more than one full nominal poloidal cell, then deduplicate by
    # comparing all twelve intersections at the same angular time resolution.
    angles=np.linspace(-.06,2*np.pi/12+.06,21)
    vals=[radial_zero(a,96)[1] for a in angles]
    spans=[(a,b) for a,b,f,g in zip(angles[:-1],angles[1:],vals[:-1],vals[1:]) if f*g<0]
    rows=[]; seen={192:[],384:[]}
    for lo,hi in spans:
        fine_rows=[]
        for n in [192,384]:
            f=lambda th:radial_zero(th,n)[1]
            if f(lo)*f(hi)>=0:break
            theta=brentq(f,lo,hi,xtol=2e-11)
            x=radial_zero(theta,n)[0]
            orbit=hist(x,n)
            if any(np.min(np.linalg.norm(other-x,axis=1))<2e-4 for other in seen[n]):
                break
            ms=[]
            for h in [2e-6,1e-6]:
                ms.append(np.column_stack([(hist(x+h*d,n)[-1]-hist(x-h*d,n)[-1])/(2*h) for d in np.eye(2)]))
            residue=(2-np.trace(ms[0]))/4
            fine_rows.append((dict(case=case,layout=name,theta=theta,steps=n,orbit=len(seen[n]),
                R_m=x[0],Z_m=x[1],Greene_residue=residue,determinant=np.linalg.det(ms[0]),
                derivative_step_difference=abs(np.trace(ms[0])-np.trace(ms[1]))/4,
                min_earlier_return_m=np.linalg.norm(orbit[1:-1]-x,axis=1).min(),
                closure_m=np.linalg.norm(orbit[-1]-x)),orbit[:-1].copy()))
        if len(fine_rows)==2:
            for row,positions in fine_rows:
                seen[row['steps']].append(positions)
                rows.append(row)
            print(case,name,'located',rows[-1]['Greene_residue'],flush=True)
    return rows


def run():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    cases=[0,2,11]
    jobs=[(case,name) for case in cases for name in ['joint8','harmonic8']]
    with ProcessPoolExecutor(args.workers) as ex:
        rows=[r for block in ex.map(evaluate,jobs) for r in block]
    write_csv('harmonic_periodic_points.csv',rows)
    for job in jobs:
        group=[r['Greene_residue'] for r in rows if (r['case'],r['layout'])==job and r['steps']==384]
        if not any(x<0 for x in group) or not any(0<x<1 for x in group):
            print('Incomplete local O/X branch identification',job,flush=True)


if __name__=='__main__':run()
