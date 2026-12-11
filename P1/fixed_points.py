"""Shoot the elliptic and hyperbolic 5/12 periodic lines of a representative alignment."""
import json
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import root, brentq
from geometry import public_coils, track
from experiment import OUT, surface, write_csv, solve, circuits
from validation import magnetic_source


def run():
    data=np.load(OUT/'fields.npz')
    conf=json.loads((OUT/'design.json').read_text())
    ref=json.loads((OUT/'periodic_orbit.json').read_text())
    direct=pd.read_csv(OUT/'twelve_return.csv')
    no=direct[direct.layout=='untrimmed'].sort_values('odd_vector_mm')
    case=int(no.iloc[len(no)//2]['case'])
    print('representative',case,flush=True)
    pp,vv,ii=public_coils(96)
    shifted=pp+data['shifts'][case,:,None,:]
    pt,vt=data['trim_xyz'],data['trim_dl']
    J=np.load(OUT/'return_jacobian_m_per_At.npy')
    rec=no[no.case==case].iloc[0]
    y=data['y'][case];vec=.001*rec[['odd_R_mm','odd_Z_mm']].values.astype(float)
    C=circuits(conf['pair_count'],conf['split_order'][:8])
    joint=solve(C,np.vstack((data['A'],J)),np.r_[y,vec],1000.)
    X=data['X'][0]; x2=surface(.09)[0][0]
    alpha=(ref['offset_m']-.07)/.02
    def signed_section(X):
        return np.column_stack((np.hypot(X[:,0],X[:,1]),X[:,2]))
    curve=(1-alpha)*signed_section(X)+alpha*signed_section(x2)
    spline=CubicSpline(np.linspace(0,2*np.pi,len(curve)+1),np.vstack((curve,curve[:1])),bc_type='periodic',axis=0)
    radial=(signed_section(x2)-signed_section(X))/.02
    dspline=CubicSpline(np.linspace(0,2*np.pi,len(curve)+1),np.vstack((radial,radial[:1])),bc_type='periodic',axis=0)
    rows=[];trial=[]
    jobs=[('untrimmed',np.zeros(len(pt))),('surface8',data['currents'][1,case]),('joint8',joint)]
    for name,I in jobs:
        ps,ds=magnetic_source(shifted,vv,ii,pt,vt,I)
        def history(v,n=96):
            return track(float(v[0]),float(v[1]),0.,12,n,ps,ds)[::n]
        def defect(v,n=96):
            return history(v,n)[-1]-v
        reps=[]
        if name=='untrimmed':
            # Eliminate the stiff tangential defect before locating the much smaller
            # radial defect of this nearly integrable map.
            def radial_zero(angle,steps=96):
                c=spline(angle);d=dspline(angle);t=spline(angle,1);t=t/np.linalg.norm(t)
                width=.009
                a=brentq(lambda a: t@defect(c+a*d,steps),-width,width,xtol=2e-13)
                x=c+a*d
                return x,np.array([t[1],-t[0]])@defect(x,steps)
            angles=np.linspace(-.025,2*np.pi/12+.025,17)
            vals=[radial_zero(a)[1] for a in angles]
            candidates=[]
            for a,b,y1,y2 in zip(angles[:-1],angles[1:],vals[:-1],vals[1:]):
                if y1*y2<0:
                    angle=brentq(lambda th:radial_zero(th)[1],a,b,xtol=1e-11)
                    candidates.append((angle,radial_zero(angle)[0]))
        else:
            candidates=[(a,spline(a)) for a in np.linspace(0,2*np.pi/12,9,endpoint=False)]
        for t0,x0 in candidates:
            sol=root(defect,x0,tol=1e-10,options={'maxfev':65,'factor':.04})
            norm=np.linalg.norm(defect(sol.x))
            trial.append(dict(case=case,layout=name,theta=t0,solver_success=sol.success,defect_m=norm))
            if norm>5e-10:continue
            if any(np.min(np.linalg.norm(orbit-sol.x,axis=1))<2e-4 for orbit in reps):continue
            x=sol.x
            for n in [192,384]:
                if name=='untrimmed':
                    th=brentq(lambda a:radial_zero(a,n)[1],t0-.015,t0+.015,xtol=1e-11)
                    x=radial_zero(th,n)[0]
                else:
                    rr=root(lambda v:defect(v,n),x,tol=1e-10,options={'maxfev':35,'factor':.01})
                    x=rr.x
                orbit=history(x,n)
                def mono(h):
                    return np.column_stack([(history(x+d*h,n)[-1]-history(x-d*h,n)[-1])/(2*h) for d in np.eye(2)])
                M=mono(2e-6); M2=mono(1e-6)
                det=float(np.linalg.det(M));tr=float(np.trace(M));res=(2-tr)/4
                rows.append(dict(case=case,layout=name,orbit=len(reps),steps_per_turn=n,
                    R_m=x[0],Z_m=x[1],closure_m=np.linalg.norm(orbit[-1]-x),determinant=det,
                    trace=tr,Greene_residue=res,residue_difference_halved_step=abs(np.trace(M2)-tr)/4,
                    minimum_lower_period_return_m=np.linalg.norm(orbit[1:-1]-x,axis=1).min()))
                print(name,len(reps),n,'res',res,'det',det,'close',rows[-1]['closure_m'],flush=True)
            reps.append(orbit[:-1])
            if len(reps)>=2:break
    write_csv('periodic_point_trials.csv',trial)
    if rows:write_csv('periodic_points.csv',rows)


if __name__=='__main__':run()
