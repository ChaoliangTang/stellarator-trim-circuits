"""Match the actual two-component return difference with a trust-checked current iteration."""
import json

import numpy as np
from scipy.optimize import linprog

from experiment import OUT,write_csv
from geometry import public_coils
from island_experiment import return_map
from validation import magnetic_source


def solve_case(case):
    dat=np.load(OUT/'fields.npz'); ref=json.loads((OUT/'periodic_orbit.json').read_text())
    active=np.load(OUT/'switch_currents.npz')
    uminus,uplus=active['currents_At'][active['case']==case]
    bias=(uplus+uminus)/2
    ids=np.array(json.loads((OUT/'design.json').read_text())['split_order'][:8])
    m=len(bias)//2;D=np.eye(2*m)[:,ids]-np.eye(2*m)[:,ids+m]
    slack=1000-np.maximum(abs(bias[ids]),abs(bias[ids+m]))
    shape=D*slack
    initial=(uplus[ids]-uminus[ids])/(2*slack)
    A=dat['A'];y=dat['y'][case];h=np.load(OUT/'harmonic_controls.npz')['design_H'][:2]
    block=np.vstack(((y+A@bias)@(A@shape),bias@shape,h@shape))
    block/=np.linalg.norm(block,axis=1)[:,None]
    p,v,i=public_coils()
    xyz,du=magnetic_source(p+dat['shifts'][case,:,None,:],v,i,dat['trim_xyz'],dat['trim_dl'],np.ones(2*m))
    fil=np.ascontiguousarray(np.column_stack((xyz,du)).T)
    ntrim=np.prod(dat['trim_xyz'].shape[:2])
    zero=fil[3:,-ntrim:].copy()
    seed=np.array([ref['seed_R_m'],0.])
    def pair(z,n):
        angle=np.arange(2*n+1)*np.pi/n
        cs,sn=np.cos(angle),np.sin(angle)
        out=[]
        for sign in (-1,1):
            u=bias+sign*(shape@z)
            fil[3:,-ntrim:]=zero*np.repeat(u,dat['trim_xyz'].shape[1])[None,:]
            k=.5*(return_map(seed,n,1,fil,cs,sn)-return_map(seed,n,1,fil,-cs,-sn))
            out.append(k*1000.)
        return np.array(out)
    def mismatch(z,n):
        a=pair(z,n)
        return a[1]-a[0]
    nvar=len(initial)
    aub=np.column_stack((np.vstack((np.eye(nvar),-np.eye(nvar))),-np.ones(2*nvar)))
    history=[]
    # The target fractions and stopping rule are fixed before tracing the closed orbits.
    for target_fraction in (1.,.8,.6,.4,.2):
        z=initial*target_fraction
        target=block@z
        success=True
        for n in (192,384):
            for iteration in range(8):
                f=mismatch(z,n)
                history.append(dict(case=case,target_fraction=target_fraction,steps=n,iteration=iteration,
                                    actual_vector_difference_mm=np.linalg.norm(f),headroom_fraction=max(abs(z))))
                if np.linalg.norm(f)<1e-7 and np.max(abs(z))<=1+1e-9:break
                eps=1e-3
                grad=np.column_stack([(mismatch(z+eps*e,n)-mismatch(z-eps*e,n))/(2*eps) for e in np.eye(nvar)])
                scales=np.linalg.norm(grad,axis=1)
                mat=np.vstack((block,grad/scales[:,None]))
                rhs=np.r_[target,(grad@z-f)/scales]
                opt=linprog(np.r_[np.zeros(nvar),1.],A_ub=aub,b_ub=np.zeros(2*nvar),
                            A_eq=np.column_stack((mat,np.zeros(len(rhs)))),b_eq=rhs,
                            bounds=[(None,None)]*nvar+[(0,None)],method='highs')
                if not opt.success: raise RuntimeError(opt.message)
                proposed=opt.x[:-1]
                if np.max(abs(proposed))>1.03:
                    success=False;break
                for step in (1.,.5,.25,.125):
                    cand=z+step*(proposed-z)
                    if np.linalg.norm(mismatch(cand,n))<np.linalg.norm(f):
                        z=cand;break
                else:
                    success=False;break
            else:
                success=False
            if not success: break
        if success:
            u=np.array([bias-shape@z,bias+shape@z])
            checks=[]
            for n in (192,384,768):
                k=pair(z,n)
                for index,arm in enumerate(('exact_minus','exact_plus')):
                    checks.append(dict(case=case,arm=arm,steps=n,target_fraction=target_fraction,
                                peak_At=np.max(abs(u[index])),sum_squared_At2=u[index]@u[index],
                                surface_ratio=np.linalg.norm(y+A@u[index])/np.linalg.norm(y),
                                return_R_mm=k[index,0],return_Z_mm=k[index,1],
                                pair_difference_mm=np.linalg.norm(k[1]-k[0])))
            print('exact',case,target_fraction,checks[-1],flush=True)
            return history,checks,u
    raise ValueError(('no feasible finite switch',case,history))


if __name__=='__main__':
    all_hist=[];all_checks=[];all_u=[];cases=[]
    for c in (2,0,11):
        hist,checks,u=solve_case(c)
        all_hist.extend(hist);all_checks.extend(checks);all_u.extend(u);cases.extend((c,c))
        write_csv('switch_exact_iterations.csv',all_hist)
        write_csv('switch_exact_design.csv',all_checks)
        np.savez_compressed(OUT/'switch_exact_currents.npz',case=np.array(cases),
                            arm=np.array(['exact_minus','exact_plus']*(len(cases)//2)),currents_At=np.array(all_u))
