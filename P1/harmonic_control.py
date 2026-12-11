"""Suppress radial-drift harmonics at a reconstructed nominal 5/12 surface."""
import json
import numpy as np
import pandas as pd
from experiment import OUT, surface, columns, circuits, solve, write_csv
from geometry import public_coils, pack, multi_b, track
from validation import magnetic_source

HARMONIC_WEIGHT=2.e4


def response(nphi,ntheta,steps,turns,nq,inner,outer,dat,ref):
    near=surface(inner,nphi=nphi,ntheta=ntheta,steps=steps,turns=turns,nq=nq)[0]
    far=surface(outer,nphi=nphi,ntheta=ntheta,steps=steps,turns=turns,nq=nq)[0]
    da=(far-near)/(outer-inner)
    X=near+(ref['offset_m']-inner)*da
    def tangent(dim):
        n=X.shape[dim]
        shape=[1,1,1];shape[dim]=n
        frequency=np.fft.fftfreq(n,1/n).reshape(shape)
        return np.fft.ifft(np.fft.fft(X,axis=dim)*1j*frequency,axis=dim).real
    normal=np.cross(tangent(0),tangent(1))
    derivative=np.einsum('...i,...i->...',normal,da)
    if derivative.min() <= 0: raise ValueError("Inverted radial chart")
    grad_a=normal/derivative[:,:,None]
    r2=(X[:,:,:2]**2).sum(axis=2)
    grad_phi=np.stack((-X[:,:,1]/r2,X[:,:,0]/r2,np.zeros_like(r2)),axis=2)
    pmain,dl,amps=public_coils(nq)
    x=np.ascontiguousarray(X.reshape(-1,3))
    B=multi_b(x,*pack(pmain,dl,amps)).reshape(X.shape)
    den=np.einsum('...i,...i->...',B,grad_phi)
    flow=np.einsum('...i,...i->...',B,grad_a)/den
    sensitivity=(grad_a-flow[:,:,None]*grad_phi)/den[:,:,None]
    txyz=dat['trim_xyz'];tdl=dat['trim_dl']
    coil_matrix=columns(x,sensitivity.reshape(-1,3),txyz,tdl,np.ones(len(txyz)))
    phi=2*np.pi*np.arange(nphi)/nphi;theta=2*np.pi*np.arange(ntheta)/ntheta
    phase=12*theta[None,:]-5*phi[:,None]
    harmonics=np.array([f(k*phase).ravel()*2/phase.size for k in (1,2) for f in (np.cos,np.sin)])
    H=harmonics@coil_matrix
    b_nom=harmonics@flow.ravel()
    pert=[]
    for shift in dat['shifts'][:12]:
        field=multi_b(x,*pack(pmain+shift[:,None,:],dl,amps)).reshape(X.shape)
        resp=np.einsum('...i,...i->...',sensitivity,field-B)
        pert.append(harmonics@resp.ravel()+b_nom)
    return H,np.array(pert),b_nom,(x,grad_a,grad_phi,harmonics)


def actual_kick(case,physical_current,dat,pp,vv,ii,steps=192):
    q,d=magnetic_source(pp+dat['shifts'][case,:,None,:],vv,ii,dat['trim_xyz'],dat['trim_dl'],physical_current)
    r=json.loads((OUT/'periodic_orbit.json').read_text())['seed_R_m']
    a=track(r,0.,0.,12,steps,q,d)[-1]
    b=track(r,0.,np.pi,12,steps,q,d)[-1]
    return .5*(a-b)


def run():
    dat=np.load(OUT/'fields.npz')
    conf=json.loads((OUT/'design.json').read_text()); ref=json.loads((OUT/'periodic_orbit.json').read_text())
    J=np.load(OUT/'return_jacobian_m_per_At.npy')
    table=pd.read_csv(OUT/'twelve_return.csv').query('layout=="untrimmed"').set_index('case')
    A=dat['A'];C=circuits(conf['pair_count'],conf['split_order'][:8])
    grids=[('coarse',96,48,192,160,96,.07,.09),('design',144,96,288,160,96,.07,.09),
           ('validation',192,128,384,180,144,.07,.09),
           ('shell',144,96,288,220,96,.074,.085)]
    responses={}
    rep=2
    for name,*args in grids:
        print('computing',name,flush=True)
        H,b,g,fields=response(*args,dat,ref)
        responses[name]=(H,b,g)
        if name=='validation':checkfields=fields
    pp,vv,ii=public_coils(96)
    Hdesign,bdesign,_=responses['design']
    Hval,bval,_=responses['validation']
    rows=[];currents=[];gridrows=[]
    x,grad_a,grad_phi,M=checkfields
    for case in range(12):
        y=dat['y'][case]
        k=.001*table.loc[case,['odd_R_mm','odd_Z_mm']].values.astype(float)
        for name,lam in [('untrimmed',None),('joint8',0.),('harmonic8',HARMONIC_WEIGHT)]:
            cur=(np.zeros(A.shape[1]) if lam is None else
                 solve(C,np.vstack((A,J,lam*Hdesign)),np.r_[y,k,lam*bdesign[case]],1000.))
            q,d=magnetic_source(pp+dat['shifts'][case,:,None,:],vv,ii,dat['trim_xyz'],dat['trim_dl'],cur)
            # Independent exact nonlinear radial drift sampled on the refined interpolation chart.
            bt=multi_b(x,q,d).reshape(grad_a.shape)
            numerator=np.einsum('...i,...i->...',bt,grad_a);den=np.einsum('...i,...i->...',bt,grad_phi)
            exact=M@(numerator/den).ravel()
            kval=actual_kick(case,cur,dat,pp,vv,ii)
            rows.append(dict(case=case,layout=name,total_field_ratio=np.linalg.norm(y+A@cur)/np.linalg.norm(y),
                        return_mm=1000*np.linalg.norm(kval),max_At=np.abs(cur).max(),
                        surrogate_norm_m=np.linalg.norm(bdesign[case]+Hdesign@cur),
                        fine_surrogate_norm_m=np.linalg.norm(bval[case]+Hval@cur),
                        fine_nonlinear_norm_m=np.linalg.norm(exact),fundamental_nonlinear_m=np.linalg.norm(exact[:2]),
                        second_nonlinear_m=np.linalg.norm(exact[2:])))
            currents.append(cur)
            if case==rep:
                for grid,(H,b,g) in responses.items():
                    vals=b[case]+H@cur
                    gridrows.append(dict(case=case,layout=name,grid=grid,nominal_norm_m=np.linalg.norm(g),
                        h1_cos_m=vals[0],h1_sin_m=vals[1],h2_cos_m=vals[2],h2_sin_m=vals[3]))
        print('solved',case,flush=True)
    write_csv('harmonic_control.csv',rows);write_csv('harmonic_grid.csv',gridrows)
    np.savez_compressed(OUT/'harmonic_controls.npz',physical_currents_At=np.array(currents),
                        design_H=Hdesign,design_rhs=bdesign,validation_H=Hval,validation_rhs=bval)


if __name__=='__main__':
    run()
