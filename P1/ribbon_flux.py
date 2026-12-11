"""Measure the coordinate-independent O-X ribbon flux by line and surface integration."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from experiment import OUT, write_csv
from geometry import public_coils, track
from validation import magnetic_source


@njit(cache=True, fastmath=True)
def potential_and_field(r,z,cs,sn,source):
    x,y=r*cs,r*sn
    ax=ay=az=bx=by=bz=0.
    for k in range(source.shape[1]):
        dx,dy,dz=x-source[0,k],y-source[1,k],z-source[2,k]
        cx,cy,cz=source[3,k],source[4,k],source[5,k]
        inv=1./np.sqrt(dx*dx+dy*dy+dz*dz)
        ax+=cx*inv;ay+=cy*inv;az+=cz*inv
        vol=inv*inv*inv
        bx+=(cy*dz-cz*dy)*vol;by+=(cz*dx-cx*dz)*vol;bz+=(cx*dy-cy*dx)*vol
    return (1e-7*(ax*cs+ay*sn),1e-7*(-ax*sn+ay*cs),1e-7*az,
            1e-7*(bx*cs+by*sn),1e-7*(-bx*sn+by*cs),1e-7*bz)


@njit(cache=True)
def integrate_ribbon(O,X,n,fil,nodes,weights):
    # Orient the ribbon from the X orbit to the O orbit and then along increasing phi.
    actions=np.zeros(2); flux=0.
    for k in range(len(O)-1):
        phi=2*np.pi*k/n
        cs,sn=np.cos(phi),np.sin(phi)
        slopes=np.zeros((2,2))
        for i in range(2):
            r,z = O[k] if i==0 else X[k]
            ar,at,az,br,bt,bz=potential_and_field(r,z,cs,sn,fil)
            sr,sz=r*br/bt,r*bz/bt
            slopes[i,0]=sr;slopes[i,1]=sz
            actions[i]+=ar*sr+at*r+az*sz
        dr,dz=O[k]-X[k]
        for s,w in zip(nodes,weights):
            r,z=X[k,0]+s*dr,X[k,1]+s*dz
            rp=(1-s)*slopes[1,0]+s*slopes[0,0]
            zp=(1-s)*slopes[1,1]+s*slopes[0,1]
            _,_,_,br,bt,bz=potential_and_field(r,z,cs,sn,fil)
            flux+=w*(-br*dz*r+bt*(dz*rp-dr*zp)+bz*dr*r)
    return actions*2*np.pi/n,flux*2*np.pi/n


def records(job):
    case,layout=job
    dat=np.load(OUT/'fields.npz')
    if layout in ('plus','minus','sham_plus','sham_minus','exact_plus','exact_minus'):
        prefix='switch_'+layout.split('_')[0] if '_' in layout else 'switch'
        cur=np.load(OUT/(prefix+'_currents.npz'))
        amps=cur['currents_At'][(cur['case']==case)&(cur['arm']==layout)][0]
        pts=pd.read_csv(OUT/(prefix+'_orbits.csv'))
        pts=pts[(pts.case==case)&(pts.arm==layout)]
    else:
        rows=pd.read_csv(OUT/'harmonic_control.csv')
        idx=rows.index[(rows.case==case)&(rows.layout==layout)][0]
        amps=np.load(OUT/'harmonic_controls.npz')['physical_currents_At'][idx]
        if layout=='untrimmed':
            pts=pd.read_csv(OUT/'periodic_points.csv').rename(columns={'steps_per_turn':'steps'})
        else:
            pts=pd.read_csv(OUT/'harmonic_periodic_points.csv')
        pts=pts[(pts.case==case)&(pts.layout==layout)]
        pts=pts.assign(orbit=np.where(pts.Greene_residue>0,'elliptic','hyperbolic'),residue=pts.Greene_residue)
    pp,vv,ii=public_coils()
    points,dl=magnetic_source(pp+dat['shifts'][case,:,None,:],vv,ii,dat['trim_xyz'],dat['trim_dl'],amps)
    fil=np.ascontiguousarray(np.column_stack((points,dl)).T)
    rows=[]
    for n in (192,384):
        pair=pts[pts.steps==n]
        if len(pair)!=2: raise ValueError((case,layout,n,'expected one O-X pair'))
        center,saddle=[pair[pair.orbit==key].iloc[0] for key in ('elliptic','hyperbolic')]
        O,X=[track(row.R_m,row.Z_m,0.,12,n,points,dl) for row in (center,saddle)]
        j=int(np.argmin(np.linalg.norm(X[:-1:n]-O[0],axis=1)))
        X=np.roll(X[:-1],-j*n,axis=0)
        X=np.vstack((X,X[0]))
        for order in (4,8):
            nodes,w=np.polynomial.legendre.leggauss(order)
            acts,ribbon=integrate_ribbon(O,X,n,fil,(1+nodes)/2,w/2)
            rows.append(dict(case=case,layout=layout,steps=n,gauss_order=order,X_shift_turns=j,
                             O_action_Wb=acts[0],X_action_Wb=acts[1],ribbon_action_uWb=(acts[0]-acts[1])*1e6,
                             ribbon_surface_uWb=ribbon*1e6,stokes_mismatch_uWb=abs(acts[0]-acts[1]-ribbon)*1e6,
                             elliptic_residue=center.residue,hyperbolic_residue=saddle.residue))
    print('flux checked',case,layout,flush=True)
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('collection',choices=['original','switch','sham','exact'])
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    if args.collection=='original':
        jobs=[(c,l) for c in (2,0,11) for l in ('joint8','harmonic8')]+[(2,'untrimmed')]
    elif args.collection=='switch':
        jobs=[(c,l) for c in (2,0,11) for l in ('minus','plus')]
    elif args.collection=='sham':
        jobs=[(2,l) for l in ('sham_minus','sham_plus')]
    else:
        jobs=[(c,l) for c in (2,0,11) for l in ('exact_minus','exact_plus')]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[r for batch in pool.map(records,jobs) for r in batch]
    write_csv('ribbon_flux_'+args.collection+'.csv',rows)
