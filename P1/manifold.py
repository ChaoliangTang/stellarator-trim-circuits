"""Trace local invariant manifolds through the elliptic-point cross-section."""
import json
import numpy as np
import pandas as pd
from geometry import public_coils, track
from experiment import OUT,write_csv
from validation import magnetic_source


def run():
    dat=np.load(OUT/'fields.npz')
    tab=pd.read_csv(OUT/'periodic_points.csv')
    joint=pd.read_csv(OUT/'joint_objective.csv')
    j=np.load(OUT/'joint_currents.npz')['physical_currents_At']
    pp,vv,ii=public_coils()
    rows=[];paths=[]
    for resolution,amplitude in [(192,.00002),(384,.00001)]:
        points=tab[(tab.layout=='joint8')&(tab.steps_per_turn==resolution)]
        case=int(points.iloc[0]['case'])
        xp=points[points.Greene_residue<0][['R_m','Z_m']].iloc[0].values
        op=points[points.Greene_residue>0][['R_m','Z_m']].iloc[0].values
        idx=joint[(joint.layout=='split8')&(joint.case==case)&(joint.weight_T_per_m==1)].index[0]
        q,h=magnetic_source(pp+dat['shifts'][case,:,None,:],vv,ii,dat['trim_xyz'],dat['trim_dl'],j[idx])
        def endpoint(s):
            return track(*s,0.,12,resolution,q,h)[-1]
        eps=1e-6
        M=np.column_stack([(endpoint(xp+eps*d)-endpoint(xp-eps*d))/(2*eps) for d in np.eye(2)])
        val,vec=np.linalg.eig(M)
        for direction in [1,-1]:
            vi=vec[:,np.argmax(val) if direction==1 else np.argmin(val)]
            for sgn in [-1,1]:
                start=xp+sgn*amplitude*vi
                # Sixty P^12 returns allow a segment initialized near the saddle
                # to reach and pass the elliptic-point section.
                seq=track(*start,0.,12*60,resolution,q,h,direction)[::12*resolution]
                for i,p in enumerate(seq):
                    if resolution==192:
                        paths.append(dict(direction=direction,sign=sgn,k=i,R=p[0],Z=p[1]))
                crossed=np.flatnonzero((seq[:-1,1]-op[1])*(seq[1:,1]-op[1])<=0)
                for i in crossed:
                    frac=(op[1]-seq[i,1])/(seq[i+1,1]-seq[i,1])
                    ri=seq[i,0]+frac*(seq[i+1,0]-seq[i,0])
                    if abs(ri-op[0])<.03:
                        rows.append(dict(case=case,steps=resolution,seed_offset_m=amplitude,direction=direction,
                           sign=sgn,iterate=i,R_intersection_m=ri,Z_cut_m=op[1],R_elliptic_m=op[0]))
                        break
                print('manifold',resolution,direction,sgn,flush=True)
    if rows:write_csv('manifold_crossings.csv',rows)
    write_csv('manifold_paths.csv',paths)


if __name__=='__main__':run()
