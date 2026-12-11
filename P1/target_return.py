"""Joint correction of the nominal-surface field and a paired 5/12 return observable."""
import json
import numpy as np
from geometry import pack, public_coils, track
from experiment import OUT, circuits, solve, write_csv
from validation import magnetic_source
import csv


def read_csv(name):
    with (OUT/name).open() as f: return list(csv.DictReader(f))


def run():
    dat=np.load(OUT/'fields.npz')
    d=json.loads((OUT/'design.json').read_text())
    orbit=json.loads((OUT/'periodic_orbit.json').read_text())
    r=orbit['seed_R_m']
    m=d['pair_count']; pp,vv,ii=public_coils()
    pt,vt=dat['trim_xyz'],dat['trim_dl']
    def kick(p,v,i,pt1,vt1,current,steps=192):
        q,h=magnetic_source(p,v,i,pt1,vt1,current)
        p0=track(r,0.,0.,12,steps,q,h)[-1]
        p1=track(r,0.,np.pi,12,steps,q,h)[-1]
        return (p0-p1)*.5
    deriv=np.empty((2,m)); deriv2=np.empty_like(deriv)
    # Perturb one coil, then its rotated counterpart follows by parity.
    for k in range(m):
        for amp,M in [(50.,deriv),(25.,deriv2)]:
            unit=np.array([amp]); a=kick(pp,vv,ii,pt[k:k+1],vt[k:k+1],unit)
            b=kick(pp,vv,ii,pt[k:k+1],vt[k:k+1],-unit)
            M[:,k]=(a-b)/(2*amp)
    J=np.column_stack((deriv2,-deriv2))
    np.save(OUT/'return_jacobian_m_per_At.npy',J)
    results=read_csv('twelve_return.csv')
    fine_p,fine_v,fine_i=public_coils(144)
    centre=pt.mean(axis=1)
    e=pt[:,0]-centre; g=pt[:,len(pt[0])//4]-centre
    u=np.arange(96)*2*np.pi/96
    fine_pt=centre[:,None,:]+np.cos(u)[None,:,None]*e[:,None,:]+np.sin(u)[None,:,None]*g[:,None,:]
    fine_vt=(2*np.pi/96)*(-np.sin(u)[None,:,None]*e[:,None,:]+np.cos(u)[None,:,None]*g[:,None,:])
    yall=dat['y']; A=dat['A']; row=[]; all_currents=[]
    sets=[('series',[]),('split8',d['split_order'][:8]),('split_all',d['split_order'])]
    for case in range(12):
        y=yall[case]
        rec=next(t for t in results if int(t['case'])==case and t['layout']=='untrimmed')
        v=.001*np.array([float(rec['odd_R_mm']),float(rec['odd_Z_mm'])])
        for name,selected in sets:
            C=circuits(m,selected)
            for lam in [.2,1.]:
                cur=solve(C,np.vstack((A,lam*J)),np.r_[y,lam*v],1000.)
                all_currents.append(cur)
                residual=kick(pp+dat['shifts'][case,:,None,:],vv,ii,pt,vt,cur)
                fine=(kick(fine_p+dat['shifts'][case,:,None,:],fine_v,fine_i,fine_pt,fine_vt,cur,384)
                      if lam==1. and name=='split8' else residual)
                row.append(dict(case=case,layout=name,weight_T_per_m=lam,
                       total_ratio=np.linalg.norm(y+A@cur)/np.linalg.norm(y),
                       projected_return_mm=1000*np.linalg.norm(v+J@cur),
                       measured_return_mm=1000*np.linalg.norm(residual),
                       refined_difference_mm=(1000*np.linalg.norm(fine-residual) if lam==1. and name=='split8' else ''),
                       untrimmed_mm=1000*np.linalg.norm(v),
                       current_peak_At=max(abs(cur))))
        print('joint correction case',case,flush=True)
    write_csv('joint_objective.csv',row)
    np.savez_compressed(OUT/'joint_currents.npz',physical_currents_At=np.array(all_currents))
    out=dict(relative_Frobenius_step_change=np.linalg.norm(deriv2-deriv)/np.linalg.norm(deriv2),
        two_singular_values_m_per_At=np.linalg.svd(J,compute_uv=False).tolist())
    (OUT/'joint_diagnostics.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    run()
