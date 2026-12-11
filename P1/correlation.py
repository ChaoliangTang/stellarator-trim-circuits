"""Correlated displacement challenge and analytic parity-energy prediction."""
import json
import numpy as np
from geometry import public_coils
from experiment import OUT, SIGMA, circuits, columns, odd, solve, write_csv


def run():
    data=np.load(OUT/'fields.npz')
    config=json.loads((OUT/'design.json').read_text())
    m=config['pair_count']; order=config['split_order']
    E,A=data['E'],data['A']
    O=np.linalg.norm(odd(E))**2
    V=np.linalg.norm(E-odd(E))**2
    pp,vv,ii=public_coils()
    zz=data['X'].reshape(-1,3); normal=data['N'].reshape(-1,3)
    area=data['area'].ravel(); wt=np.sqrt(area/area.sum())
    baseline=columns(zz,normal,pp,vv,ii).sum(axis=1)
    g=np.random.default_rng(194375)
    d1,d2=g.normal(0,SIGMA,(2,16,8,3))
    rows=[]
    for rho in [-1.,-.5,0.,.5,1.]:
        s=np.concatenate((d1,(rho*d1+np.sqrt(1-rho**2)*d2)*[-1,-1,1]),axis=1)
        amp=[];raw=[]
        for case,delta in enumerate(s):
            y=(columns(zz,normal,pp+delta[:,None,:],vv,ii).sum(axis=1)-baseline)*wt
            amp.append(np.linalg.norm(odd(y))**2)
            raw.append(np.linalg.norm(y)**2)
        rows.append(dict(rho=rho,predicted_rms_floor=np.sqrt((1-rho)*O/((1-rho)*O+(1+rho)*V)),
                         realized_rms_floor=np.sqrt(np.sum(amp)/np.sum(raw)),
                         n=16))
    write_csv('correlated_shifts.csv',rows)


if __name__=='__main__':
    run()
