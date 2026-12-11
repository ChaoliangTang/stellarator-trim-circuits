"""Trace the twelve-return map at a symmetry-plane 5/12 periodic line."""
import json
import numpy as np
from scipy.optimize import brentq
from geometry import axis, public_coils, pack, track
from experiment import OUT, write_csv
from validation import magnetic_source


def run():
    d=np.load(OUT/'fields.npz')
    m=json.loads((OUT/'design.json').read_text())
    pp,vv,ii=public_coils(96)
    main=pack(pp,vv,ii)
    ra,z=axis(0.)
    # A symmetry-plane crossing returns to that plane after twelve toroidal turns.
    def shoot(a):
        return track(ra+a,0.,0.,12,192,*main)[-1,1]
    a=brentq(shoot,.075,.086,xtol=2e-12)
    r=ra+a
    obs=track(r,0.,0.,12,192,*main)
    ph=np.arange(len(obs))*2*np.pi/192
    ar,az=axis(ph)
    angle=np.unwrap(np.arctan2(obs[:,1]-az,obs[:,0]-ar))
    close=np.linalg.norm(obs[-1]-obs[0])
    alt=track(r,0.,0.,12,384,*main)
    rows=[]; layouts=['untrimmed','series','split8','split_all']
    for case in range(12):
        for index,name in enumerate(layouts):
            current=np.zeros(len(d['trim_xyz'])) if index==0 else d['currents'][index-1,case]
            lines=magnetic_source(pp+d['shifts'][case,:,None,:],vv,ii,d['trim_xyz'],d['trim_dl'],current)
            # The paired sections distinguish field-period asymmetry; the nominal return is subtracted.
            end=[]
            for ip,phi in enumerate([0.,np.pi]):
                b=track(r,0.,phi,12,192,*main)[-1]
                v=track(r,0.,phi,12,192,*lines)[-1]
                end.append((v-b)*1000.)
            odd=(end[0]-end[1])*.5
            rows.append(dict(case=case,layout=name,odd_R_mm=odd[0],odd_Z_mm=odd[1],
                            odd_vector_mm=np.linalg.norm(odd),R0_mm=end[0][0],Z0_mm=end[0][1],
                            Rpi_mm=end[1][0],Zpi_mm=end[1][1]))
        print('twelve-return case',case,flush=True)
    write_csv('twelve_return.csv',rows)
    diagnostics=dict(seed_R_m=float(r),offset_m=float(a),closure_m=float(close),
        signed_poloidal_windings=float((angle[-1]-angle[0])/(2*np.pi)),
        fine_closure_m=float(np.linalg.norm(alt[-1]-alt[0])))
    (OUT/'periodic_orbit.json').write_text(json.dumps(diagnostics,indent=2))


if __name__=='__main__':
    run()
