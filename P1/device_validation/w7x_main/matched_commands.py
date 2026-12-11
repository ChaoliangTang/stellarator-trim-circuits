"""Enumerate all hardware-matched phase pairs and compare the published W7-X widths."""
from itertools import combinations
from pathlib import Path
import csv
import numpy as np

BASE=Path(__file__).resolve().parent
ANGLE=np.arange(5)*72.
TURNS=np.array([48.,72.,48.,48.,48.])
AMPS=100.
# Type B is in module 2, the other four windings are type A.
# The phase origin is the centreline of module 1. No shot telemetry is used.


def save(name, rows):
    with (BASE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def number(x):
    return float(x) if x else np.nan


def run():
    with (BASE.parent/'w7x'/'markers.csv').open() as f:
        obs={(int(r['phase_mod_360_deg']),r['lobe']):r for r in csv.DictReader(f) if r['figure']=='13'}
    commands={}
    table=[]
    for phase in range(0,360,72):
        I=AMPS*np.cos(np.deg2rad(ANGLE-phase))
        commands[phase]=I
        table.append(dict(phase_deg=phase,**{f'I{k+1}_A':i for k,i in enumerate(I)},
                          circuit_sum_A2=I@I,winding_sum_At2=(I*TURNS)@(I*TURNS)))
    save('commands.csv',table)
    rows=[]
    for a,b in combinations(commands,2):
        ia,ib=commands[a],commands[b]
        # Preserve the unique type B current and the multiset of signed A currents.
        eq=(np.isclose(ia[1],ib[1],atol=1e-10,rtol=0)
            and np.allclose(np.sort(np.delete(ia,1)),np.sort(np.delete(ib,1)),atol=1e-10,rtol=0))
        if not eq: continue
        for lobe in ('A','B'):
            left,right=obs[a,lobe],obs[b,lobe]
            low=number(right['lower_cm'])-number(left['upper_cm'])
            high=number(right['upper_cm'])-number(left['lower_cm'])
            rows.append(dict(first_deg=a,second_deg=b,lobe=lobe,first_width_cm=number(left['width_cm']),
                             second_width_cm=number(right['width_cm']),difference_cm=number(right['width_cm'])-number(left['width_cm']),
                             lower_difference_cm=low if np.isfinite(low) else '',
                             upper_difference_cm=high if np.isfinite(high) else '',
                             type_B_current_A=ia[1],circuit_sum_A2=ia@ia,winding_sum_At2=(ia*TURNS)@(ia*TURNS)))
    assert {(r['first_deg'],r['second_deg']) for r in rows}=={(0,144),(216,288)}
    save('paired_widths.csv',rows)
    for row in rows: print(row)


if __name__=='__main__':
    run()

