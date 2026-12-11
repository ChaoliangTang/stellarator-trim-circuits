"""Offline checks of measured-archive results, nominal commands and raw spot predictions."""
from pathlib import Path
import csv
import argparse
import hashlib
import importlib.util
import itertools
import json
import zlib
import numpy as np

BASE=Path(__file__).resolve().parent


def read(path):
    with (BASE/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check_w7x():
    currents=read('w7x_main/commands.csv')
    turns=np.array([48,72,48,48,48])
    assert len(currents)==5
    matched=set()
    for row in currents:
        I=np.array([float(row[f'I{k}_A']) for k in range(1,6)])
        np.testing.assert_allclose(I,100*np.cos(np.deg2rad(72*np.arange(5)-int(row['phase_deg']))),atol=1e-10)
        np.testing.assert_allclose((turns*I)@(turns*I),float(row['winding_sum_At2']),rtol=1e-12)
    for l,r in itertools.combinations(currents,2):
        if abs(float(l['winding_sum_At2'])-float(r['winding_sum_At2']))<1e-5:
            matched.add((int(l['phase_deg']),int(r['phase_deg'])))
    assert matched=={(0,144),(216,288)}
    obs={(int(r['phase_mod_360_deg']),r['lobe']):r for r in read('w7x/markers.csv') if r['figure']=='13'}
    pairs=read('w7x_main/paired_widths.csv')
    assert len(obs)==10 and len(pairs)==4
    for row in pairs:
        a,b,l=int(row['first_deg']),int(row['second_deg']),row['lobe']
        assert (a,b) in matched
        first,last=obs[a,l],obs[b,l]
        np.testing.assert_allclose(float(row['difference_cm']),float(last['width_cm'])-float(first['width_cm']))
        for lo,hi,key in [('lower_cm','upper_cm','lower_difference_cm'),('upper_cm','lower_cm','upper_difference_cm')]:
            if last[lo] and first[hi]:
                np.testing.assert_allclose(float(row[key]),float(last[lo])-float(first[hi]))
            else: assert not row[key]
    for lobe in ['A','B']:
        phi=np.deg2rad(sorted({t for t,l in obs if l==lobe}))
        y=np.array([float(obs[int(round(np.rad2deg(t))),lobe]['width_cm']) for t in phi])
        X=np.column_stack((np.ones(5),np.cos(phi),np.sin(phi)))
        preds=[];null=[]
        for j in range(5):
            train=np.arange(5)!=j
            preds.append(X[j]@np.linalg.lstsq(X[train],y[train],rcond=None)[0])
            null.append(y[train].mean())
        rmse=lambda z: np.mean((np.asarray(z)-y)**2)**.5
        idx='AB'.index(lobe)
        archive=json.loads((BASE/'w7x'/'results.json').read_text())
        np.testing.assert_allclose(rmse(preds),archive['rmse_cm_harmonic_lobes'][idx])
        np.testing.assert_allclose(rmse(null),archive['rmse_cm_no_phase_lobes'][idx])
    p=BASE/'w7x_main'/'coils.w7x'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='a1810c5f12e7ac37114b1593f5df0ef559ca7f6b82a592645d90851f28efcc3d'
    for n in ('24','48'):
        profile=[r for r in read('w7x_main/profile.csv') if r['steps_per_field_period']==n]
        v=[float(r['iota']) for r in profile]
        assert len(v)==9 and min(v)<.5<max(v) and abs(float(profile[0]['axis_field_T'])-.2895)<.0001
    print('W7-X: both hardware-matched pairs, image bounds, phase holdouts and nominal resonance verified.')


def check_muse(tables_only=False):
    directory=BASE/'muse'
    inv={r['member']:r for r in read('muse/archive_inventory.csv')}
    member=directory/'members'
    manifest=json.loads((directory/'source_manifest.json').read_text(encoding='utf-8'))['members']
    assert len(manifest)==81 and len({r['member'] for r in manifest})==81
    for rec in manifest:
        name=rec['member']
        row=inv[name]
        assert int(row['bytes'])==rec['bytes'] and row['crc32']==rec['crc32']
        if not tables_only:
            path=member/name
            if not path.is_file():
                raise SystemExit("MUSE raw inputs are missing. Run muse/archive_access.py --fetch-inputs or use --tables-only.")
            raw=path.read_bytes()
            assert len(raw)==rec['bytes'] and hashlib.sha256(raw).hexdigest()==rec['sha256'],name
            assert f'{zlib.crc32(raw):08x}'==row['crc32'],name
    shots=read('muse/spot_frame_selection.csv')
    keep={(r['current_A'],r['file']) for r in shots if r['eligible'].lower()=='true'}
    fits=read('muse/spot_predictions.csv')
    assert len(shots)==51 and len(keep)==8 and len(fits)==40
    assert all((r['current_A'],r['file']) in keep for r in fits)
    err=[np.hypot(float(r['vmec_R_mm'])-float(r['measured_R_mm']),float(r['vmec_Z_mm'])-float(r['measured_Z_mm'])) for r in fits]
    np.testing.assert_allclose(err,[float(r['vmec_error_mm']) for r in fits],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(np.median(err),1.304,atol=.002)
    spec=importlib.util.spec_from_file_location('beam_direction',BASE/'muse_direction'/'beam_direction.py')
    beam=importlib.util.module_from_spec(spec); spec.loader.exec_module(beam)
    base_rows=[r for r in read('muse_direction/direction_sensitivity.csv') if
               (float(r['photo_threshold_fraction']),float(r['axis_quantile']),int(r['sectors']),float(r['dx_axis']),float(r['dy_axis']))==(.35,.01,36,0.,0.)]
    assert len(base_rows)==1
    for name in (() if tables_only else beam.FILES):
        occ,ratio=beam.analyze(beam.mask_for(name,.35))
        np.testing.assert_allclose(ratio,float(base_rows[0][name]))
        saved=[float(r['angular_occupancy']) for r in read('muse_direction/direction_profile.csv') if r['data']==name]
        np.testing.assert_allclose(occ,saved)
    all_rows=read('muse_direction/direction_sensitivity.csv')
    assert len(all_rows)==243
    assert all(float(r[a+'_same_rmse'])<float(r[a+'_opposite_rmse']) for r in all_rows for a in ('co','counter'))
    detail='81 inventory entries and archived statistics' if tables_only else '81 input SHA-256/CRC checks and exposure-based beam profiles'
    print(f'MUSE: {detail}, spot-coordinate errors and direction comparisons verified.')


def check_cnt():
    rows=[r for r in read('other/cnt_iota_ranges.csv') if float(r['current_ratio'])==3.18]
    assert {r['geometry'] for r in rows}=={'nominal','inferred'}
    for r in rows:
        low,high=float(r['iota_min']),float(r['iota_max'])
        if r['geometry']=='nominal': assert .3398<low<.3401 and high>.37
        else: assert low<1/3<high
    mapped=[r for r in read('other/cnt_measured_return.csv') if
            (r['bin_mm'],r['steps_per_turn'],r['direction'],r['turns'],r['assignment'])==('2','128','1','3','same')]
    assert len(mapped)==2
    for row in mapped:
        assert int(row['finite'])==int(row['seeded'])==4445
        expected=(3.207,14.076,.6414) if row['coil_model']=='nominal' else (1.673,6.289,.8513)
        actual=[float(row[k]) for k in ('median_finite_mm','p90_finite_mm','within_5mm')]
        np.testing.assert_allclose(actual,expected,atol=.002)
    print('CNT: transform envelopes and 3-turn trace-to-measurement distances at current ratio 3.18 verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables-only',action='store_true',help='Audit deposited tables without downloading MUSE exposures')
    args=parser.parse_args()
    check_w7x();check_muse(args.tables_only);check_cnt()

