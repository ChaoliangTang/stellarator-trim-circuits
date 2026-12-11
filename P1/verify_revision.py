"""Numerical audit of the archived matched-current, island and synthetic-probe experiments.

Run with Python from any directory. Uses the published arrays, raw section
coordinates and CSVs, and does not import the model or rewrite any results.
"""
import argparse
import csv
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import chi2, ncx2

OUT = Path(__file__).resolve().parent / "results"
ALL = set(range(12))
TRACED = {0, 2, 11}


def table(filename):
    with (OUT / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def record(rows, **values):
    matches = [r for r in rows if all(r[k] == str(v) for k, v in values.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {values}, found {len(matches)}")
    return matches[0]


def check(test, message):
    if not test:
        raise AssertionError(message)


def close(a, b, atol=1e-12, rtol=1e-11):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, equal_nan=False)


def values(row, *keys):
    return np.array([float(row[key]) for key in keys])


def audit_currents(prefix, kinds, cases, active):
    calibrated = prefix == "switch_exact"
    data = table(prefix+"_design.csv")
    ptr = json.loads((OUT/"design.json").read_text())
    split = np.array(ptr["split_order"][:8])
    count = ptr["pair_count"]
    unsplit = sorted(set(range(count))-set(split))
    J = np.load(OUT/"return_jacobian_m_per_At.npy")
    with np.load(OUT/"fields.npz") as fields, np.load(OUT/"harmonic_controls.npz") as harmonics, np.load(OUT/(prefix+"_currents.npz")) as archive:
        A, y = fields["A"], fields["y"]
        H = harmonics["design_H"][:2]
        ids, arms, currents = archive["case"], archive["arm"], archive["currents_At"]
        check(set(ids) == cases and len(ids)==2*len(cases), f"{prefix} current coverage")
        check(len(data)==(6 if calibrated else 2)*len(cases), f"{prefix} design coverage")
        for c in sorted(cases):
            u = np.stack([currents[np.flatnonzero((ids==c)&(arms==a)).item()] for a in kinds])
            close(u[:,unsplit], u[:,np.array(unsplit)+count], atol=1e-10)
            check(np.max(abs(u))<=1000+1e-8, f"Current ceiling {prefix} {c}")
            load = (u*u).sum(axis=1)
            rms = np.linalg.norm(y[c]+u@A.T,axis=1)/np.linalg.norm(y[c])
            close(load[0],load[1],atol=2e-8,rtol=2e-13)
            close(rms[0],rms[1],atol=2e-13)
            for j, arm in enumerate(kinds):
                for row in [r for r in data if int(r["case"])==c and r["arm"]==arm]:
                    close(rms[j],float(row["surface_ratio" if calibrated else "field_ratio"]))
                    close(load[j],float(row["sum_squared_At2"]),atol=2e-8)
                    peak = row.get("peak_At",row.get("max_At"))
                    close(abs(u[j]).max(),float(peak),atol=1e-9)
            if prefix=="switch":
                active[c] = u
            else:
                close(u.mean(axis=0),active[c].mean(axis=0),atol=2e-10)
            du = u[1]-u[0]
            close(du[:count],-du[count:],atol=2e-10)
            close(du[unsplit],0,atol=2e-10)
            if not calibrated:
                close(J@du,0,atol=5e-15)
            if prefix=="switch_sham":
                close(H@du,0,atol=5e-16)
                fraction = np.linalg.norm(du)/np.linalg.norm(active[c][1]-active[c][0])
                close(fraction,float(record(data,case=c,arm=kinds[0])["switch_amplitude_fraction"]))
            if calibrated:
                for n in (192,384,768):
                    r = [record(data,case=c,arm=a,steps=n) for a in kinds]
                    delta = np.linalg.norm(values(r[1],"return_R_mm","return_Z_mm")-values(r[0],"return_R_mm","return_Z_mm"))
                    close(delta,[float(rr["pair_difference_mm"]) for rr in r],atol=2e-13)
                    if n in (384,768):
                        check(delta < (1e-7 if n==384 else 1e-6),f"Calibrated return {c} {n}: {delta} mm")
                        print(f"  alignment {c}, {n} steps, actual arm difference {delta:.4g} mm")
    print(f"{prefix}: current loading, design-surface RMS and circuit mapping verified for {len(cases)} pairs")


def audit_field(prefix, kinds, cases):
    d = table(prefix+"_validation.csv")
    check(len(d)==2*len(cases),prefix+" validation count")
    ratios, rmsdiff, returns = [], [], []
    for c in sorted(cases):
        pair = [record(d,case=c,arm=a) for a in kinds]
        for r in pair:
            for col, terms in [("fundamental_m_rad",("cos1_m_rad","sin1_m_rad")),("second_m_rad",("cos2_m_rad","sin2_m_rad")),("return_norm_mm",("return_R_mm","return_Z_mm"))]:
                close(np.linalg.norm(values(r,*terms)),float(r[col]),atol=1e-16)
        h = np.array([float(r["fundamental_m_rad"]) for r in pair])
        s = np.array([float(r["surface_rms_uT"]) for r in pair])
        ratios.append(h[1]/h[0]); rmsdiff.append(abs(s[1]-s[0])/s.mean())
        returns.append(np.linalg.norm(values(pair[1],"return_R_mm","return_Z_mm")-values(pair[0],"return_R_mm","return_Z_mm")))
    check(max(rmsdiff)<1e-4,prefix+" independent surface grid")
    if prefix=="switch_sham":
        check(max(abs(np.array(ratios)-1))<.02,"Drive-free full-field harmonic control")
    else:
        check(min(ratios)>1,"Active full-field harmonic contrast")
    if prefix=="switch_exact":
        check(max(returns)<1e-6,"Actual return mismatch on the independent source quadrature")
    print(f"{prefix}: refined-grid harmonic ratio {min(ratios):.4g} to {max(ratios):.4g}; largest independent return difference {max(returns):.6g} mm")


def audit_orbits(prefix, kinds, cases):
    d = table(prefix+"_orbits.csv")
    check(len(d)==8*len(cases),prefix+" orbit count")
    for c in cases:
        for a in kinds:
            for n in (192,384):
                for typ in ("elliptic","hyperbolic"):
                    row = record(d,case=c,arm=a,steps=n,orbit=typ)
                    G = float(row["residue"])
                    check((0<G<1) if typ=="elliptic" else (G<0 or G>1),prefix+" residue")
                    check(float(row["closure_m"])<2e-10 and float(row["nearest_earlier_m"])>1e-3,"Primitive period/closure")


def audit_flux(name, expected):
    d = table("ribbon_flux_"+name+".csv")
    check(len(d)==4*len(expected),name+" action count")
    primary = {}
    for c, a in expected:
        for n in (192,384):
            for q in (4,8):
                r = record(d,case=c,layout=a,steps=n,gauss_order=q)
                ao,ax=values(r,"O_action_Wb","X_action_Wb")
                value,ribbon,gap=values(r,"ribbon_action_uWb","ribbon_surface_uWb","stokes_mismatch_uWb")
                close(1e6*(ao-ax),value,atol=1e-9)
                close(abs(value-ribbon),gap,atol=1e-10)
                check(0<=int(r["X_shift_turns"])<12,"Equivalent saddle phase range")
                if n==384 and q==8:
                    check(gap<1e-4,f"{name} {c} {a}: signed Stokes mismatch {gap} microWb")
                    primary[c,a] = value
    print(f"{name}: signed O-X line actions agree with the independently integrated ribbon")
    return primary


def audit_widths(prefix, kinds, cases):
    d = table(prefix+"_widths.csv")
    check({int(r["case"]) for r in d}==cases,prefix+" width scope")
    result={}
    for c in cases:
        for a in kinds:
            subset = [r for r in d if int(r["case"])==c and r["arm"]==a and r["steps"]=="384" and r["seed_um"]=="10"]
            check(any(r["cut"]=="center" for r in subset),prefix+" center cut missing")
            for cut in {r["cut"] for r in subset}:
                pair=[record(subset,cut=cut,direction=k) for k in (-1,1)]
                radii=np.array([float(r["R_cut_m"]) for r in pair])
                close(float(pair[0]["Z_cut_m"]),float(pair[1]["Z_cut_m"]),atol=1e-13)
                check(np.isfinite(radii).all(),prefix+" invalid section intersections")
                if cut=="center":
                    o=float(pair[0]["center_R_m"])
                    check(radii.min()<o<radii.max(),prefix+" centered cut must span O")
                result[c,a,cut] = 1000*np.ptp(radii)
    return result


def audit_probe(allow_pending):
    with np.load(OUT/"probe_chart.npz") as chart:
        theta=np.linspace(0,2*np.pi,len(chart["reference"])+1)
        curve,slope=[CubicSpline(theta,np.vstack((x,x[:1])),bc_type="periodic") for x in (chart["reference"],chart["slope"])]
    groups={}; covariance={}
    for f in sorted((OUT/"probe_traces").glob("*.csv")):
        data=table(f.relative_to(OUT)); first=data[0]
        c,st,s,fine=int(first["case"]),first["state"],first["sample"],int(first["fine"])
        n=len(data)
        check(n==(31 if s=="design" else 43),"Phase scan size")
        t,e,a = np.array([values(r,"theta","endphase","radial_displacement_mm") for r in data]).T
        close(t,2*np.pi*(np.arange(n)+(0 if s=="design" else .37))/n)
        close(curve(t),np.array([values(r,"launch_R_m","launch_Z_m") for r in data]),atol=3e-13,rtol=0)
        close(curve(e)+slope(e)*a[:,None]/1000,np.array([values(r,"endpoint_R_m","endpoint_Z_m") for r in data]),atol=5e-13,rtol=0)
        groups[c,st,s,fine]=(a,12*t)
        # Propagate isotropic in-plane readout noise through the inverse chart
        # by differentiating the Cartesian interpolation at the two endpoints.
        gradient2=np.zeros(n)
        for angle,label in [(t,np.zeros(n)),(e,a/1000)]:
            tangent=curve(angle,1)+slope(angle,1)*label[:,None]
            radial=slope(angle)
            det=tangent[:,0]*radial[:,1]-tangent[:,1]*radial[:,0]
            gradient2+=np.sum(tangent*tangent,axis=1)/det**2
        weights=(2/n)*np.stack((np.cos(12*t),np.sin(12*t)))
        covariance[c,st,s,fine]=(weights*gradient2)@weights.T
    coefficients={}
    rows=table("probe_coefficients.csv")
    for r in rows:
        c,st,s,fine=int(r["case"]),r["state"],r["sample"],int(r["high_resolution"])
        a,phase=groups[c,st,s,fine]
        nominal,_=groups[-1,"off",s,fine]
        co=2*np.array([np.cos(phase),np.sin(phase)])@(a-nominal)/len(a)
        close(co,values(r,"cos_mm","sin_mm"),atol=1e-13)
        close(np.linalg.norm(co),float(r["amplitude_mm"]),atol=1e-13)
        coefficients[c,st,s,fine]=co
    select=json.loads((OUT/"probe_selection.json").read_text())
    begin,stop=[coefficients[2,k,"design",0] for k in ("0","1")]
    delta=stop-begin
    choice=np.clip(-begin@delta/(delta@delta),0,1)
    close(choice,select["selected"])
    for r in table("probe_blind_predictions.csv"):
        expected=begin+float(r["state"])*delta
        actual=coefficients[2,r["state"],"validation",0]
        close([np.linalg.norm(expected),np.linalg.norm(actual),np.linalg.norm(expected-actual)],values(r,"model_amplitude_mm","validation_amplitude_mm","vector_discrepancy_mm"),atol=1e-13)
    states=[("",TRACED),("sham_",TRACED),("exact_",TRACED)]
    for tag,case_list in states:
        for c in case_list:
            keys=[(c,tag+a,"validation",0) for a in ("minus","plus")]
            if tag=="exact_" and allow_pending and any(k not in coefficients for k in keys):
                continue
            minus,plus=[coefficients[k] for k in keys]
            if tag!="sham_":
                check(np.linalg.norm(plus)>np.linalg.norm(minus),f"Probe fundamental {tag} {c}")
    for r in table("probe_noise.csv"):
        c=int(r["case"])
        keys=[(c,r[k],"validation",0) for k in ("state_A","state_B")]
        a,b=[coefficients[k] for k in keys]
        close(np.linalg.norm(a-b),float(r["observed_vector_difference_mm"]))
        sigma=float(r["sigma_coord_mm"])
        cov=sigma**2*(covariance[keys[0]]+covariance[keys[1]])
        noncentral=(a-b)@np.linalg.solve(cov,a-b)
        close(ncx2.sf(chi2.ppf(.95,2),2,noncentral),float(r["detection_power"]))
    for r in table("probe_coherent_error.csv"):
        close(float(r["true_contrast_norm_mm"])/2,float(r["per_arm_deterministic_bias_radius_allowing_total_cancellation_mm"]))
    exact_file=OUT/"probe_exact_comparison.csv"
    if not allow_pending or exact_file.exists():
        records=table(exact_file.name)
        check({int(r["case"]) for r in records}==TRACED,"Calibrated probe coverage")
        for r in records:
            c=int(r["case"])
            for tag,key in [("exact_","exact_contrast_mm"),("sham_","prior_sham_contrast_mm"),("","prior_linear_constraint_contrast_mm")]:
                minus,plus=[coefficients[c,tag+a,"validation",0] for a in ("minus","plus")]
                close(np.linalg.norm(plus-minus),float(r[key]))
                if tag=="exact_":
                    close(plus-minus,values(r,"exact_contrast_cos_mm","exact_contrast_sin_mm"))
                    cov=(covariance[c,"exact_minus","validation",0]+covariance[c,"exact_plus","validation",0])*.1**2
                    for tau,col in [(0,"power_at_010mm"),(.05,"power_at_010mm_and_005mm_coherent")]:
                        nc=(plus-minus)@np.linalg.solve(cov+2*tau**2*np.eye(2),plus-minus)
                        close(ncx2.sf(chi2.ppf(.95,2),2,nc),float(r[col]))
    print(f"Probe: raw section chart, independent-noise power and {len(rows)} sine/cosine fits verified; two-point choice {choice:.7f}")
    return all((c,"exact_"+a,"validation",0) in coefficients for c in TRACED for a in ("minus","plus"))


def ancillary():
    d=table("island_comparison.csv")
    for r in d:
        sep=record(table("island_separations.csv"),case=r["case"],layout=r["layout"],cut=r["cut"],steps=384,seed_um=10)
        check(r["availability"]==sep["availability"],"Original island cut availability")
        if r["availability"]=="resolved":
            close(float(r["width_mm"]),1000*(float(sep["R_right_m"])-float(sep["R_left_m"])),atol=1e-10)
        else:
            check(r["width_mm"]=="","Unresolved width must be blank")
    check(record(d,case=0,layout="untrimmed",cut="center")["availability"]!="resolved","Documented reverse saddle failure")
    source=table("island_source_quadrature.csv")
    resolved={(int(r["case"]),r["layout"]) for r in d if r["cut"]=="center" and r["availability"]=="resolved"}
    check({(int(r["case"]),r["layout"]) for r in source}==resolved,"Source-quadrature coverage")
    for row in source:
        check(float(row["map_difference_m"])<1e-8,"Source quadrature at fixed spatial seed")
        if row["position"] in ("elliptic","hyperbolic"):
            check(float(row["min_lower_period_return_m"])>1e-3,"Lower-period source check")
    rot=json.loads((OUT/"switch_symmetry.json").read_text())
    check(rot["undisplaced_main_coils"] and rot["case_current_direction"]==2 and rot["maximum_relative_rotated_B"]<1e-12 and rot["rotated_section_endpoint_difference_mm"]<1e-7,"Single symmetric control")
    tol=table("switch_tolerance.csv")
    for s in (0.1,1.0):
        row=record(tol,case="all",cause="circuit_gain_hard_cap",sigma=s)
        check(int(row["draws"])==12*4096 and float(row["either_arm_above_1000At_fraction"])==0 and float(row["linear_hplus_gt_hminus_fraction"])==1,"Hard-capped gain sensitivity")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-pending",action="store_true",help="List unfinished archived outputs and audit the available ones")
    args=parser.parse_args()
    missing=[]
    def ready(filename):
        if (OUT/filename).is_file():
            return True
        missing.append(filename)
        return False
    active={}; action={}; widths={}
    protocols=[("switch","","switch",ALL,TRACED,TRACED),("switch_sham","sham_","sham",ALL,{2},{2}),("switch_exact","exact_","exact",TRACED,TRACED,{2})]
    for prefix,tag,name,cases,orbits,width_cases in protocols:
        kinds=[tag+"minus",tag+"plus"]
        audit_currents(prefix,kinds,cases,active)
        if ready(prefix+"_validation.csv"): audit_field(prefix,kinds,cases)
        if ready(prefix+"_orbits.csv"): audit_orbits(prefix,kinds,orbits)
        if ready(prefix+"_widths.csv"): widths[prefix]=audit_widths(prefix,kinds,width_cases)
        if ready("ribbon_flux_"+name+".csv"):
            action[prefix]=audit_flux(name,[(c,a) for c in orbits for a in kinds])
            for c in orbits:
                minus,plus=[abs(action[prefix][c,a]) for a in kinds]
                if name=="sham": check(abs(plus/minus-1)<.1,"Case 2 sham ribbon")
                else: check(plus>minus,"Active O-X flux contrast")
    original=[(c,a) for c in TRACED for a in ("joint8","harmonic8")]+[(2,"untrimmed")]
    audit_flux("original",original)
    if ready("switch_summary.csv"):
        s=table("switch_summary.csv")
        for prefix,tag,name,cases,orbits,width_cases in protocols:
            family={"switch":"active","sham":"control","exact":"calibrated"}[name]
            if prefix not in action or prefix not in widths: continue
            for c in orbits:
                for a in [tag+"minus",tag+"plus"]:
                    r=record(s,protocol=family,case=c,arm=a)
                    close(float(r["ribbon_uWb"]),action[prefix][c,a])
                    for cut,key in [("center","center_cut_mm"),("shared","common_cut_mm")]:
                        value=widths[prefix].get((c,a,cut))
                        if value is None: check(r[key]=="","Missing width must stay blank")
                        else: close(float(r[key]),value,atol=1e-10)
    ancillary()
    if not audit_probe(args.allow_pending): missing.append("six exact-arm probe coefficient records")
    if missing:
        print("PENDING: "+", ".join(missing))
        if not args.allow_pending: raise SystemExit(1)
    else:
        print("All archived revision checks passed.")


if __name__=="__main__":
    main()
