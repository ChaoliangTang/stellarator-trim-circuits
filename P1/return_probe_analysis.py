"""Fit a finite-section response, select a current on design data, and test it."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from return_probe import OUT, PROBES, name, run_job
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2


def read(path):
    return np.genfromtxt(path,names=True,delimiter=",",dtype=None,encoding="utf-8")


def write(filename,rows):
    with (OUT/filename).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def model(case,state,sample,fine=False,npoints=None):
    obs=read(name(case,state,sample,fine))
    ref=read(name(-1,"off",sample,fine))
    N=len(obs)
    ids=np.arange(N) if npoints is None else np.rint(np.arange(npoints)*N/npoints).astype(int)
    phase=obs["phase"][ids]
    design=np.column_stack((np.ones(len(phase)),np.cos(phase),np.sin(phase)))
    weights=np.linalg.pinv(design)
    displacement=obs["radial_displacement_mm"][ids]-ref["radial_displacement_mm"][ids]
    coef=weights@displacement
    def covariance(table):
        gradients=table["grad_RZ_start_norm"][ids]**2+table["grad_RZ_end_norm"][ids]**2
        return (weights[1:]*gradients[None,:])@weights[1:].T
    return dict(coef=coef[1:],offset=coef[0],noise=covariance(obs),refnoise=covariance(ref),
                phase=phase,delta=displacement,fit=design@coef,n=len(ids),cond=np.linalg.cond(design))


def choose():
    # Only these two 31-ray operating-point measurements enter the selection.
    start=model(2,"0","design")["coef"]
    stop=model(2,"1","design")["coef"]
    d=stop-start
    raw=-float(start@d)/(d@d)
    selected=float(np.clip(raw,0.,1.))
    return f"{selected:.7f}",dict(unconstrained=raw,selected=selected,
        first=0,last=1,design_case=2,design_count=31,
        predicted_amplitude_mm=np.linalg.norm(start+selected*d))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3,choices=(1,2,3))
    parser.add_argument("--selected-only",action="store_true")
    parser.add_argument("--sham-only",action="store_true")
    parser.add_argument("--exact-only",action="store_true")
    args=parser.parse_args()
    selected,selection=choose()
    (OUT/"probe_selection.json").write_text(json.dumps(selection,indent=2))
    if args.selected_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[(k,st,"validation",False) for k in (2,0,11) for st in ("minus","plus")]
            jobs.extend((k,selected,"validation",False) for k in (2,0,7))
            jobs.extend((2,st,"design",fine) for fine in (False,True) for st in ("minus","plus"))
            for fname in pool.map(run_job,jobs):
                print(fname,flush=True)
        return
    if args.sham_only or args.exact_only:
        prefix="exact" if args.exact_only else "sham"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[(k,prefix+"_"+arm,"validation",False) for k in (2,0,11) for arm in ("minus","plus")]
            for fname in pool.map(run_job,jobs):
                print(fname,flush=True)
        return
    summaries=[]; noise_rows=[]; coherent_rows=[]; grid_rows=[]; selection_rows=[]
    ref_table=list(csv.DictReader((OUT/"harmonic_control.csv").open()))
    switch_table=list(csv.DictReader((OUT/"switch_design.csv").open()))
    sham_table=list(csv.DictReader((OUT/"switch_sham_design.csv").open()))
    states=["off","0","0.25","0.5","0.75","1",selected,"minus","plus","sham_minus","sham_plus","exact_minus","exact_plus"]
    maps={}
    for case in (2,0,7,11):
        for s in ("design","validation"):
            for fine in (False,True):
                for state in states:
                    if not name(case,state,s,fine).is_file():
                        continue
                    fit=model(case,state,s,fine)
                    c=fit["coef"]
                    maps[case,state,s,fine]=fit
                    parent_label={"off":"untrimmed","0":"joint8","1":"harmonic8"}.get(state)
                    prior=next((r for r in ref_table if int(r["case"])==case and r["layout"]==parent_label),None)
                    predicted = 1000*24*np.pi*float(prior["fundamental_nonlinear_m"]) if prior else ""
                    if state in ("plus","minus"):
                        row=next(r for r in switch_table if int(r["case"])==case and r["arm"]==state)
                        predicted=1000*24*np.pi*float(row["refined_linear_fundamental_m_rad"])
                    if state in ("sham_plus","sham_minus"):
                        row=next(r for r in sham_table if int(r["case"])==case and r["arm"]==state)
                        predicted=1000*24*np.pi*float(row["first_harmonic_m_rad"])
                    summaries.append(dict(case=case,state=state,sample=s,high_resolution=int(fine),N=fit["n"],
                        offset_mm=fit["offset"],cos_mm=c[0],sin_mm=c[1],amplitude_mm=np.linalg.norm(c),
                        higher_content_RMS_mm=np.sqrt(np.mean((fit["delta"]-fit["fit"])**2)),
                        conditional_design=np.linalg.cond(fit["noise"]),
                        first_order_full_field_prediction_mm=predicted))
    write("probe_coefficients.csv",summaries)

    rng=np.random.default_rng(371216)
    threshold=chi2.ppf(.95,2)
    power_nc=brentq(lambda q:ncx2.sf(threshold,2,q)-.95,1,50)
    for case in (2,0,7,11):
        pairs=[("0","off"),("0","1"),("0",selected),("1",selected),("plus","minus"),("sham_plus","sham_minus"),("exact_plus","exact_minus")]
        for st1,st2 in pairs:
            if (case,st1,"validation",False) not in maps or (case,st2,"validation",False) not in maps:
                continue
            A,B=(maps[case,st,"validation",False] for st in (st1,st2))
            signal=A["coef"]-B["coef"]
            var=A["noise"]+B["noise"]
            norm=np.sqrt(signal@np.linalg.solve(var,signal))
            for sigma in (0.,.025,.05,.10,.25):
                def noncentrality(tau):
                    covariance=sigma*sigma*var+2*tau*tau*np.eye(2)
                    if sigma==0 and tau==0:
                        return np.inf
                    return float(signal@np.linalg.solve(covariance,signal))
                tau_limit=None
                if noncentrality(0.)>power_nc:
                    tau_limit=brentq(lambda tau: noncentrality(tau)-power_nc,1.e-14,1.)
                for tau in (0.,.01,.025,.05,.10):
                    nc=noncentrality(tau)
                    coherent_rows.append(dict(case=case,state_A=st1,state_B=st2,
                        independent_coordinate_sd_mm=sigma,per_arm_coherent_coefficient_sd_mm=tau,
                        true_contrast_norm_mm=np.linalg.norm(signal),
                        power=1. if np.isinf(nc) else ncx2.sf(threshold,2,nc),
                        largest_coherent_sd_for_95pct_power_mm=tau_limit,
                        per_arm_deterministic_bias_radius_allowing_total_cancellation_mm=np.linalg.norm(signal)/2))
            pair_rng=np.random.default_rng(20261211+case) if st1=="exact_plus" else rng
            noise_a=pair_rng.multivariate_normal(np.zeros(2),A["noise"],size=100000)
            noise_b=pair_rng.multivariate_normal(np.zeros(2),B["noise"],size=100000)
            common=pair_rng.multivariate_normal(np.zeros(2),A["refnoise"],size=100000)
            for sigma in (.025,.05,.10,.25,.5,1.):
                a=np.linalg.norm(A["coef"]+sigma*(noise_a-common),axis=1)
                b=np.linalg.norm(B["coef"]+sigma*(noise_b-common),axis=1)
                noise_rows.append(dict(case=case,state_A=st1,state_B=st2,n=A["n"],sigma_coord_mm=sigma,
                    observed_vector_difference_mm=np.linalg.norm(signal),
                    sigma_for_95pct_power_mm=norm/np.sqrt(power_nc),
                    sigma_for_mean_at_5pct_threshold_mm=norm/np.sqrt(threshold),
                    detection_power=ncx2.sf(threshold,2,(norm/sigma)**2),
                    probability_observed_A_exceeds_B=np.mean(a>b)))
        for st in ("off","0","1",selected,"plus","minus","sham_plus","sham_minus","exact_plus","exact_minus"):
            if (case,st,"validation",False) not in maps:
                continue
            for nsub in (8,12,16,24,31,43):
                f=model(case,st,"validation",npoints=nsub)
                grid_rows.append(dict(case=case,state=st,npoints=nsub,fit_condition=f["cond"],
                         cos_mm=f["coef"][0],sin_mm=f["coef"][1],amplitude_mm=np.linalg.norm(f["coef"])))
    write("probe_noise.csv",noise_rows)
    write("probe_coherent_error.csv",coherent_rows)
    exact_summary=[]
    for case in (2,0,11):
        if (case,"exact_plus","validation",False) not in maps:
            continue
        sel=lambda group: next(r for r in noise_rows if r["case"]==case and r["state_A"]==group
                                and r["sigma_coord_mm"]==.10)
        linear,sham,exact=(sel(k) for k in ("plus","sham_plus","exact_plus"))
        coherent=next(r for r in coherent_rows if r["case"]==case and r["state_A"]=="exact_plus"
                      and r["independent_coordinate_sd_mm"]==.10 and r["per_arm_coherent_coefficient_sd_mm"]==.05)
        low,high=(maps[case,state,"validation",False]["coef"] for state in ("exact_minus","exact_plus"))
        exact_summary.append(dict(case=case,exact_minus_amplitude_mm=np.linalg.norm(low),
            exact_plus_amplitude_mm=np.linalg.norm(high),exact_contrast_cos_mm=high[0]-low[0],
            exact_contrast_sin_mm=high[1]-low[1],exact_contrast_mm=exact["observed_vector_difference_mm"],
            prior_linear_constraint_contrast_mm=linear["observed_vector_difference_mm"],
            prior_sham_contrast_mm=sham["observed_vector_difference_mm"],
            max_coordinate_sd_for_95pct_power_mm=exact["sigma_for_95pct_power_mm"],
            power_at_010mm=exact["detection_power"],ordering_probability_at_010mm=exact["probability_observed_A_exceeds_B"],
            max_per_arm_coherent_sd_at_010mm_for_95pct_power_mm=coherent["largest_coherent_sd_for_95pct_power_mm"],
            power_at_010mm_and_005mm_coherent=coherent["power"]))
    if exact_summary:
        write("probe_exact_comparison.csv",exact_summary)
    write("probe_sample_counts.csv",grid_rows)
    start=maps[2,"0","design",False]["coef"]
    stop=maps[2,"1","design",False]["coef"]
    for st in ("0","0.25","0.5","0.75","1",selected):
        predicted=(1-float(st))*start+float(st)*stop
        actual=maps[2,st,"validation",False]["coef"]
        selection_rows.append(dict(state=st,model_amplitude_mm=np.linalg.norm(predicted),
            validation_amplitude_mm=np.linalg.norm(actual),vector_discrepancy_mm=np.linalg.norm(actual-predicted)))
    write("probe_blind_predictions.csv",selection_rows)
    feedback=[]
    initial=maps[2,"0","design",False]
    final=maps[2,"1","design",False]
    noisy_start=rng.multivariate_normal(np.zeros(2),initial["noise"],size=100000)
    noisy_stop=rng.multivariate_normal(np.zeros(2),final["noise"],size=100000)
    common=rng.multivariate_normal(np.zeros(2),initial["refnoise"],size=100000)
    for sigma in (.005,.025,.05,.10,.25):
        begin=start+sigma*(noisy_start-common)
        delta=stop+sigma*(noisy_stop-common)-begin
        raw=-(begin*delta).sum(axis=1)/(delta*delta).sum(axis=1)
        fitted=np.clip(raw,0.,1.)
        quant=np.quantile(fitted,[.05,.5,.95])
        feedback.append(dict(sigma_coord_mm=sigma,selected_fraction_p05=quant[0],
            selected_fraction_median=quant[1],selected_fraction_p95=quant[2],
            fraction_at_upper_bound=np.mean(raw>=1.)))
    write("probe_feedback_noise.csv",feedback)

    fig,(left,mid,right)=plt.subplots(1,3,figsize=(10.2,3.40),constrained_layout=True)
    theta=np.linspace(0,2*np.pi,200)
    for s,color,label in [("0","#9e482e","Joint"),("1","#186c70","Harmonic")]:
        f=maps[2,s,"validation",False]
        left.scatter(np.rad2deg(f["phase"]%(2*np.pi)),f["delta"],color=color,s=9,alpha=.65)
        left.plot(np.rad2deg(theta),f["offset"]+np.cos(theta)*f["coef"][0]+np.sin(theta)*f["coef"][1],
                  color=color,lw=1.5,label=label)
    left.set(xlabel="Launch phase, 12θ (degrees)",ylabel="Nominal-subtracted return (mm)",
             xticks=[0,90,180,270,360],title="(a) 43 held-out launches")
    left.legend(frameon=False,fontsize=8)
    ab=np.array([0.,.25,.5,.75,1.])
    for sample,marker,label in [("design","o","31 launches"),("validation","x","43 held out")]:
        y=[np.linalg.norm(maps[2,st,sample,False]["coef"]) for st in ("0","0.25","0.5","0.75","1")]
        mid.plot(ab,y,marker=marker,ms=5,lw=1.1,label=label)
    mid.plot(float(selected),np.linalg.norm(maps[2,selected,"validation",False]["coef"]),
             marker="*",color="#802451",ms=10,lw=0,label="Two-point selection")
    mid.set(xlabel="Fraction of harmonic correction",ylabel="Return harmonic amplitude (mm)",
            title="(b) Representative case")
    mid.legend(frameon=False,fontsize=7)
    x=np.geomspace(.01,1.,180)
    curves=[(2,"exact_minus","Calibrated, case 2","#994626","-"),
            (0,"exact_minus","Calibrated, case 0","#246185","-"),
            (11,"exact_minus","Calibrated, case 11","#247463","-"),
            (2,"minus","Finite, case 2","#57505b","--"),
            (2,"sham_minus","Off-resonant, case 2","#57505b","-.")]
    for case,arm,label,color,style in curves:
        data=next(r for r in noise_rows if r["case"]==case and r["state_B"]==arm)
        nc=(data["sigma_for_95pct_power_mm"]*np.sqrt(power_nc)/x)**2
        right.plot(x,ncx2.sf(threshold,2,nc),label=label,color=color,ls=style,lw=1.45)
    right.axhline(.95,color=".5",ls=":",lw=.8)
    right.set(xscale="log",xlabel="One-coordinate readout SD (mm)",ylabel="Detection power",
              ylim=(0,1.04),title="(c) Current-switch detection")
    handles,labels=right.get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=5,frameon=False,fontsize=7)
    for ax in (left,mid,right):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT.parent/"figures/probe_returns.png",dpi=240)
    print("Selected current fraction",selected,flush=True)


if __name__=="__main__":
    main()
