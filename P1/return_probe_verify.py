"""Independently audit the finite-section coefficients from the archived return records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results"


def table(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write-manifest",action="store_true")
    args=parser.parse_args()
    outputs=sorted((RESULTS/"probe_traces").glob("*.csv"))
    n_records=0
    observed={}
    for path in outputs:
        rows=table(path)
        n=len(rows)
        first=rows[0]
        assert n=={"design":31,"validation":43}[first["sample"]]
        assert [int(row["phase_index"]) for row in rows]==list(range(n))
        for row in rows:
            assert all(math.isfinite(float(row[key])) for key in ("theta","phase","launch_R_m",
                "launch_Z_m","endpoint_R_m","endpoint_Z_m","radial_displacement_mm"))
            assert float(row["chart_residual_m"])<2.01e-13
            assert float(row["max_current_At"])<=1000.000001
        observed[(first["case"],first["state"],first["sample"],first["fine"])]=rows
        n_records+=n
    summaries=table(RESULTS/"probe_coefficients.csv")
    for result in summaries:
        sample=result["sample"]; fine=result["high_resolution"]
        rows=observed[(result["case"],result["state"],sample,fine)]
        base=observed[("-1","off",sample,fine)]
        values=[float(r["radial_displacement_mm"])-float(b["radial_displacement_mm"])
                for r,b in zip(rows,base)]
        for func,col in ((math.cos,"cos_mm"),(math.sin,"sin_mm")):
            direct=2*sum(v*func(float(r["phase"])) for v,r in zip(values,rows))/len(rows)
            assert abs(direct-float(result[col]))<3e-13,(result,col,direct)
    files=outputs+sorted(p for p in RESULTS.glob("probe_*") if p.is_file() and p.name!="probe_manifest.json")
    files+=sorted(ROOT.glob("return_probe*.py"))+[ROOT/"figures/probe_returns.png"]
    files+=[RESULTS/name for name in ("fields.npz","periodic_orbit.json","harmonic_controls.npz",
            "harmonic_control.csv","switch_currents.npz","switch_design.csv",
            "switch_sham_currents.npz","switch_sham_design.csv","switch_exact_currents.npz",
            "switch_exact_design.csv")]
    result=dict(trace_groups=len(outputs),twelve_turn_trajectories=n_records,
                audited_coefficient_pairs=len(summaries),
                sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    target=RESULTS/"probe_manifest.json"
    if args.write_manifest:
        target.write_text(json.dumps(result,indent=2),encoding="utf-8")
    else:
        assert result==json.loads(target.read_text()),"Probe file or count differs from the delivered manifest"
    print(f"{len(outputs)} groups, {n_records} trajectories and {len(summaries)} independently checked coefficient pairs")


if __name__=="__main__":
    main()
