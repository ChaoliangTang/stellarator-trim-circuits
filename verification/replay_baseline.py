"""Recompute the original full-torus calculation into a new directory and compare outputs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image


ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"P1"


def compare_csv(path,ref):
    with path.open(newline="",encoding="utf-8-sig") as f,ref.open(newline="",encoding="utf-8-sig") as g:
        first,second=csv.reader(f),csv.reader(g)
        rows_a,rows_b=list(first),list(second)
    ok=len(rows_a)==len(rows_b)
    for a,b in zip(rows_a,rows_b):
        if len(a)!=len(b):return False
        for u,v in zip(a,b):
            if u==v:continue
            try:
                ok &= math.isclose(float(u),float(v),rel_tol=1e-6,abs_tol=1e-8)
            except ValueError:
                return False
    return bool(ok)


def compare_array(a,b):
    if a.shape!=b.shape:return False
    if a.dtype.kind not in "biufc" or b.dtype.kind not in "biufc":return np.array_equal(a,b)
    return np.allclose(a,b,rtol=1e-6,atol=1e-8,equal_nan=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"verification/clean_replay")
    parser.add_argument("--core-only",action="store_true",help="Run just experiment.py from supplied geometry")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--exact",action="store_true",help="Also require identical table bytes and figure pixels")
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    for code in REFERENCE.glob("*.py"):shutil.copyfile(code,output/code.name)
    shutil.copytree(REFERENCE/"input",output/"input")
    commands=[["experiment.py"]]
    if not args.core_only:
        commands+=[[name+".py"] for name in ("correlation","validation","resonance","target_return",
                    "fixed_points","manifold","harmonic_control")]
        commands += [["harmonic_orbits.py","--workers",str(args.workers)],["check_harmonics.py"],["figures.py"]]
    env=dict(os.environ,PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    report={"commands":[],"files":[]}
    for argv in commands:
        start=time.monotonic()
        print("Running"," ".join(argv),flush=True)
        subprocess.run([sys.executable,*argv],cwd=output,env=env,check=True)
        report["commands"].append({"command":" ".join(argv),"seconds":round(time.monotonic()-start,2)})
    failed=[]
    for p in sorted((output/"results").glob("*"))+sorted((output/"figures").glob("*.png")):
        if not p.is_file() or p.suffix not in (".csv",".npz",".npy",".png"):continue
        rel=p.relative_to(output)
        ref=REFERENCE/rel
        byte_equal=hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(ref.read_bytes()).digest()
        if p.suffix==".csv": numeric=compare_csv(p,ref)
        elif p.suffix==".npz":
            with np.load(p) as a,np.load(ref) as b:
                numeric=set(a.files)==set(b.files) and all(compare_array(a[key],b[key]) for key in a.files)
        elif p.suffix==".npy":numeric=compare_array(np.load(p),np.load(ref))
        else:
            with Image.open(p) as a,Image.open(ref) as b:
                numeric=np.array_equal(np.asarray(a),np.asarray(b))
        rec={"file":rel.as_posix(),"byte_equal":byte_equal,"numeric_or_pixel_equal":bool(numeric)}
        report["files"].append(rec)
        if (p.suffix!=".png" and not numeric) or (args.exact and
                ((p.suffix==".csv" and not byte_equal) or (p.suffix==".png" and not numeric))):
            failed.append(rel.as_posix())
    (output/"replay_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if failed:raise SystemExit("Differences beyond the requested check: "+", ".join(failed))
    print(f"Compared {len(report['files'])} outputs. See {output/'replay_summary.json'}.")


if __name__=="__main__":
    main()
