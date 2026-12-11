"""Check the distributed derived data using only Python's standard library."""
import csv
from pathlib import Path
from math import dist,isclose

here=Path(__file__).resolve().parent
def read(name):
    with (here/name).open() as f:return list(csv.DictReader(f))
def close(a,b,eps=5e-4):
    assert isclose(float(a),b,abs_tol=eps,rel_tol=0),(a,b)

profiles=read("cnt_iota_markers.csv")
assert len(profiles)==298
for row in read("cnt_iota_ranges.csv"):
    ys=[float(p["iota"]) for p in profiles if (p["geometry"],p["current_ratio"])==(row["geometry"],row["current_ratio"])]
    assert len(ys)==int(row["markers"])
    close(row["iota_min"],min(ys),1e-12)
    close(row["iota_max"],max(ys),1e-12)

cells=read("cnt_beam_cells.csv")
assert len({(p["R_mm"],p["Z_mm"]) for p in cells if p["bin_mm"]=="2.0"})==4445
poses=read("cnt_device_filaments.csv")
assert len(poses)==32
for p in poses:close(sum(float(p[k])**2 for k in ("nx","ny","nz")),1,1e-12)

returns=read("cnt_measured_return.csv")
assert len(returns)==48
for row in returns:
    assert row["seeded"]==row["finite"]
    if (row["bin_mm"],row["steps_per_turn"],row["direction"],row["assignment"])!=("2","256","1","same"): continue
    exp={("nominal","1"):(4.744,23.405),("nominal","3"):(3.207,14.076),
         ("IL_fit_only","1"):(3.796,41.117),("IL_fit_only","3"):(1.673,6.289)}
    for k,v in zip(("median_finite_mm","p90_finite_mm"),exp[row["coil_model"],row["turns"]]):close(row[k],v)

travel=[p for p in read("cnt_return_travel_control.csv") if (p["bin_mm"],p["direction"],
        p["steps_per_turn"],p["min_both_travel_mm"],p["travel_ratio_limit"])==("2","1","256","10.0","1.25")]
assert len(travel)==2 and all(int(r["paired_seeds"])==494 for r in travel)
for p,v in zip(travel,(1.981,1.500)):close(p["median_miss_mm"],v)

registration=read("cnt_registration.csv")
assert len(registration)==18
for a,b in zip(registration[::2],registration[1::2]):
    assert a["dR_mm"]==b["dR_mm"] and a["dZ_mm"]==b["dZ_mm"]
    assert float(a["median_mm"])>float(b["median_mm"]) and float(a["p90_mm"])>float(b["p90_mm"])
roots=read("cnt_retraced_period3.csv")
fine=[p for p in roots if p["steps_per_turn"]=="512"]
assert len(fine)==12
for p in fine:
    xy=(float(p["R_m"]),float(p["Z_m"]))
    assert float(p["closure3_m"])<1e-7 and float(p["closure1_m"])>.05
    close(p["det_monodromy"],1,1e-5)
    same=[q for q in fine if q["local_type"]==p["local_type"]]
    assert min(dist((float(p["next_R_m"]),float(p["next_Z_m"])),(float(q["R_m"]),float(q["Z_m"]))) for q in same)<1e-7
    coarse=[q for q in roots if q["steps_per_turn"]=="256" and q["local_type"]==p["local_type"]]
    assert min(dist(xy,(float(q["R_m"]),float(q["Z_m"]))) for q in coarse)<5e-7
for f in ("cnt_device_checks.png","cnt_heldout_map.png"):
    assert (here/f).read_bytes().startswith(b"\x89PNG")
print("CNT archive, field inputs, instrument registration, paired return tests and periodic-orbit cycles verified.")
