"""Leave out whole W7-X trim phases, including both lobes from each image."""
from pathlib import Path
import csv
import itertools
import json
import numpy as np
from scipy.optimize import linprog


HERE = Path(__file__).resolve().parent
ANGLE = np.array([-144, -72, 0, 72, 144])
LABEL = ("A", "B")
ART_PIXEL_CM = 1 / 31.25


def harmonic_design(degrees):
    angle = np.radians(degrees)
    return np.column_stack([np.ones(len(angle)), np.cos(angle), np.sin(angle)])


def leave_phase_out(x, y):
    predictions, baseline, amplification = [], [], []
    for j in range(len(x)):
        keep = np.arange(len(x)) != j
        weights = x[j] @ np.linalg.pinv(x[keep])
        predictions.append(weights @ y[keep])
        baseline.append(y[keep].mean(axis=0))
        amplification.append(1 + abs(weights).sum())
    return np.array(predictions), np.array(baseline), max(amplification)


def interval(weights, lo, hi):
    # A missing endpoint propagates only on the side which actually uses it.
    lower = sum(w * (l if w > 0 else h) for w, l, h in zip(weights, lo, hi) if abs(w) > 1e-12)
    upper = sum(w * (h if w > 0 else l) for w, l, h in zip(weights, lo, hi) if abs(w) > 1e-12)
    return lower, upper


def write_csv(filename, rows):
    with (HERE / filename).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 6) if np.isfinite(v) else "")
                             if isinstance(v, float) else v for k, v in row.items()})


def graphic_interval_feasibility(x, lower, upper):
    # A first harmonic has three degrees of freedom. Enlarge every visible
    # interval equally and solve for the least enlargement admitting a curve.
    inequalities, limits = [], []
    for row, lo, hi in zip(x, lower, upper):
        if np.isfinite(lo):
            inequalities.append(np.r_[-row, -1])
            limits.append(-lo)
        if np.isfinite(hi):
            inequalities.append(np.r_[row, -1])
            limits.append(hi)
    result = linprog([0, 0, 0, 1], A_ub=inequalities, b_ub=limits,
                     bounds=[(None, None)]*3 + [(0, None)], method="highs")
    assert result.success
    return {"minimum_extra_cm": float(result.fun), "example_coefficients": result.x[:3].tolist()}


def run():
    with (HERE / "markers.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    phase = {(int(d["phase_deg"]), d["lobe"]): d for d in data if d["figure"] == "13"}
    scan = {(int(d["peak_current_A"]), d["lobe"]): d for d in data if d["figure"] == "12"}
    def stack(index, keys, field):
        return np.array([[float(index[(k, lobe)][field] or np.nan) for lobe in LABEL] for k in keys])
    y, lo, hi = (stack(phase, ANGLE, field) for field in ["width_cm", "lower_cm", "upper_cm"])
    x = harmonic_design(ANGLE)
    yhat, const, amplification = leave_phase_out(x, y)
    rows = []
    for i, deg in enumerate(ANGLE):
        for k, lobe in enumerate(LABEL):
            rows.append(dict(phase_deg=deg, lobe=lobe, observed_cm=y[i,k],
                             harmonic_from_other_four_cm=yhat[i,k], constant_from_other_four_cm=const[i,k]))
    write_csv("leave_phase_out.csv", rows)
    pairs = []
    for i, j in itertools.combinations(range(len(ANGLE)), 2):
        keep = np.ones(len(x), dtype=bool)
        keep[[i, j]] = False
        weights = (x[j] - x[i]) @ np.linalg.inv(x[keep])
        pred = weights @ y[keep]
        for k, lobe in enumerate(LABEL):
            reported_lo, reported_hi = interval(weights, lo[keep, k], hi[keep, k])
            pairs.append(dict(phase_from_deg=ANGLE[i], phase_to_deg=ANGLE[j], lobe=lobe,
                              measured_delta_cm=y[j,k] - y[i,k], measured_lo_cm=lo[j,k] - hi[i,k],
                              measured_hi_cm=hi[j,k] - lo[i,k], held_out_prediction_cm=pred[k],
                              training_bounds_delta_lo_cm=reported_lo, training_bounds_delta_hi_cm=reported_hi,
                              training_digitization_max_error_cm=ART_PIXEL_CM * abs(weights).sum(),
                              sign_agrees=int(np.sign(pred[k]) == np.sign(y[j,k] - y[i,k]))))
    write_csv("leave_two_phases_out.csv", pairs)
    amp = stack(scan, [50, 100, 200], "width_cm")
    ratio = (np.sqrt(100) - np.sqrt(50)) / (np.sqrt(200) - np.sqrt(50))
    midpoint = (1-ratio)*amp[0] + ratio*amp[2]
    linear_amp = (2*amp[0] + amp[2])/3
    total = float(np.sqrt(np.mean((yhat-y)**2)))
    compatibility = {l: graphic_interval_feasibility(x, lo[:,k], hi[:,k]) for k,l in enumerate(LABEL)}
    # Independent certificate using four B-lobe observations. The signed
    # contrast vanishes for *every* first harmonic on these abscissae.
    short, long = (3-np.sqrt(5))/4, (np.sqrt(5)-1)/4
    witness = np.array([-short, long, -long, short])
    assert np.allclose(witness @ x[:4], 0) and np.isclose(abs(witness).sum(), 1)
    lower_certificate, _ = interval(witness, lo[:4,1], hi[:4,1])
    assert np.isclose(lower_certificate, compatibility["B"]["minimum_extra_cm"])
    rank = 0
    for order in itertools.permutations(range(5)):
        yp = y[list(order), :]
        perm_pred, _, _ = leave_phase_out(x, yp)
        rank += int(np.sqrt(np.mean((perm_pred-yp)**2)) <= total + 1e-9)
    result = dict(
        n_phases=5, n_lobes_per_phase=2,
        rmse_cm_harmonic_lobes=np.sqrt(((yhat-y)**2).mean(axis=0)).tolist(),
        rmse_cm_no_phase_lobes=np.sqrt(((const-y)**2).mean(axis=0)).tolist(),
        pooled_rmse_cm_harmonic=total,
        pooled_rmse_cm_no_phase=float(np.sqrt(np.mean((const-y)**2))),
        measurement_minus_prediction_one_artwork_pixel_max_delta_cm=ART_PIXEL_CM*amplification,
        correct_pairwise_order_per_lobe=[sum(r["sign_agrees"] for r in pairs if r["lobe"]==l) for l in LABEL],
        permutations_equal_or_better=rank, paired_phase_permutations=120,
        amplitude_100A_held_out_cm=amp[1].tolist(),
        amplitude_100A_sqrtI_prediction_cm=midpoint.tolist(),
        amplitude_100A_linearI_prediction_cm=linear_amp.tolist(),
        first_harmonic_reported_interval_test=compatibility,
        B_certificate_degrees=ANGLE[:4].tolist(), B_certificate_weights=witness.tolist(),
        B_certificate_lower_bound_cm=lower_certificate)
    (HERE / "results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
