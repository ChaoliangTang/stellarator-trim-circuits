"""Export the eight-split wiring schedule and supply utilization of archived designs."""
import csv
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"


def write_rows(filename, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def circuit_groups(pair_count, split_ids):
    groups = []
    for pair in range(pair_count):
        if pair in split_ids:
            groups.extend([(pair,), (pair + pair_count,)])
        else:
            groups.append((pair, pair + pair_count))
    return groups


def main():
    design = json.loads((RESULTS / "design.json").read_text(encoding="utf-8"))
    n = design["pair_count"]
    order = design["split_order"]
    if sorted(order) != list(range(n)):
        raise ValueError("The pair ranking must be a permutation of the pair indices.")
    groups = circuit_groups(n, set(order[:8]))
    schedule = []
    for channel, loops in enumerate(groups):
        pair = loops[0] % n
        ip, it = design["pairs_grid_index"][pair]
        for loop in loops:
            schedule.append(dict(channel_0based=channel, winding_0based=loop,
                                 pair_0based=pair, split_rank_1based=order.index(pair) + 1,
                                 period_0based=loop // n, phi_grid_first_period=ip,
                                 poloidal_grid=it, connection="independent" if len(loops) == 1 else "series"))
    write_rows("fed_wiring.csv", schedule)

    with (RESULTS / "correction.csv").open(encoding="utf-8", newline="") as source:
        settings = list(csv.DictReader(source))
    with np.load(RESULTS / "correction_currents.npz") as archive:
        currents = archive["physical_currents_At"]
    if currents.shape != (len(settings), 2 * n):
        raise ValueError("Mismatch between the currents and operating-point table.")
    summaries = []
    by_case = []
    for split in (0, 8, n):
        group = circuit_groups(n, set(order[:split]))
        for cap in (250, 1000, 4000):
            rows = [i for i, row in enumerate(settings) if int(row["nsplit"]) == split and float(row["cap_At"]) == cap]
            if len(rows) != 32 or len({settings[i]["case"] for i in rows}) != 32:
                raise ValueError("Missing or repeated displacement case.")
            block = currents[rows]
            for loops in group:
                if len(loops) == 2:
                    np.testing.assert_allclose(block[:, loops[0]], block[:, loops[1]], rtol=0, atol=1e-7)
            actual = np.abs(block[:, [loops[0] for loops in group]])
            if actual.max() > cap + 1e-5:
                raise ValueError("An archived command exceeds its declared limit.")
            count = (actual >= cap - 1e-5).sum(axis=1)
            by_case.extend(dict(split_pairs=split, channels=len(group), cap_At=cap,
                                assembly=int(settings[row]["case"]), at_limit=int(value))
                           for row, value in zip(rows, count))
            summaries.append(dict(split_pairs=split, channels=len(group), cap_At=cap,
                                  displacement_cases=len(rows), min_at_limit=int(count.min()),
                                  median_at_limit=float(np.median(count)), max_at_limit=int(count.max())))
    write_rows("fed_channel_utilization.csv", summaries)
    write_rows("fed_channel_utilization_by_case.csv", by_case)
    print(f"Wrote {len(schedule)} winding assignments and {len(summaries)} operating-envelope summaries.")


if __name__ == "__main__":
    main()
