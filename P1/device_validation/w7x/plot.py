"""Render only the numbers transcribed from the published experimental graph."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    rows = [d for d in read("markers.csv") if d["figure"] == "13"]
    predictions = read("leave_phase_out.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), constrained_layout=True)
    for k, (lobe, color) in enumerate((("A", "#17677d"), ("B", "#ad5138"))):
        group = [d for d in rows if d["lobe"] == lobe]
        gpred = [d for d in predictions if d["lobe"] == lobe]
        phase = np.array([int(d["phase_deg"]) for d in group])
        obs = np.array([float(d["width_cm"]) for d in group])
        xx = phase + [-3, 3][k]
        axes[0].plot(xx, obs, "o", ms=5, color=color, label=f"Lobe {lobe}")
        for xp, row in zip(xx, group):
            lo = float(row["lower_cm"] or row["width_cm"])
            hi = float(row["upper_cm"])
            axes[0].vlines(xp, lo, hi, color=color, lw=1)
            if row["lower_cm"]:
                axes[0].hlines(lo, xp-2.5, xp+2.5, color=color, lw=1)
            axes[0].hlines(hi, xp-2.5, xp+2.5, color=color, lw=1)
        residual = [float(d["harmonic_from_other_four_cm"])-float(d["observed_cm"]) for d in gpred]
        axes[1].plot(xx, residual, "o", ms=5, color=color)
    axes[0].set(ylabel="Measured island-lobe width (cm)", ylim=(2,22))
    axes[1].axhline(0, color=".35", lw=0.8)
    axes[1].set(ylabel="Held-out prediction minus width (cm)", ylim=(-7,7))
    for ax in axes:
        ax.set(xticks=phase, xlabel="Applied trim phase (degrees)", xlim=(-166,166))
        ax.grid(axis="y", alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False)
    axes[0].set_title("(a) Fixed nominal peak of 100 A", loc="left", fontsize=10)
    axes[1].set_title("(b) Both lobes held out at each phase", loc="left", fontsize=10)
    fig.savefig(HERE/"validation.png", dpi=220, facecolor="white")


if __name__ == "__main__":
    main()
