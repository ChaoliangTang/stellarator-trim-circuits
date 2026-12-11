"""Calibrate circle centres and visible interval caps of Lazerson et al. (2016).

Coordinates are integer source-figure pixels, origin upper left. The retained
annotations were visually identified in the native figure, independent of the
overlaid fit curves. --pdf cross-checks their position on a known public PDF.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io


HERE = Path(__file__).resolve().parent
RGB_HASH = {
    12: "b5a9f859508df286a4da15f4bf4cd258f810535cf32021d18911ab03b24c6b91",
    13: "be77868256ab0de646b1698e3624211446a3ed0a4f40eff8ab7c6983f4168fc2",
}
# Rows hold phase, nominal peak current, abscissa pixel, lobe label, centre
# pixel, low-width cap pixel, and high-width cap pixel. Null means obscured.
PHASE = [
    (-144, 100, 212, "A", 288, 314, 262),
    (-144, 100, 212, "B", 358, 384, 332),
    (-72, 100, 371, "A", 414, None, 362),
    (-72, 100, 371, "B", 362, 466, 258),
    (0, 100, 530, "A", 485, 527, 444),
    (0, 100, 530, "B", 588, 635, 542),
    (72, 100, 688, "A", 259, 262, 257),
    (72, 100, 688, "B", 370, 373, 368),
    (144, 100, 847, "A", 159, 211, 108),
    (144, 100, 847, "B", 299, 352, 248),
]
AMPLITUDE = [
    (72, 50, 488, "A", 352, None, 308),
    (72, 50, 488, "B", 415, 460, 370),
    (72, 100, 635, "A", 276, None, 231),
    (72, 100, 635, "B", 365, 411, 321),
    (72, 200, 843, "A", 124, 169, 79),
    (72, 200, 843, "B", 258, 303, 213),
]


def to_cm(fig, row):
    if row is None:
        return ""
    return 22 - (row - 58) / 31.25 if fig == 13 else (684 - row) / 27


def validate_pdf(path):
    import numpy as np
    import pymupdf
    from PIL import Image

    found = set()
    with pymupdf.open(path) as doc:
        for page in doc:
            for ref in page.get_images():
                if ref[2:4] != (1024, 768):
                    continue
                block = doc.extract_image(ref[0])
                im = Image.open(io.BytesIO(block["image"])).convert("RGB")
                digest = hashlib.sha256(im.tobytes()).hexdigest()
                fig = next((k for k, v in RGB_HASH.items() if v == digest), None)
                if fig is None:
                    continue
                found.add(fig)
                rgb = np.array(im)
                for _, _, x, lobe, y, low, high in PHASE if fig == 13 else AMPLITUDE:
                    color = rgb.max(axis=2) < 90 if lobe == "A" else (
                        (rgb[:, :, 0] > 205) & (rgb[:, :, 1] < 85))
                    # A ring of radius twelve source pixels. Test the full
                    # circumference with an allowance for linewidth/roundoff.
                    theta = np.linspace(0, 2 * np.pi, 120, endpoint=False)
                    sides = []
                    for radius in (11, 12, 13):
                        xp = np.rint(x + radius * np.cos(theta)).astype(int)
                        yp = np.rint(y + radius * np.sin(theta)).astype(int)
                        sides.append(color[yp, xp])
                    assert np.any(sides, axis=0).mean() > 0.75, (fig, x, y)
                    for cap in (low, high):
                        if cap is not None:
                            width = color[cap - 1:cap + 2, x - 6:x + 7].sum(axis=1)
                            assert width.max() >= 5, (fig, x, cap)
    assert found == {12, 13}, found


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--pdf", type=Path, help="EUROfusion or OSTI archived PDF")
    options = arg.parse_args()
    if options.pdf:
        validate_pdf(options.pdf)
    fields = ["figure", "phase_deg", "phase_mod_360_deg", "peak_current_A", "lobe",
              "width_cm", "lower_cm", "upper_cm", "x_px", "centre_y_px",
              "lower_y_px", "upper_y_px"]
    with (HERE / "markers.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for fig, rows in ((13, PHASE), (12, AMPLITUDE)):
            for phase, peak, x, lobe, centre, low, high in rows:
                widths = [to_cm(fig, yy) for yy in (centre, low, high)]
                writer.writerow([fig, phase, phase % 360, peak, lobe,
                                 *(round(w, 6) if w != "" else "" for w in widths),
                                 x, centre, low, high])


if __name__ == "__main__":
    main()
