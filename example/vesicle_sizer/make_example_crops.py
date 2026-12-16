#!/usr/bin/env python3
"""Synthetic cryo-TEM vesicle crops with known midline diameters.

Each crop holds one vesicle whose membrane-midline diameter is known exactly,
so vesicle_sizer.py can be checked against ground truth:

    python make_example_crops.py crops
    python ../../vesicle_sizer.py measure crops -o out -p 0.16 --recursive
    python compare_to_truth.py crops/truth.csv out/measurements.csv

The membrane is modelled as two dark leaflet bands separated by LEAFLET_SEP,
with a brighter core between them, a Fresnel-like fringe just outside each
leaflet, a lumen/ice gradient and Gaussian noise. Optionally a bright carbon
film edge is added along one side.
"""
import os, sys
import numpy as np
from PIL import Image

PX = 0.16
LEAFLET_SEP = 5.6      # nm between the two dark leaflet bands
BAND_SIGMA = 0.55      # nm
DEPTH = 55.0
NOISE = 9.0


def crop(diameter_nm, px=PX, margin=0.18, noise=NOISE, sep=LEAFLET_SEP,
         aspect=1.0, seed=0, carbon=False):
    """One vesicle, midline diameter `diameter_nm`, roughly centred."""
    rng = np.random.default_rng(seed)
    R = diameter_nm / 2 / px
    n = int(2 * R * (1 + 2 * margin))
    n += n % 2
    cy = cx = n / 2 + rng.normal(0, R * 0.04)
    yy, xx = np.indices((n, n)).astype(np.float64)
    a, b = R * aspect ** 0.5, R / aspect ** 0.5
    r = np.hypot((xx - cx) / a, (yy - cy) / b) * R        # elliptical radius in px
    img = np.zeros((n, n))
    hs = sep / 2 / px
    for side in (-1, 1):
        img -= DEPTH * np.exp(-0.5 * ((r - R - side * hs) / (BAND_SIGMA / px)) ** 2)
    img += 0.25 * DEPTH * np.exp(-0.5 * ((r - R) / (hs * 0.8)) ** 2)   # bright core
    for side in (-1, 1):                                                # Fresnel fringe
        img += 0.18 * DEPTH * np.exp(
            -0.5 * ((r - R - side * (hs + 1.9 / px)) / (0.9 / px)) ** 2)
    img += 6.0 * np.exp(-0.5 * ((r / (R * 1.6)) ** 2))                  # lumen/ice gradient
    if carbon:                                                           # bright carbon edge
        img += 40.0 * np.exp(-0.5 * ((xx - n * 0.06) / (1.5 / px)) ** 2)
        img[:, : int(n * 0.04)] -= 25.0
    img += rng.normal(0, noise, (n, n)) + 140.0
    return np.clip(img, 0, 255).astype(np.uint8)


def main(out="crops"):
    specs = []
    rng = np.random.default_rng(7)
    for i, d in enumerate([30, 40, 50, 60, 80, 100]):
        specs.append(("groupA", f"{i+1}_d{d}.png", d, 1.0, False))
    for i, d in enumerate([35, 45, 55, 70, 90]):
        specs.append(("groupB", f"{i+1}_d{d}.png", d, 1.0, False))
    truth = []
    for group, name, d, aspect, carbon in specs:
        p = os.path.join(out, group)
        os.makedirs(p, exist_ok=True)
        a = crop(d, aspect=aspect, seed=int(rng.integers(1e6)), carbon=carbon)
        Image.fromarray(a).save(os.path.join(p, name))
        truth.append((group, name, d))
    with open(os.path.join(out, "truth.csv"), "w") as fh:
        fh.write("group,image,true_diameter_nm\n")
        for g, n, d in truth:
            fh.write(f"{g},{n},{d}\n")
    print(f"wrote {len(truth)} crops under {out}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "crops")
