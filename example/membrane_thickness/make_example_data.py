#!/usr/bin/env python3
"""Generate a synthetic profile set with a known membrane thickness.

The output imitates an ImageJ multi-plot export: a Distance column followed
by one column per line profile, labelled "<vesicle>-<line>".

Each profile is two Gaussian dark bands a known distance apart, on a sloping
background, with a brighter core between them, Fresnel-like overshoot just
outside, and noise. Vesicle-to-vesicle and line-to-line variation are drawn
separately so that the variance components the tool reports can be checked
against the values used here.

Run:
    python make_example_data.py
    python ../membrane_thickness.py example_profiles.csv --diagnose
"""

import numpy as np
import pandas as pd

# Ground truth. membrane_thickness.py should recover TRUE_THICKNESS_NM as the
# mean trough-to-trough separation, to within about 0.1 nm.
TRUE_THICKNESS_NM = 5.60
SD_BETWEEN_VESICLES_NM = 0.45     # vesicle-to-vesicle spread
SD_WITHIN_VESICLE_NM = 0.30       # line-to-line spread within one vesicle

PX_NM = 0.16
N_SAMPLES = 175                   # 28.0 nm per profile
N_VESICLES = 40
N_LINES = 3
BAND_SIGMA_NM = 0.55              # half-width of each dark band
BAND_DEPTH = 42.0                 # grey units
NOISE = 7.0
SEED = 20260216


def profile(thickness_nm, rng):
    """One line profile across a membrane of the given thickness."""
    x = (np.arange(N_SAMPLES) - (N_SAMPLES - 1) / 2) * PX_NM
    centre = rng.normal(0, 0.8)             # the line is not perfectly centred
    h = thickness_nm / 2.0
    y = np.zeros_like(x)
    for side in (-1, 1):
        y -= BAND_DEPTH * np.exp(-0.5 * ((x - centre - side * h) / BAND_SIGMA_NM) ** 2)
    # brighter hydrophobic core, and Fresnel-like overshoot outside the bands
    y += 0.30 * BAND_DEPTH * np.exp(-0.5 * ((x - centre) / (h * 0.75)) ** 2)
    for side in (-1, 1):
        y += 0.22 * BAND_DEPTH * np.exp(
            -0.5 * ((x - centre - side * (h + 1.9)) / 0.9) ** 2)
    # sloping background: ice on one side, lumen on the other
    y += rng.normal(0, 6.0) + rng.normal(0, 0.45) * x
    y += rng.normal(0, NOISE, N_SAMPLES)
    return y + 128.0                        # 8-bit-like grey levels


def main():
    rng = np.random.default_rng(SEED)
    x = np.arange(N_SAMPLES) * PX_NM
    cols = {"Distance [nm]": x}
    for v in range(1, N_VESICLES + 1):
        t_vesicle = rng.normal(TRUE_THICKNESS_NM, SD_BETWEEN_VESICLES_NM)
        for line in range(1, N_LINES + 1):
            t = rng.normal(t_vesicle, SD_WITHIN_VESICLE_NM)
            cols[f"{v}-{line}"] = profile(t, rng)
    pd.DataFrame(cols).to_csv("example_profiles.csv", index=False)
    print(f"wrote example_profiles.csv: {N_VESICLES} vesicles x {N_LINES} lines")
    print(f"  true thickness          {TRUE_THICKNESS_NM:.2f} nm")
    print(f"  true SD between vesicles {SD_BETWEEN_VESICLES_NM:.2f} nm")
    print(f"  true SD within vesicle   {SD_WITHIN_VESICLE_NM:.2f} nm")


if __name__ == "__main__":
    main()
