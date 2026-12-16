# membrane_thickness.py


Measure membrane thickness from cryo-EM/TEM grey-value line profiles.

Draw lines across a membrane in FIJI, export the profiles, and this tool
returns the trough-to-trough (head-group to head-group) thickness per
profile, per vesicle and per group, with quality control, variance
components and a diagnostic figure.

It was written for hybrid lipid/block-copolymer vesicles imaged at
0.16 nm/px, but nothing in it is specific to that system: pixel size, band
search windows and QC thresholds are all command-line options.

---

## What it measures, and what it does not

In a defocused TEM image a membrane appears as **two dark bands separated by
a lighter core**. The dark bands are the hydrophilic interface regions, the
light core is the hydrophobic interior.

This tool reports the **distance between the two band minima**. That is the
head-group-to-head-group distance, directly comparable with the peak-to-peak
distance from cryo-ET and the head-group spacing from SAXS.

It is **not** the full width at half maximum of a single dark band. FWHM
measures how wide one interface region appears, which depends strongly on
defocus and on the contrast transfer function; trough-to-trough is far less
sensitive to both. The two differ by more than a nanometre on typical data,
so the distinction matters when comparing with the literature — check which
one a published value refers to before comparing.

Absolute thickness from any TEM measurement carries a systematic
uncertainty from the pixel-size calibration. Differences between conditions
measured in the same session are much more reliable than absolute values.
If you need confidence in the absolute number, measure a well-characterised
reference membrane in the same session.

---

## Install

Python 3.9 or newer.

```bash
git clone https://github.com/maximilianwichert/vesicle_analysis.git
cd vesicle_analysis
pip install -r requirements.txt
```

Dependencies: numpy, pandas, scipy, matplotlib (matplotlib only for
`--diagnose`).

---

## Quick start

Try it on the synthetic dataset, which has a known thickness of 5.60 nm:

```bash
cd example/membrane_thickness
python make_example_data.py
python ../../membrane_thickness.py example_profiles.csv --diagnose --out out/
```

On your own data:

```bash
python membrane_thickness.py control.csv treated.csv \
    --compare treated control --diagnose --out results/
```

**Always run `--diagnose` the first time on a new membrane system.** It
writes `class_averages.png`: the class-averaged profile with the band search
windows shaded. If the two dark bands do not fall inside the shaded regions,
every number the tool prints is meaningless. Widen the windows with
`--search-max` and re-run.

---

## Input format

An ImageJ multi-plot CSV export: a Distance column, then one column per line
profile.

```
Distance [nm],1-1,1-2,1-3,2-1,2-2,2-3
0,131,128,126,130,129,133
0.16,129,127,124,128,130,131
...
```

Column labels are read as `<vesicle>-<line>`, so `7-2` is the second line on
vesicle 7. Lines are averaged within a vesicle, and **vesicles are the unit
of analysis** — profiles from one vesicle are not independent observations
of the membrane. Labels in another format are handled with
`--column-pattern`; a label that matches nothing becomes its own vesicle, so
a file with one profile per object works unchanged.

The pixel size is taken from the step of the Distance column. Override it
with `--pixel-size` if the export is uncalibrated.

Two things the parser handles on its own, both common in real exports:

- **Ragged columns.** Profiles of different lengths are padded with blanks.
  The x axis is rebuilt from the sample index rather than read from the
  Distance column, which does not always span every profile.
- **Stray distance axes.** When profiles of unequal length are exported
  together, ImageJ sometimes inserts a *second* Distance column part-way
  through the table. Such a column is strictly increasing in equal steps,
  which a grey-value profile never is, so it is detected and excluded, with
  a note. `--keep-columns` overrides this if you ever need it.

### Getting the profiles out of FIJI

Draw a straight line from outside the vesicle, across the membrane, into
the lumen. Use a **line width of 20–40 px** (`Edit > Options > Line Width`)
so the signal is averaged along the membrane; this is what makes the bands
visible above the noise. Then `Analyze > Plot Profile` (Ctrl+K), `Live` for
several lines, and `Data > Save Data` to CSV.

For multilamellar vesicles, measure the outermost membrane only.

`imagej/radial_membrane_profiles.ijm` automates this: fit an oval to the
outer membrane, run the macro, and it draws N evenly spaced radial lines and
writes both `<ID>_profiles.csv` in the format above and `<ID>_geometry.csv`
with the fitted ellipse parameters. Evenly spaced lines are placed without
reference to how the membrane looks at that point, which removes the
selection bias in choosing where to measure by hand — in our own data, an
apparent difference in within-vesicle variability between two conditions
disappeared entirely when lines were placed this way.

---

## How it works

1. **Parse** the CSV, rebuilding the x axis from the sample index.
2. **Resample** every profile onto a common grid centred on the drawn line.
   The grid is shared by all inputs in a run: detrending fits a line across
   the whole grid, so a per-file grid would detrend groups differently and
   could make them differ for that reason alone.
3. **Detrend** each profile by subtracting a straight line fitted across it.
   The two ends are not equivalent — external ice on one side, lumen on the
   other — and ice thickness varies along the line, so a constant background
   would bias the band positions.
4. **Align** by iterative cross-correlation against a running class average.
   Aligning each profile on its own darkest pixel does not work: at these
   sampling rates the per-pixel SNR is below 1, so the deepest point is
   usually noise, and the class average develops a spurious spike whose
   width equals the smoothing window. Cross-correlation uses the whole band
   shape instead.
5. **Measure**: smooth with a Savitzky–Golay filter, find the deepest
   interior local minimum in a search window either side of centre, refine
   each to sub-pixel by parabolic interpolation, and take the separation.
6. **Aggregate**: average lines within a vesicle, then vesicles within a
   group.

### Quality control

A profile is rejected if

- no interior local minimum exists in one of the search windows;
- the minimum sits on the edge of its window (the window, not the data,
  would be setting the answer);
- the band is shallower than `--min-depth` grey units below the local
  shoulder;
- the separation falls outside `--sep-min` to `--sep-max`.

The QC table reports how many profiles were rejected and why. It also
reports `shift_sd_nm`, the spread of alignment shifts: if this exceeds about
2 nm the lines were probably not consistently centred on the membrane, and a
warning is printed.

### Variance components

The tool reports, per group, the between-vesicle SD, the within-vesicle SD
and the intraclass correlation, from a one-way random-effects model. This
answers a practical question: **a low ICC means most scatter is between
lines on one vesicle, so more lines per vesicle buy more precision than more
vesicles; a high ICC means the reverse.**

The between-vesicle component is the variance of the *vesicle means* minus
the sampling variance those means carry (σ²within/k) — not the variance of
all individual profiles, which already contains the full within-vesicle
variance and inflates the ICC substantially.

---

## Options

| option | meaning |
|---|---|
| `--out DIR` | output directory |
| `--group NAME` | group name per input, in order (default: file name) |
| `--pixel-size NM` | nm per sample; default read from the Distance column |
| `--search-min/-max NM` | where a dark band may lie, from the centre (default 0.5–6.0) |
| `--sep-min/-max NM` | plausible thickness range (default 1.5–12.0) |
| `--min-depth GREY` | least band depth below the local shoulder (default 5.0) |
| `--shoulder-width NM` | width of the brightness reference band outside the search window (default 4.0) |
| `--half-width NM` | grid half-width; default `search-max + shoulder-width + 4` |
| `--smooth N` | Savitzky–Golay window in samples, odd (default 11) |
| `--max-shift NM` | alignment search limit (default 5.0) |
| `--align-iter N` | class-average refinement rounds (default 5) |
| `--column-pattern RE` | regex with named groups `vesicle` and `line` |
| `--drop-columns A,B` | columns to ignore |
| `--keep-columns A,B` | columns to treat as profiles despite looking like an axis |
| `--compare A B` | Welch *t*-test and Mann–Whitney *U* between two groups |
| `--sensitivity` | repeat with several smoothing windows, report the spread |
| `--diagnose` | write the class-average and per-vesicle figures |

### Adapting to a thicker membrane

The defaults suit roughly 3–8 nm membranes. A 15–20 nm block-copolymer
membrane needs wider windows, and lines long enough to reach past them:

```bash
python membrane_thickness.py polymersomes.csv \
    --search-max 14 --sep-max 25 --diagnose
```

The grid widens automatically to match. If your profiles are too short to
reach the shoulder band, the tool says so and stops rather than returning a
number it cannot support.

---

## Output

| file | contents |
|---|---|
| `thickness_per_profile.csv` | one row per measured line |
| `thickness_per_vesicle.csv` | one row per vesicle, lines averaged |
| `thickness_summary.csv` | per group: n, mean, SD, SEM |
| `variance_components.csv` | between/within SD and ICC per group |
| `comparison.csv` | with `--compare` |
| `smoothing_sensitivity.csv` | with `--sensitivity` |
| `class_averages.png`, `thickness_per_vesicle.png` | with `--diagnose` |

---

## Reporting a measurement

State the definition (trough-to-trough), the pixel size and how it was
calibrated, the defocus, the line width, the number of lines per vesicle,
how line positions were chosen, the QC rejection rate, and *n* as the number
of **vesicles**. Quote the smoothing sensitivity from `--sensitivity` as a
systematic uncertainty: group means typically move by under 0.1 nm across
reasonable windows, but the bright core between the bands pushes the troughs
slightly apart as the window widens, and at very wide windows this reaches
0.15 nm.

Preparation-to-preparation variation can exceed the effect you are looking
for. In our own data, nominally identical preparations of the same membrane
imaged in different sessions differed by up to 1.4 nm — far more than the
difference we were testing for. **Compare conditions within a preparation,
and do not pool preparations for hypothesis testing** unless you have shown
they agree.

---

## Validation

`tests/test_membrane_thickness.py` contains 24 tests, run with `python -m pytest -q`. They check
recovery of a known thickness from synthetic profiles (within three standard
errors), tracking across 3.5–8.0 nm, alignment, parser behaviour including
the stray-axis case, handling of profiles shorter than the grid, recovery of
a simulated between/within variance split, and the command-line interface
including its error paths.

---
