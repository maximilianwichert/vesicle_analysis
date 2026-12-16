# vesicle_sizer.py

Measures the diameter of spherical vesicles (liposomes, polymersomes, hybrid vesicles) in
cryo-TEM image crops. The diameter is taken at the **bilayer midline**, which barely depends
on defocus. The tool also reports shape descriptors and summary statistics, including %PD
and PDI.

It's a single Python file that you run from the command line. It needs no GPU and no
training.

## Install

```bash
pip install -r requirements.txt     # from the repository root
```

Requires Python 3.9 or later. Check that it runs with:

```bash
python vesicle_sizer.py --version
```

## Try it on known data

The example generator makes crops whose midline diameters are known exactly, so you can
check the tool before trusting it on your own images:

```bash
cd example/vesicle_sizer
python make_example_crops.py crops
python ../../vesicle_sizer.py measure crops -o out -p 0.16 --recursive
python compare_to_truth.py crops/truth.csv out/measurements.csv
```

On those 11 crops (30–100 nm) the mean bias is **−0.002 nm** and the RMS error
**0.065 nm**.

## Prepare the images

- **One vesicle per image, roughly centred.** Crop each vesicle with a margin of about
  10–20% of its diameter. The whole membrane ring must lie inside the crop.
- **Any format.** 8- or 16-bit PNG, TIFF or JPEG crops all work. Colour images are
  converted to grey.
- **Groups come from folders.** Every subfolder path becomes a group. For example:

```
my_images/
  PLE_control/2026-03-31/*.png
  PLE_LacY/2026-03-31/*.png
  HV22-16_control/2026-07-22/*.png
```

## Workflow

### 1. Measure

```bash
python vesicle_sizer.py measure my_images -o results -p 0.16 --recursive
```

`-p` is the pixel size in nm/px. This writes:

| File | Contents |
|---|---|
| `results/measurements.csv` | One row per image: diameter, shape metrics, `include`, `note` |
| `results/review_<group>.png` | Contact sheet of each group with the traced midline drawn on every image |
| `results/contours.json` | Traced outlines in pixel coordinates |
| `results/overlays/...` | One annotated PNG per image (only with `--overlays`) |

### 2. Review (required)

Open the review sheets and look at every outline. The tool pre-fills `include = yes`
when

- the aspect ratio is ≤ 1.16,
- at least 80% of the membrane is visible, and
- the traced outline agrees with the independently detected circle to within 3% of the
  diameter (see **the shape check** below).

It can't recognise most other reasons to exclude a vesicle, so check each one yourself.
Set `include` to `no` and add a `note` for vesicles that are:

- cut off by the crop or the carbon edge, or mostly hidden behind carbon;
- elongated, faceted, multilobed or tubular;
- traced on the wrong membrane. For a multilamellar vesicle, decide which membrane
  you want to measure, usually the outermost.

### 3. Fix wrong traces with size hints (optional)

If an outline sits on the wrong membrane or on a neighbouring feature, give that image a
diameter range and measure again:

```csv
group,image,dmin_nm,dmax_nm
PLE_control/2026-03-31,5_vesicle 7.png,44,56
HV22-16_LacY/2026-07-22,2_v3.png,18,30
```

```bash
python vesicle_sizer.py measure my_images -o results -p 0.16 -r --hints hints.csv
```

Re-measuring overwrites `measurements.csv`, so make your `include`/`note` edits after the
final run, or copy them over. Report how many vesicles needed hints.

### 4. Summarise and plot

```bash
python vesicle_sizer.py summarize results/measurements.csv -o results/summary.csv
python vesicle_sizer.py summarize results/measurements.csv --group-by level1   # pool sub-folders
python vesicle_sizer.py plot results/measurements.csv -o results/boxplot.png --group-by level1
```

`summarize` reports per group:

- n, median, IQR, mean, SD, min and max;
- %PD (= SD/mean × 100) and PDI (= (SD/mean)²);
- two-sided Mann–Whitney U tests between groups, and Kruskal–Wallis when there are more
  than two groups.

`--group-by` takes:

- `group`: the full subfolder path (default);
- `levelN`: the first N folder levels, e.g. `level1` pools the dates;
- `all`: every included vesicle in one group.

## How it works

1. **Masking.** Carbon-film edges, which show a bright Fresnel fringe, and large dense
   particles are masked out, so they are never taken for membrane.
2. **Centre and radius.** The image is downsampled to 0.4 nm/px and smoothed (σ = 0.8 nm).
   For a grid of candidate centres, the tool averages the intensity around each centre at
   every radius. It then scores each radius for a bilayer: two dark leaflet bands 4.6–7.2
   nm apart, compared with the background 4 nm inside and outside. The score is weighted by
   √radius, and at least 80% of the ring must lie inside the image and outside masked areas.
3. **Outline.** Around the best circle, the membrane midline is traced at full resolution
   by dynamic programming. The trace stays in a band of ±(6% of the radius + 2 nm) and is
   then smoothed. The score along the trace is **soft-saturated** rather than hard-clipped,
   so that it stays strictly monotonic — see **the trace score** below.
4. **Diameter.** The diameter is that of a circle with the same area as the traced
   outline. The shape is described by the aspect ratio of a fitted ellipse, circularity
   and solidity.

All lengths are set in nm (see `Params` in the script) and converted to pixels with the
given pixel size, so the method works at other magnifications too. It was developed at
0.16 nm/px and −2 µm defocus.

### The trace score

The membrane score used by the dynamic programming is bounded, so that one very dark
artifact cannot dominate the trace. It is bounded with `3·tanh(B/3)` rather than a hard
clip at ±3.

This matters more than it looks. A hard clip makes the score **flat-topped in radius**
wherever the membrane is strong: on a typical 80 nm vesicle about a fifth of the score
samples saturate, the maximum is then attained at nine different radii spanning 2.6 nm of
diameter, and the search resolves that tie to the smallest of them. Every diameter came
out roughly a nanometre short, and by more for higher-contrast membranes — so the bias
differed between conditions rather than cancelling in a comparison. On the example crops
this was a mean bias of −1.13 nm and an RMS error of 1.17 nm; with the soft saturation,
−0.002 nm and 0.065 nm. `tests/test_vesicle_sizer.py` fails if a hard clip is
reintroduced.

### The shape check

The trace cannot follow an elongated vesicle. The dynamic programming charges 0.3 per
pixel of radius change between neighbouring angles, which for an ellipse costs far more
than the membrane score can repay, so the outline stays near-circular. Two things follow,
and the second is the dangerous one:

- the **reported aspect ratio is pulled back towards 1.0** however elongated the vesicle
  really is — a vesicle generated at an aspect ratio of 2.5 is reported as 1.14;
- so the aspect-ratio criterion does not catch these, and such a vesicle would be
  **included silently**, with a diameter wrong by up to 20 nm.

The guard is a self-consistency check: the traced outline is compared with the circle
found independently in step 2. On genuinely circular vesicles the two agree to about 0.2%
of the diameter; when the trace could not follow the membrane they diverge. A vesicle is
pre-set to `include = no` when they disagree by more than `--max-circle-offset` (default
3% of the diameter, but never less than 2.5 search-grid steps, so that small vesicles are
not flagged for quantisation alone). Across synthetic crops of 25–120 nm, three noise
levels and with or without a carbon edge, this flagged 0 of 36 circular vesicles and 5 of
5 elongated ones at aspect ratio ≥ 1.2.

The check does not make elongated vesicles measurable — it makes them visible. Measuring
them properly needs a different trace cost (penalising curvature rather than radius
change, or re-tracing around a fitted ellipse).

## Limitations

- **Diameter, not radius.** All sizes are diameters.
- **Spherical vesicles only.** Above an aspect ratio of about 1.1 the pipeline settles on
  a circle near the minor axis and underestimates the diameter by a few percent. The
  shape check catches aspect ratios of about 1.2 and above; mild elongation below that is
  not caught, so still exclude visibly oblong vesicles by eye.
- **Number-weighted dispersity.** %PD and PDI are based on vesicle counts, so they are not
  directly comparable with DLS values, which are intensity-weighted.
- **Selection bias.** Results describe the spherical vesicles you chose to crop and
  include, not the whole sample. Excluding cut-off vesicles tends to under-count large
  ones.
- **Small, low-contrast vesicles.** Below about 30 nm diameter they may need size hints.
- **Bilayer contrast.** The search assumes a membrane that shows two dark leaflets.
  Membranes much thinner than 4.6 nm or thicker than 7.2 nm between leaflets need
  `leaflet_sep` changed in `Params`.
- **No multiple-comparison correction.** `summarize` prints every pairwise Mann–Whitney
  p value uncorrected. With more than two groups, correct them yourself (Holm, say)
  before quoting them.

## Validation

`tests/test_vesicle_sizer.py` contains 25 tests, run with `python -m pytest -q` from the
repository root. They check recovery of known diameters from 30 to 100 nm, the absence of
systematic bias across that range, detection of the circle and the leaflet separation,
invariance to pixel size, the shape descriptors against analytic circles and ellipses,
carbon masking, size hints, the dispersity formulas, grouping and exclusion logic, and the
command line including a failed image mid-run.

## Citing / methods text

> Vesicle diameters were determined from manually cropped cryo-TEM images (one vesicle per
> image) with a custom Python script (vesicle_sizer v1.1; NumPy, SciPy, OpenCV). Carbon-film
> edges and dense particles were masked. The vesicle centre and membrane-midline radius
> were found by scoring the azimuthally averaged radial intensity profile for two leaflet
> bands (4.6–7.2 nm apart) against the background 4 nm inside and outside the membrane.
> The midline was then traced by dynamic programming. The diameter was taken as the
> equivalent-circle diameter of the traced midline. Only spherical vesicles with a fully
> visible membrane (aspect ratio ≤ 1.16, traced outline agreeing with the detected circle
> to within 3% of the diameter) were included, as judged by visual inspection of every
> trace.
