# vesicle_analysis

Analysis tools for cryo-EM/TEM images of vesicles — liposomes, polymersomes and
hybrid vesicles.

| tool | measures | documentation |
|---|---|---|
| `membrane_thickness.py` | trough-to-trough membrane thickness from line profiles | [docs/membrane_thickness.md](docs/membrane_thickness.md) |
| `vesicle_sizer.py` | vesicle diameter at the bilayer midline, from image crops | [docs/vesicle_sizer.md](docs/vesicle_sizer.md) |

Each is a standalone script run from the command line. There is no installation
step beyond the dependencies, no GPU and nothing to train.

The two measure different things on the same images and are meant to be used
together: `vesicle_sizer.py` gives how big a vesicle is, `membrane_thickness.py`
how thick its membrane is.

---

## Install

```bash
git clone https://github.com/maximilianwichert/vesicle_analysis.git
cd vesicle_analysis
pip install -r requirements.txt
```

Python 3.9 or newer.

## Check it works

Both tools come with generators that produce synthetic data of known ground
truth, so you can see what the tools recover before trusting them on real
images.

```bash
# membrane thickness: synthetic profiles of a 5.60 nm membrane
cd example/membrane_thickness
python make_example_data.py
python ../../membrane_thickness.py example_profiles.csv --diagnose --out out/

# vesicle size: synthetic crops of 30-100 nm vesicles
cd ../vesicle_sizer
python make_example_crops.py crops
python ../../vesicle_sizer.py measure crops -o out -p 0.16 --recursive
python compare_to_truth.py crops/truth.csv out/measurements.csv
```

The generated crops are a few megabytes and are not committed; recreate them
with the script above.

## Tests

```bash
python -m pytest -q
```

49 tests covering both tools: recovery of known values, the parsers, masking,
the statistics and the command-line interfaces.

---

## Conventions shared by both tools

**Pixel size.** Both take nm per pixel and convert all internal lengths from
nanometres, so both work at any magnification. Absolute lengths from TEM carry a
systematic uncertainty from this calibration; **differences between conditions
measured in the same session are far more reliable than absolute values.**

**Where a length is measured from.** These are different boundaries, and mixing
them silently is an error of about a membrane thickness:

- `vesicle_sizer.py` reports **diameter** at the **bilayer midline** — the
  centre of the membrane, halfway between the two dark leaflet bands.
- `membrane_thickness.py` reports the **trough-to-trough** distance — from the
  centre of one dark band to the centre of the other.
- The ImageJ macro in `imagej/` reports `radius_nm` of the fitted **outer**
  membrane ellipse.

So a vesicle's outer diameter is roughly the midline diameter plus one membrane
thickness.

**Vesicles are the unit of analysis**, not profiles or lines. Several
measurements on one vesicle are not independent observations of the membrane.

**Shape matters.** Both tools assume near-spherical vesicles and both degrade on
elongated ones, in ways that are documented in each tool's page. If a meaningful
fraction of your vesicles are oblong, report the aspect-ratio distribution
alongside any size or thickness, rather than a single number.

---

## Reporting

State the pixel size and how it was calibrated, the defocus, how objects were
selected, the exclusion criteria and how many objects they removed, and *n* as
the number of **vesicles**.

Preparation-to-preparation variation can exceed the effect being measured. In
our own data, nominally identical preparations of the same membrane imaged in
different sessions differed in thickness by up to 1.4 nm — more than the
difference being tested for. Compare conditions within a preparation, and do not
pool preparations for hypothesis testing unless you have shown they agree.

## Citing

If this is useful in published work, please cite the repository. See
`CITATION.cff`.

## Licence

MIT. See `LICENSE`.
