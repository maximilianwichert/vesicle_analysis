"""Tests for vesicle_sizer.py.

Run from the repository root:

    python -m pytest -q
"""

import csv
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "example", "vesicle_sizer"))

import vesicle_sizer as vs                                        # noqa: E402
import make_example_crops as mec                                  # noqa: E402

PX = 0.16


def write_crop(path, diameter, **kw):
    kw.setdefault("px", PX)
    Image.fromarray(mec.crop(diameter, **kw)).save(path)
    return str(path)


# --- the measurement itself -------------------------------------------------

@pytest.mark.parametrize("diameter", [30.0, 50.0, 80.0])
def test_recovers_known_diameter(tmp_path, diameter):
    p = write_crop(tmp_path / "v.png", diameter, seed=int(diameter))
    r = vs.measure_image(p, vs.Params(pixel_size=PX))
    assert abs(r["diameter_nm"] - diameter) < 0.5


def test_no_systematic_bias_across_sizes(tmp_path):
    """Regression test.

    A hard clip on the trace score made it flat-topped in radius wherever the
    membrane was strong; the search then resolved the tie to the smallest
    radius in the plateau and every diameter came out roughly a nanometre
    short, by more for higher-contrast membranes. The score is soft-saturated
    instead, so this test fails if a hard clip is ever reintroduced.
    """
    errs = []
    for i, d in enumerate([30.0, 45.0, 60.0, 80.0, 100.0]):
        p = write_crop(tmp_path / f"v{i}.png", d, seed=100 + i)
        r = vs.measure_image(p, vs.Params(pixel_size=PX))
        errs.append(r["diameter_nm"] - d)
    errs = np.array(errs)
    assert abs(errs.mean()) < 0.25, f"systematic bias {errs.mean():+.2f} nm"
    assert np.sqrt((errs ** 2).mean()) < 0.35


def test_trace_score_is_monotonic_in_the_raw_score():
    """The saturation used on the trace score must not create ties."""
    raw = np.linspace(-12, 12, 400)
    sat = 3.0 * np.tanh(raw / 3.0)
    assert np.all(np.diff(sat) > 0)                 # strictly increasing
    assert abs(sat).max() <= 3.0 + 1e-9             # still bounded


def test_detects_circle_and_leaflet_separation(tmp_path):
    p = write_crop(tmp_path / "v.png", 60.0, sep=5.6, seed=9)
    a = vs.load_gray(p)
    P = vs.Params(pixel_size=PX)
    cy, cx, R, sep, score = vs.detect_circle(a, vs.valid_mask(a, P), P)
    assert abs(2 * R * PX - 60.0) < 1.0
    assert abs(sep - 5.6) < 0.9                      # within the search grid
    assert np.isfinite(score)


def test_pixel_size_scaling(tmp_path):
    """The same vesicle at a different calibration must measure the same."""
    out = []
    for px in (0.16, 0.32):
        p = write_crop(tmp_path / f"v{px}.png", 60.0, px=px, seed=4)
        r = vs.measure_image(p, vs.Params(pixel_size=px))
        out.append(r["diameter_nm"])
    assert abs(out[0] - 60.0) < 0.8 and abs(out[1] - 60.0) < 1.5


# --- shape descriptors ------------------------------------------------------

def test_shape_metrics_on_a_circle():
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    R = 100.0
    s = vs.shape_metrics(R * np.cos(th) + 500, R * np.sin(th) + 500)
    assert s["d_eq"] == pytest.approx(2 * R, rel=1e-3)
    assert s["major"] / s["minor"] == pytest.approx(1.0, abs=0.02)
    assert s["circularity"] == pytest.approx(1.0, abs=0.01)
    assert s["solidity"] == pytest.approx(1.0, abs=0.01)


def test_shape_metrics_on_an_ellipse():
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    a, b = 120.0, 80.0
    s = vs.shape_metrics(a * np.cos(th) + 500, b * np.sin(th) + 500)
    assert s["major"] / s["minor"] == pytest.approx(a / b, abs=0.05)
    assert s["d_eq"] == pytest.approx(2 * np.sqrt(a * b), rel=5e-3)
    assert s["circularity"] < 1.0


@pytest.mark.parametrize("aspect", [1.3, 1.6, 2.2])
def test_elongated_vesicle_is_caught_by_the_shape_check(tmp_path, aspect):
    """An elongated vesicle must not pass as spherical.

    The trace cannot follow an ellipse -- the smoothness penalty costs more
    than the membrane score repays -- so it stays near-circular and the
    REPORTED aspect ratio comes back close to 1.0 however elongated the
    vesicle really is. The aspect-ratio test alone therefore does not catch
    these. What does catch them is that the traced outline then disagrees
    with the independently detected circle.
    """
    P = vs.Params(pixel_size=PX)
    p = write_crop(tmp_path / "v.png", 60.0, aspect=aspect, seed=11)
    r = vs.measure_image(p, P)
    limit = vs.circle_offset_limit(r["diameter_nm"], P, 0.03)
    assert r["circle_offset_nm"] > limit


def test_round_vesicles_pass_the_shape_check(tmp_path):
    """The shape check must not fire on genuinely circular vesicles."""
    P = vs.Params(pixel_size=PX)
    for i, d in enumerate([25.0, 40.0, 60.0, 100.0]):
        p = write_crop(tmp_path / f"v{i}.png", d, seed=400 + i)
        r = vs.measure_image(p, P)
        limit = vs.circle_offset_limit(r["diameter_nm"], P, 0.03)
        assert r["circle_offset_nm"] <= limit, f"d={d} wrongly flagged"


# --- masking ----------------------------------------------------------------

def test_carbon_edge_is_masked(tmp_path):
    p = write_crop(tmp_path / "v.png", 50.0, carbon=True, seed=12)
    a = vs.load_gray(p)
    valid = vs.valid_mask(a, vs.Params(pixel_size=PX))
    left = valid[:, : int(valid.shape[1] * 0.10)]
    assert left.mean() < 0.5, "the carbon edge was not masked"
    assert valid.mean() > 0.5, "masking removed most of the image"


def test_masking_can_be_switched_off(tmp_path):
    p = write_crop(tmp_path / "v.png", 50.0, carbon=True, seed=13)
    a = vs.load_gray(p)
    assert vs.valid_mask(a, vs.Params(pixel_size=PX, mask_carbon=False)).all()


def test_carbon_edge_does_not_break_the_measurement(tmp_path):
    p = write_crop(tmp_path / "v.png", 55.0, carbon=True, seed=14)
    r = vs.measure_image(p, vs.Params(pixel_size=PX))
    assert abs(r["diameter_nm"] - 55.0) < 1.0


# --- size hints -------------------------------------------------------------

def test_size_hint_restricts_the_search(tmp_path):
    p = write_crop(tmp_path / "v.png", 60.0, seed=15)
    r = vs.measure_image(p, vs.Params(pixel_size=PX), dmin=50.0, dmax=70.0)
    assert abs(r["diameter_nm"] - 60.0) < 1.0


def test_hints_file_is_parsed(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("group,image,dmin_nm,dmax_nm\nA/B,x.png,44,56\n,y.png,,30\n")
    h = vs._read_hints(str(p))
    assert h[("A/B", "x.png")] == (44.0, 56.0)
    assert h[(".", "y.png")] == (None, 30.0)


# --- statistics -------------------------------------------------------------

def test_describe_dispersity_formulas():
    d = np.array([40.0, 50.0, 60.0])
    s = vs.describe(d)
    sd = d.std(ddof=1)
    assert s["n"] == 3
    assert s["mean_nm"] == pytest.approx(50.0)
    assert s["median_nm"] == pytest.approx(50.0)
    assert s["pd_percent"] == pytest.approx(100 * sd / 50.0)
    assert s["pdi"] == pytest.approx((sd / 50.0) ** 2)


def _measurements_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=vs.CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_excluded_vesicles_are_dropped(tmp_path):
    p = tmp_path / "m.csv"
    _measurements_csv(p, [
        dict(group="a/1", image="1.png", include="yes", diameter_nm=50),
        dict(group="a/1", image="2.png", include="no", diameter_nm=999),
        dict(group="a/1", image="3.png", include="yes", diameter_nm=60),
    ])
    g = vs._load_included(str(p), "group")
    assert sorted(g["a/1"]) == [50.0, 60.0]


def test_group_by_levels_and_all(tmp_path):
    p = tmp_path / "m.csv"
    _measurements_csv(p, [
        dict(group="cond1/date1", image="1.png", include="yes", diameter_nm=50),
        dict(group="cond1/date2", image="2.png", include="yes", diameter_nm=52),
        dict(group="cond2/date1", image="3.png", include="yes", diameter_nm=70),
    ])
    assert set(vs._load_included(str(p), "group")) == {
        "cond1/date1", "cond1/date2", "cond2/date1"}
    lvl = vs._load_included(str(p), "level1")
    assert set(lvl) == {"cond1", "cond2"} and len(lvl["cond1"]) == 2
    assert len(vs._load_included(str(p), "all")["all"]) == 3


def test_rows_without_a_diameter_are_dropped(tmp_path):
    p = tmp_path / "m.csv"
    _measurements_csv(p, [
        dict(group="a", image="1.png", include="yes", diameter_nm=50),
        dict(group="a", image="2.png", include="yes", note="failed"),
    ])
    assert len(vs._load_included(str(p), "group")["a"]) == 1


# --- command line -----------------------------------------------------------

def run_cli(args):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "vesicle_sizer.py")] + args,
        capture_output=True, text=True)


def test_cli_measure_summarize_plot(tmp_path):
    imgs = tmp_path / "imgs" / "groupA"
    imgs.mkdir(parents=True)
    for i, d in enumerate([40.0, 50.0, 60.0]):
        write_crop(imgs / f"{i}.png", d, seed=200 + i)
    out = tmp_path / "out"
    r = run_cli(["measure", str(tmp_path / "imgs"), "-o", str(out),
                 "-p", str(PX), "--recursive", "-j", "1"])
    assert r.returncode == 0, r.stderr
    assert (out / "measurements.csv").exists()
    assert (out / "contours.json").exists()
    assert (out / "review_groupA.png").exists()

    rows = list(csv.DictReader(open(out / "measurements.csv")))
    assert len(rows) == 3
    assert all(row["include"] == "yes" for row in rows)
    ds = sorted(float(row["diameter_nm"]) for row in rows)
    for got, want in zip(ds, [40.0, 50.0, 60.0]):
        assert abs(got - want) < 0.6

    s = run_cli(["summarize", str(out / "measurements.csv"),
                 "-o", str(out / "summary.csv")])
    assert s.returncode == 0, s.stderr
    summary = list(csv.DictReader(open(out / "summary.csv")))[0]
    assert int(summary["n"]) == 3

    pl = run_cli(["plot", str(out / "measurements.csv"),
                  "-o", str(out / "box.png")])
    assert pl.returncode == 0, pl.stderr
    assert (out / "box.png").exists()


def test_cli_reports_no_images(tmp_path):
    (tmp_path / "empty").mkdir()
    r = run_cli(["measure", str(tmp_path / "empty"), "-o",
                 str(tmp_path / "o"), "-p", str(PX)])
    assert r.returncode != 0 and "no images found" in r.stderr


def test_cli_failed_image_does_not_stop_the_run(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    write_crop(imgs / "good.png", 50.0, seed=301)
    Image.fromarray(
        np.full((60, 60), 128, np.uint8)).save(imgs / "blank.png")
    out = tmp_path / "out"
    r = run_cli(["measure", str(imgs), "-o", str(out), "-p", str(PX), "-j", "1"])
    assert r.returncode == 0, r.stderr
    rows = {row["image"]: row for row in
            csv.DictReader(open(out / "measurements.csv"))}
    assert rows["good.png"]["include"] == "yes"
    assert rows["blank.png"]["include"] == "no"
