"""Tests for membrane_thickness.py.

Run from the repository root:

    python -m pytest -q
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import membrane_thickness as mt                                   # noqa: E402

PX = 0.16
N = 175
TRUE = 5.60


def synthetic(thickness=TRUE, n_vesicles=40, n_lines=3, sd_between=0.45,
              sd_within=0.30, noise=7.0, seed=1):
    """Profiles with two dark bands a known distance apart."""
    rng = np.random.default_rng(seed)
    x = (np.arange(N) - (N - 1) / 2) * PX
    cols = {}
    for v in range(1, n_vesicles + 1):
        tv = rng.normal(thickness, sd_between)
        for line in range(1, n_lines + 1):
            t = rng.normal(tv, sd_within)
            c = rng.normal(0, 0.8)
            h = t / 2
            y = np.zeros_like(x)
            for s in (-1, 1):
                y -= 42.0 * np.exp(-0.5 * ((x - c - s * h) / 0.55) ** 2)
            y += 0.30 * 42.0 * np.exp(-0.5 * ((x - c) / (h * 0.75)) ** 2)
            for s in (-1, 1):
                y += 0.22 * 42.0 * np.exp(-0.5 * ((x - c - s * (h + 1.9)) / 0.9) ** 2)
            y += rng.normal(0, noise, N) + 128.0
            cols[f"{v}-{line}"] = y
    return cols


# --- the measurement itself -------------------------------------------------

def test_recovers_known_thickness():
    """The mean must sit within three standard errors of the truth."""
    cols = synthetic()
    grid = mt.make_grid(14.0, PX)
    stack, _ = mt.align(cols, grid, PX)
    vals = [mt.measure_thickness(y, grid) for y in stack]
    vals = np.array([v for v in vals if v is not None])
    assert len(vals) > 100
    sem = vals.std(ddof=1) / np.sqrt(len(vals))
    assert abs(vals.mean() - TRUE) < 3 * sem + 0.05


@pytest.mark.parametrize("thickness", [3.5, 5.6, 8.0])
def test_tracks_thickness(thickness):
    """A thicker membrane must measure thicker, across the usable range."""
    cols = synthetic(thickness=thickness, n_vesicles=20, sd_between=0.2,
                     sd_within=0.2, seed=3)
    grid = mt.make_grid(14.0, PX)
    stack, _ = mt.align(cols, grid, PX)
    vals = [v for v in (mt.measure_thickness(y, grid) for y in stack)
            if v is not None]
    assert abs(np.mean(vals) - thickness) < 0.3


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_alignment_removes_imposed_offsets():
    """Profiles shifted by a known amount are brought back into register."""
    base = synthetic(n_vesicles=12, sd_between=0.01, sd_within=0.01,
                     noise=3.0, seed=4)
    grid = mt.make_grid(14.0, PX)
    stack, shifts = mt.align(base, grid, PX)
    # after alignment the class average must have deeper bands than the
    # unaligned average, because the bands no longer smear across each other
    raw = np.nanmean([mt.detrend(mt.to_grid(v, grid, PX), grid)
                      for v in base.values()], axis=0)
    assert np.nanmin(np.nanmean(stack, axis=0)) < np.nanmin(raw) + 1e-9
    assert np.all(np.abs(shifts) <= mt.DEF_MAXSHIFT_NM + 1e-6)


def test_subpixel_refinement_is_clamped():
    """A flat minimum must not produce an unbounded correction."""
    grid = mt.make_grid(14.0, PX)
    y = np.zeros_like(grid)
    y[np.argmin(np.abs(grid + 2.8))] = -50.0
    y[np.argmin(np.abs(grid - 2.8))] = -50.0
    pos, _ = mt.find_trough(y, grid, 0.5, 6.0)
    assert pos is None or abs(pos - 2.8) < 1.0


# --- parsing ----------------------------------------------------------------

def test_detects_stray_distance_axis():
    assert mt.looks_like_distance_axis(np.arange(0, 20, 0.16))
    assert not mt.looks_like_distance_axis(
        np.random.default_rng(0).normal(128, 8, 150))


def test_pixel_size_read_from_axis(tmp_path):
    cols = {"Distance [nm]": np.arange(N) * PX}
    cols.update(synthetic(n_vesicles=4))
    p = tmp_path / "p.csv"
    pd.DataFrame(cols).to_csv(p, index=False)
    profiles, px = load_quiet(p)
    assert px == pytest.approx(PX)
    assert len(profiles) == 12


def test_stray_axis_is_excluded(tmp_path):
    """A second distance axis mid-table must not be measured as a profile."""
    cols = {"Distance [nm]": np.arange(N) * PX}
    cols.update(synthetic(n_vesicles=4))
    cols["99-1"] = np.arange(N) * PX              # ImageJ's duplicate axis
    p = tmp_path / "p.csv"
    pd.DataFrame(cols).to_csv(p, index=False)
    profiles, _ = load_quiet(p)
    assert "99-1" not in profiles


def test_keep_columns_overrides_axis_detection(tmp_path):
    cols = {"Distance [nm]": np.arange(N) * PX}
    cols.update(synthetic(n_vesicles=4))
    cols["99-1"] = np.arange(N) * PX
    p = tmp_path / "p.csv"
    pd.DataFrame(cols).to_csv(p, index=False)
    profiles, _ = mt.load_profiles(p, keep_cols=("99-1",), verbose=False)
    assert "99-1" in profiles


def test_missing_axis_without_pixel_size_is_an_error(tmp_path):
    p = tmp_path / "p.csv"
    pd.DataFrame(synthetic(n_vesicles=4)).to_csv(p, index=False)
    with pytest.raises(mt.ProfileError, match="pixel size"):
        mt.load_profiles(p, verbose=False)


def test_labels_without_separator_become_their_own_vesicle():
    mapping, unmatched = mt.parse_labels(["a", "b"])
    assert unmatched == 2
    assert mapping["a"] == ("a", "1")
    mapping, unmatched = mt.parse_labels(["12-3"])
    assert unmatched == 0 and mapping["12-3"] == ("12", "3")


# --- NaN handling -----------------------------------------------------------

def test_smoothing_survives_blank_ends():
    """Profiles shorter than the grid must not poison the class average."""
    grid = mt.make_grid(14.0, PX)
    y = np.full_like(grid, 10.0)
    y[:20] = np.nan
    y[-20:] = np.nan
    s = mt.smooth(y, 11)
    assert np.isnan(s[:20]).all()
    assert not np.isnan(s[30:-30]).any()


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_short_profiles_still_contribute():
    cols = synthetic(n_vesicles=10, seed=11)
    short = {k: v[30:-30] for k, v in cols.items()}       # 22 nm instead of 28
    grid = mt.make_grid(14.0, PX)
    stack, _ = mt.align(short, grid, PX)
    avg = np.nanmean(stack, axis=0)
    assert not np.isnan(avg[len(avg) // 2])
    vals = [v for v in (mt.measure_thickness(y, grid) for y in stack)
            if v is not None]
    assert len(vals) >= 25


# --- statistics -------------------------------------------------------------

def test_variance_components_recover_the_design():
    """ICC must reflect the between/within split actually simulated."""
    cols = synthetic(n_vesicles=60, n_lines=4, sd_between=0.60,
                     sd_within=0.25, seed=12)
    grid = mt.make_grid(14.0, PX)
    stack, _ = mt.align(cols, grid, PX)
    rows = []
    for lab, y in zip(cols, stack):
        v = mt.measure_thickness(y, grid)
        if v is not None:
            ves, line = lab.split("-")
            rows.append(dict(group="g", vesicle=ves, line=line, sep_nm=v))
    vc = mt.variance_components(pd.DataFrame(rows)).iloc[0]
    assert vc.sd_between_nm > vc.sd_within_nm      # as simulated
    assert 0.5 < vc.icc < 0.95


def test_comparison_detects_a_real_difference():
    a = synthetic(thickness=6.3, n_vesicles=30, seed=21)
    b = synthetic(thickness=5.3, n_vesicles=30, seed=22)
    grid = mt.make_grid(14.0, PX)
    rows = []
    for name, cols in (("a", a), ("b", b)):
        stack, _ = mt.align(cols, grid, PX)
        for lab, y in zip(cols, stack):
            v = mt.measure_thickness(y, grid)
            if v is not None:
                rows.append(dict(group=name, vesicle=lab.split("-")[0], sep_nm=v))
    pt = pd.DataFrame(rows)
    pv = pt.groupby(["group", "vesicle"], as_index=False).agg(
        sep_nm=("sep_nm", "mean"), n_lines=("sep_nm", "size"))
    c = mt.compare(pv, "a", "b")
    assert c["diff_nm"] > 0.5
    assert c["welch_p"] < 0.01


def test_comparison_refuses_tiny_groups():
    pv = pd.DataFrame(dict(group=["a", "a", "b", "b"], vesicle=list("1234"),
                           sep_nm=[5, 5.1, 6, 6.1], n_lines=[3] * 4))
    with pytest.raises(mt.ProfileError, match="at least 3"):
        mt.compare(pv, "a", "b")


# --- command line -----------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(args):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "membrane_thickness.py")] + args,
        capture_output=True, text=True)


def write_csv(path, **kw):
    cols = {"Distance [nm]": np.arange(N) * PX}
    cols.update(synthetic(**kw))
    pd.DataFrame(cols).to_csv(path, index=False)
    return str(path)


def test_cli_end_to_end(tmp_path):
    f1 = write_csv(tmp_path / "control.csv", thickness=5.3, seed=31)
    f2 = write_csv(tmp_path / "treated.csv", thickness=6.3, seed=32)
    out = tmp_path / "out"
    r = run_cli([f1, f2, "--out", str(out), "--compare", "treated", "control"])
    assert r.returncode == 0, r.stderr
    pv = pd.read_csv(out / "thickness_per_vesicle.csv")
    assert set(pv.group) == {"control", "treated"}
    comp = pd.read_csv(out / "comparison.csv").iloc[0]
    assert comp.diff_nm > 0.5
    for name in ("thickness_per_profile.csv", "thickness_summary.csv",
                 "variance_components.csv"):
        assert (out / name).exists()


def test_cli_rejects_mismatched_group_count(tmp_path):
    f1 = write_csv(tmp_path / "a.csv", n_vesicles=5)
    f2 = write_csv(tmp_path / "b.csv", n_vesicles=5)
    r = run_cli([f1, f2, "--group", "only", "--out", str(tmp_path / "o")])
    assert r.returncode == 2 and "one per file" in r.stderr


def test_cli_rejects_duplicate_group_names(tmp_path):
    f1 = write_csv(tmp_path / "a.csv", n_vesicles=5)
    f2 = write_csv(tmp_path / "b.csv", n_vesicles=5)
    r = run_cli([f1, f2, "--group", "x", "--group", "x",
                 "--out", str(tmp_path / "o")])
    assert r.returncode == 2 and "share the group name" in r.stderr


def test_cli_rejects_mixed_pixel_sizes(tmp_path):
    f1 = write_csv(tmp_path / "a.csv", n_vesicles=5)
    cols = {"Distance [nm]": np.arange(N) * 0.32}
    cols.update(synthetic(n_vesicles=5))
    f2 = str(tmp_path / "b.csv")
    pd.DataFrame(cols).to_csv(f2, index=False)
    r = run_cli([f1, f2, "--out", str(tmp_path / "o")])
    assert r.returncode == 2 and "different pixel sizes" in r.stderr


def test_cli_grid_default_follows_the_search_window(tmp_path):
    f1 = write_csv(tmp_path / "a.csv", n_vesicles=8)
    r = run_cli([f1, "--out", str(tmp_path / "o")])
    assert "+/-14.00 nm" in r.stdout


def test_cli_refuses_profiles_too_short_for_the_window(tmp_path):
    f1 = write_csv(tmp_path / "a.csv", n_vesicles=8)
    r = run_cli([f1, "--search-max", "14", "--sep-max", "25",
                 "--out", str(tmp_path / "o")])
    assert r.returncode == 2 and "do not reach the shoulder band" in r.stderr


def test_cli_directory_input(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    write_csv(d / "one.csv", n_vesicles=6, seed=41)
    write_csv(d / "two.csv", n_vesicles=6, seed=42)
    r = run_cli([str(d), "--out", str(tmp_path / "o")])
    assert r.returncode == 0, r.stderr
    pv = pd.read_csv(tmp_path / "o" / "thickness_per_vesicle.csv")
    assert set(pv.group) == {"one", "two"}


def load_quiet(path):
    return mt.load_profiles(path, verbose=False)
