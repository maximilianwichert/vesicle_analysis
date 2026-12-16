#!/usr/bin/env python3
"""Membrane thickness from cryo-EM/TEM line density profiles.

Measures the trough-to-trough (head-group to head-group) thickness of a
membrane from grey-value line profiles drawn across it in FIJI/ImageJ.

The measurement
---------------
In a defocused TEM image a lipid or polymer membrane appears as two dark
bands separated by a lighter core: the dark bands are the hydrophilic
interface regions, the light core the hydrophobic interior. This tool
locates the two bands in each profile and reports their separation. That
separation is the head-group-to-head-group distance, comparable to the
peak-to-peak distance reported from cryo-ET and SAXS. It is NOT the full
width at half maximum of a single dark band, which is a different and
usually smaller quantity -- see README.md.

Pipeline
--------
  1. parse ImageJ multi-plot CSV exports, rebuilding the x axis from the
     sample index (exported Distance columns are often ragged, and ImageJ
     sometimes inserts a second Distance axis mid-table)
  2. resample every profile onto a common grid centred on the drawn line
  3. subtract a straight line fitted across each profile
  4. align profiles by iterative cross-correlation to a running class average
  5. locate the two dark bands per profile and take their separation
  6. average lines within a vesicle, then vesicles within a group

Quick start
-----------
    python membrane_thickness.py profiles.csv --diagnose

The --diagnose figure is not optional in practice: it shows the class
average with the search windows drawn on it. If the windows do not bracket
the two dark bands of YOUR membrane, every number below is meaningless.
Set --search-min/--search-max and --sep-min/--sep-max accordingly.

Licence: MIT. See LICENSE.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy import stats

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Defaults
#
# These suit thin membranes, roughly 3-8 nm trough-to-trough, imaged at
# ~0.1-0.2 nm/px and a few micrometres of defocus. Thicker membranes
# (block-copolymer vesicles of 10-20 nm, for instance) need wider windows:
# pass --search-max and --sep-max, and check the result with --diagnose.
# ---------------------------------------------------------------------------

DEF_SMOOTH_PX = 11            # Savitzky-Golay window, samples (odd), polyorder 2
DEF_MAXSHIFT_NM = 5.0         # cross-correlation search limit
DEF_ALIGN_ITER = 5            # class-average refinement rounds
DEF_SEARCH_NM = (0.5, 6.0)    # where a dark band may lie, either side of centre
DEF_MIN_DEPTH = 5.0           # band depth below the local shoulder, grey units
DEF_SHOULDER_NM = 4.0         # width of the shoulder band, just outside search
DEF_SEP_NM = (1.5, 12.0)      # plausible trough-to-trough separation
GRID_MARGIN_NM = 4.0          # grid margin beyond the shoulder band
MIN_TRACE_POINTS = 40         # shorter columns are not profiles

# Column label -> (vesicle, line). Default matches the ImageJ macro in
# imagej/: "12-3" is vesicle 12, line 3. Override with --column-pattern.
DEF_COLUMN_PATTERN = r"^\s*(?P<vesicle>[^-]+?)\s*-\s*(?P<line>[^-]+?)\s*$"


class ProfileError(Exception):
    """Raised for input that cannot be interpreted as line profiles."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def looks_like_distance_axis(values, tol=1e-6):
    """True if a column is a distance axis rather than a grey-value profile.

    ImageJ's multi-plot export writes one Distance column, but when profiles
    of unequal length are exported together it can insert a further Distance
    axis part-way through the table. Such a column is strictly increasing in
    equal steps, which a grey-value profile of a membrane never is.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return False
    d = np.diff(v)
    if not np.all(d > 0):
        return False
    return float(np.std(d)) <= tol * max(abs(float(np.mean(d))), 1e-12) + 1e-9


def pixel_size_from_axis(values):
    """Sample spacing of a distance axis, or None if it is not uniform."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return None
    d = np.diff(v)
    if np.std(d) > 1e-6 * abs(np.mean(d)):
        return None
    step = float(np.mean(d))
    return step if step > 0 else None


def load_profiles(path, drop_cols=(), keep_cols=(), pixel_size=None,
                  min_points=MIN_TRACE_POINTS, verbose=True):
    """Read an ImageJ multi-plot CSV.

    Returns (profiles, pixel_size_nm), where profiles maps each column label
    to its grey values with trailing blanks removed.

    The x axis is rebuilt from the sample index rather than taken from the
    Distance column, because that column does not always span every profile.
    Its step is used as the pixel size unless --pixel-size overrides it.
    """
    try:
        d = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:                       # noqa: BLE001
        raise ProfileError(f"{path}: could not be read as CSV ({exc})") from exc
    if d.shape[1] < 2:
        raise ProfileError(
            f"{path}: only {d.shape[1]} column(s). Expected a Distance column "
            "followed by one column per line profile.")

    axis_cols, data_cols = [], []
    for c in d.columns:
        if c in keep_cols:
            data_cols.append(c)
        elif looks_like_distance_axis(d[c].dropna().values):
            axis_cols.append(c)
        else:
            data_cols.append(c)

    if not axis_cols and pixel_size is None:
        raise ProfileError(
            f"{path}: no distance axis found, so the pixel size is unknown. "
            "Pass --pixel-size (nm per sample).")

    found = None
    for c in axis_cols:
        found = pixel_size_from_axis(d[c].dropna().values) or found
    px = pixel_size if pixel_size is not None else found
    if px is None:
        raise ProfileError(f"{path}: distance axis has a non-uniform step; "
                           "pass --pixel-size.")

    if verbose and len(axis_cols) > 1:
        print(f"  note: {os.path.basename(path)}: ignored "
              f"{len(axis_cols) - 1} stray distance axis/axes "
              f"({', '.join(map(str, axis_cols[1:]))}). Profiles in those "
              "columns are not grey values. Use --keep-columns to override.")

    profiles, short = {}, []
    for c in data_cols:
        if c in drop_cols:
            continue
        v = d[c].dropna().values.astype(float)
        if len(v) < min_points:
            short.append(c)
            continue
        profiles[c] = v
    if verbose and short:
        print(f"  note: {os.path.basename(path)}: {len(short)} column(s) "
              f"shorter than {min_points} samples were ignored.")
    if not profiles:
        raise ProfileError(f"{path}: no usable profile columns.")
    return profiles, float(px)


def parse_labels(labels, pattern=DEF_COLUMN_PATTERN):
    """Map column labels to (vesicle, line).

    A label that does not match the pattern becomes its own vesicle, so a
    file of one profile per object still works.
    """
    rx = re.compile(pattern)
    out, unmatched = {}, 0
    for lab in labels:
        m = rx.match(str(lab))
        if m:
            out[lab] = (m.group("vesicle").strip(), m.group("line").strip())
        else:
            out[lab] = (str(lab).strip(), "1")
            unmatched += 1
    return out, unmatched


# ---------------------------------------------------------------------------
# Resampling, detrending, smoothing
# ---------------------------------------------------------------------------

def make_grid(half_width_nm, px_nm):
    """Symmetric grid of sample spacing px_nm spanning +/- half_width_nm."""
    n = int(round(half_width_nm / px_nm))
    return np.arange(-n, n + 1) * px_nm


def to_grid(values, grid, px_nm, shift_nm=0.0):
    """Resample a profile onto grid, centred on the drawn line's midpoint.

    Points beyond the ends of the profile become NaN; every later step is
    NaN-aware, so profiles shorter than the grid still contribute.
    """
    n = len(values)
    x = (np.arange(n) - (n - 1) / 2) * px_nm - shift_nm
    return np.interp(grid, x, values, left=np.nan, right=np.nan)


def detrend(y, grid):
    """Subtract a straight line fitted across the whole profile.

    The two ends of a line profile are not equivalent -- external ice on one
    side, vesicle lumen on the other -- and ice thickness can vary along the
    line, so a constant background would bias the band positions.
    """
    m = ~np.isnan(y)
    if m.sum() < 3:
        return y
    p = np.polyfit(grid[m], y[m], 1)
    return y - np.polyval(p, grid)


def smooth(y, window):
    """Savitzky-Golay smoothing that tolerates NaN at the ends of a profile.

    NaN is filled by linear interpolation (edges held constant) before
    smoothing and restored afterwards. Without this, profiles shorter than
    the grid poison the whole filtered array, and the class average becomes
    NaN everywhere.
    """
    y = np.asarray(y, dtype=float)
    m = ~np.isnan(y)
    if m.sum() < window:
        return np.full_like(y, np.nan)
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[m], y[m])
    out = savgol_filter(filled, window, 2)
    out[~m] = np.nan
    return out


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def align(profiles, grid, px_nm, n_iter=DEF_ALIGN_ITER,
          maxshift_nm=DEF_MAXSHIFT_NM, window=DEF_SMOOTH_PX):
    """Iterative cross-correlation alignment to a running class average.

    Aligning each profile on its own darkest pixel does not work at these
    sampling rates: the per-pixel SNR is below 1, so the deepest point is
    usually noise, and the resulting average shows a spurious spike whose
    width equals the smoothing window. Cross-correlation uses the whole
    band shape instead.

    Returns (stack, shifts_nm), the aligned profiles and the shift applied
    to each. A large spread of shifts means the lines were not consistently
    centred on the membrane; it is reported as shift_sd_nm in the QC table.
    """
    values = list(profiles.values())
    stack = np.array([detrend(to_grid(v, grid, px_nm), grid) for v in values])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
        ref = smooth(np.nanmean(stack, axis=0), window)
    maxlag = max(1, int(maxshift_nm / px_nm))
    shifts = np.zeros(len(values))

    for _ in range(n_iter):
        rr = np.nan_to_num(ref - np.nanmean(ref))
        found = []
        for y in stack:
            yy = np.nan_to_num(y - np.nanmean(y))
            cc = np.correlate(yy, rr, mode="same")
            c = len(cc) // 2
            lo, hi = max(0, c - maxlag), min(len(cc), c + maxlag + 1)
            k = lo + int(np.argmax(cc[lo:hi]))
            dk = 0.0
            if 0 < k < len(cc) - 1:
                y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
                den = y0 - 2 * y1 + y2
                # Parabolic refinement of the correlation peak. A near-flat
                # peak gives a tiny denominator and a huge correction, so
                # clamp it to half a sample.
                dk = 0.5 * (y0 - y2) / den if den else 0.0
                dk = max(-0.5, min(0.5, dk))
            found.append((k + dk - c) * px_nm)
        shifts = np.array(found)
        stack = np.array([detrend(to_grid(v, grid, px_nm, s), grid)
                          for v, s in zip(values, shifts)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = smooth(np.nanmean(stack, axis=0), window)

    return stack, shifts


# ---------------------------------------------------------------------------
# Thickness measurement
# ---------------------------------------------------------------------------

def find_trough(y, grid, lo, hi, window=DEF_SMOOTH_PX):
    """Deepest interior local minimum of the smoothed profile in [lo, hi] nm.

    Returns (position_nm, depth) or (None, None). A minimum sitting on the
    edge of the search window is rejected: the true minimum may lie outside
    it, so the window, not the data, would be setting the answer.
    """
    s = smooth(y, window)
    m = (grid >= lo) & (grid <= hi) & ~np.isnan(s)
    if m.sum() < 5:
        return None, None
    idx = np.where(m)[0]
    cand = [i for i in idx
            if 0 < i < len(s) - 1
            and not np.isnan(s[i - 1]) and not np.isnan(s[i + 1])
            and s[i] < s[i - 1] and s[i] < s[i + 1]]
    if not cand:
        return None, None
    i = min(cand, key=lambda j: s[j])
    if i == idx[0] or i == idx[-1]:
        return None, None
    y0, y1, y2 = s[i - 1], s[i], s[i + 1]
    den = y0 - 2 * y1 + y2
    d = 0.5 * (y0 - y2) / den if den else 0.0
    d = max(-0.5, min(0.5, d))                     # clamp, as in align()
    px = grid[1] - grid[0]
    return float(grid[i] + d * px), float(s[i])


def measure_thickness(y, grid, window=DEF_SMOOTH_PX, search=DEF_SEARCH_NM,
                      min_depth=DEF_MIN_DEPTH, sep_range=DEF_SEP_NM,
                      shoulder_nm=DEF_SHOULDER_NM, detail=False):
    """Trough-to-trough thickness of one aligned profile.

    Returns the separation in nm, or None if the profile fails QC. With
    detail=True returns a dict including the reason for rejection, which is
    what the QC table counts.
    """
    def result(sep, reason, left=None, right=None, depth=None):
        if detail:
            return dict(sep_nm=sep, reason=reason, left_nm=left,
                        right_nm=right, depth=depth)
        return sep

    left, dl = find_trough(y, grid, -search[1], -search[0], window)
    right, dr = find_trough(y, grid, search[0], search[1], window)
    if left is None or right is None:
        return result(None, "no band found in one or both search windows")

    s = smooth(y, window)
    # Shoulder: the brightest point just outside the membrane, used as the
    # local reference for band depth. Sampled over a band of shoulder_nm
    # immediately outside the search window, on the left-hand side of the
    # profile. Widening it raises the shoulder and so lets shallower bands
    # through, which changes which profiles pass QC: keep it fixed within
    # a study.
    outer = (grid > -(search[1] + shoulder_nm)) & (grid < -search[1])
    shoulder = float(np.nanmax(s[outer])) if np.any(outer & ~np.isnan(s)) else 0.0
    depth = shoulder - min(dl, dr)
    if depth < min_depth:
        return result(None, "band too shallow", left, right, depth)

    sep = right - left
    if not (sep_range[0] <= sep <= sep_range[1]):
        return result(None, "separation outside plausible range", left, right, depth)
    return result(sep, "ok", left, right, depth)


# ---------------------------------------------------------------------------
# Per-file analysis
# ---------------------------------------------------------------------------

def choose_half_width(datasets, search_max, shoulder_nm, requested=None,
                      verbose=True):
    """Pick one grid half-width for every dataset in the run.

    The grid must be common to all inputs. Detrending fits a straight line
    across the whole grid, so a wider grid removes a different background
    than a narrower one; if each file got a grid sized from its own profile
    lengths, two groups whose lines were drawn to different lengths would be
    detrended differently and could differ systematically for that reason
    alone -- precisely the groups being compared.

    The default is derived from the search geometry, not from the data, so
    that it is predictable and does not change when a file is added to the
    run: the search window, plus the shoulder band outside it, plus a margin
    for the detrend baseline. With the default search window this gives
    +/-14 nm.
    """
    half = requested if requested is not None else (
        search_max + shoulder_nm + GRID_MARGIN_NM)
    need = search_max + shoulder_nm
    if half < need:
        raise ProfileError(
            f"a grid of +/-{half:.1f} nm cannot hold the search window "
            f"({search_max:.1f} nm) plus the shoulder band "
            f"({shoulder_nm:.1f} nm). Raise --half-width to at least "
            f"{need:.1f} nm, or narrow the search window.")

    med = [float(np.median([len(v) * px for v in profiles.values()]))
           for _, _, profiles, px in datasets]
    if verbose:
        note = "" if requested is not None else " (default)"
        print(f"grid: +/-{half:.2f} nm{note}, common to all inputs")
    if 0.5 * min(med) < need:
        raise ProfileError(
            f"the shortest profiles span only {min(med):.1f} nm, so they do "
            f"not reach the shoulder band at {need:.1f} nm from the membrane "
            "centre. Draw longer lines, or lower --search-max and "
            "--shoulder-width.")
    if verbose and 0.5 * min(med) < half:
        print(f"  note: the shortest profiles span {min(med):.1f} nm, less "
              f"than the grid. Their ends are blank on the grid, which is "
              "handled, but their detrend baseline rests on fewer points.")
    return half


def analyse_file(path, profiles, px, half_width_nm, group=None,
                 window=DEF_SMOOTH_PX, search=DEF_SEARCH_NM,
                 min_depth=DEF_MIN_DEPTH, sep_range=DEF_SEP_NM,
                 shoulder_nm=DEF_SHOULDER_NM,
                 align_iter=DEF_ALIGN_ITER, maxshift_nm=DEF_MAXSHIFT_NM,
                 column_pattern=DEF_COLUMN_PATTERN, verbose=True):
    """Measure every profile of one dataset. Returns (rows, qc, class_average)."""
    group = group or os.path.splitext(os.path.basename(path))[0]
    grid = make_grid(half_width_nm, px)
    labels = list(profiles.keys())
    mapping, unmatched = parse_labels(labels, column_pattern)
    if verbose and unmatched:
        print(f"  note: {os.path.basename(path)}: {unmatched} column label(s) "
              "did not match the vesicle-line pattern and were each treated "
              "as a separate vesicle.")

    stack, shifts = align(profiles, grid, px, align_iter, maxshift_nm, window)

    rows, reasons = [], {}
    for lab, y in zip(labels, stack):
        r = measure_thickness(y, grid, window, search, min_depth,
                              sep_range, shoulder_nm, detail=True)
        vesicle, line = mapping[lab]
        if r["sep_nm"] is None:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            continue
        rows.append(dict(group=group, vesicle=vesicle, line=line, label=lab,
                         sep_nm=r["sep_nm"], depth=r["depth"], file=os.path.basename(path)))

    qc = dict(group=group, file=os.path.basename(path), pixel_size_nm=px,
              profiles=len(profiles), measured=len(rows),
              rejected=len(profiles) - len(rows),
              shift_sd_nm=float(np.std(shifts)),
              reasons="; ".join(f"{k} ({v})" for k, v in sorted(reasons.items())))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        avg = dict(group=group, grid=grid,
                   mean=np.nanmean(stack, axis=0),
                   sd=np.nanstd(stack, axis=0),
                   n=stack.shape[0], px_nm=px)
    return rows, qc, avg


# ---------------------------------------------------------------------------
# Aggregation and statistics
# ---------------------------------------------------------------------------

def summarise(per_vesicle):
    """Per-group mean +/- SD over vesicles, the unit of analysis."""
    g = per_vesicle.groupby("group")
    out = pd.DataFrame(dict(
        n_vesicles=g.sep_nm.size(),
        n_profiles=g.n_lines.sum(),
        mean_nm=g.sep_nm.mean(),
        sd_nm=g.sep_nm.std(),
    ))
    out["sem_nm"] = out.sd_nm / np.sqrt(out.n_vesicles)
    return out.reset_index()


def variance_components(per_trace):
    """Between- and within-vesicle SD and the ICC, per group.

    One-way random-effects model. The between-vesicle component is the
    variance of the VESICLE MEANS minus the sampling variance those means
    carry (sigma_within^2 / k) -- not the variance of all individual
    profiles, which already contains the full within-vesicle variance and
    inflates the ICC.

    A low ICC means most of the scatter is between lines on one vesicle, so
    extra lines per vesicle buy more precision than extra vesicles; a high
    ICC means the reverse.
    """
    rows = []
    for group, g in per_trace.groupby("group"):
        by_ves = g.groupby("vesicle").sep_nm
        if (by_ves.size() > 1).sum() < 2:
            rows.append(dict(group=group, sd_between_nm=np.nan,
                             sd_within_nm=np.nan, icc=np.nan,
                             mean_lines_per_vesicle=by_ves.size().mean()))
            continue
        k = by_ves.size().mean()
        within = by_ves.apply(lambda s: s.var(ddof=1) if len(s) > 1 else np.nan).mean()
        between = max(by_ves.mean().var(ddof=1) - within / k, 0.0)
        rows.append(dict(group=group,
                         sd_between_nm=np.sqrt(between),
                         sd_within_nm=np.sqrt(within),
                         icc=between / (between + within) if within else np.nan,
                         mean_lines_per_vesicle=k))
    return pd.DataFrame(rows)


def compare(per_vesicle, a, b):
    """Welch t-test and Mann-Whitney U between two groups, per vesicle.

    Vesicles, not profiles, are the unit: profiles from one vesicle are not
    independent observations of the membrane.
    """
    x = per_vesicle.loc[per_vesicle.group == a, "sep_nm"].values
    y = per_vesicle.loc[per_vesicle.group == b, "sep_nm"].values
    if len(x) < 3 or len(y) < 3:
        raise ProfileError(f"comparing {a!r} with {b!r}: need at least 3 "
                           f"vesicles each, have {len(x)} and {len(y)}.")
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    dfw = se ** 4 / ((x.var(ddof=1) / len(x)) ** 2 / (len(x) - 1)
                     + (y.var(ddof=1) / len(y)) ** 2 / (len(y) - 1))
    crit = stats.t.ppf(0.975, dfw)
    diff = x.mean() - y.mean()
    return dict(group_a=a, group_b=b, n_a=len(x), n_b=len(y),
                mean_a_nm=x.mean(), mean_b_nm=y.mean(), diff_nm=diff,
                ci_low_nm=diff - crit * se, ci_high_nm=diff + crit * se,
                welch_p=stats.ttest_ind(x, y, equal_var=False).pvalue,
                mannwhitney_p=stats.mannwhitneyu(x, y).pvalue)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def diagnostic_figure(averages, per_trace, search, sep_range, out_path):
    """Class average per group with the search windows drawn on it.

    Check this before trusting any number: the shaded windows must bracket
    the two dark bands. If a band lies outside its window, or the windows
    cover a Fresnel fringe instead, adjust --search-min/--search-max.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(averages)
    ncol = min(2, len(groups))
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 3.4 * nrow),
                             squeeze=False)
    for ax, group in zip(axes.ravel(), groups):
        a = averages[group]
        ok = ~np.isnan(a["mean"])
        for sign in (-1, 1):
            lo, hi = sorted((sign * search[0], sign * search[1]))
            ax.axvspan(lo, hi, color="tab:orange", alpha=.13, lw=0,
                       label="search window" if sign == -1 else None)
        ax.fill_between(a["grid"][ok], (a["mean"] - a["sd"])[ok],
                        (a["mean"] + a["sd"])[ok], color="tab:blue",
                        alpha=.18, lw=0)
        ax.plot(a["grid"][ok], a["mean"][ok], color="tab:blue", lw=1.8)
        ax.axhline(0, color="k", lw=.6)
        sub = per_trace[per_trace.group == group]
        if len(sub):
            ax.set_title(f"{group}\n{len(sub)} profiles measured, "
                         f"mean {sub.sep_nm.mean():.2f} nm", fontsize=9)
        else:
            ax.set_title(f"{group}\nno profiles measured", fontsize=9)
        ax.set_xlabel("distance across membrane (nm)", fontsize=8)
        ax.set_ylabel("grey value (detrended)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, loc="lower right")
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    fig.suptitle("Class averages with band search windows "
                 "(the two dark bands must fall inside the shaded regions)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def thickness_figure(per_vesicle, out_path):
    """Per-vesicle thickness by group, with the group mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted(per_vesicle.group.unique())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(max(5, 1.7 * len(groups)), 4.6))
    for i, group in enumerate(groups):
        s = per_vesicle[per_vesicle.group == group]
        ax.scatter(rng.normal(i, 0.06, len(s)), s.sep_nm, s=22,
                   color="tab:blue", alpha=.6)
        ax.hlines(s.sep_nm.mean(), i - 0.3, i + 0.3, color="k", lw=2.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("trough-to-trough thickness (nm)", fontsize=9)
    ax.set_title("Per-vesicle membrane thickness (bar = group mean)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="membrane_thickness.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples
--------
  # one file, with the diagnostic figure
  python membrane_thickness.py profiles.csv --diagnose

  # several conditions, each its own group (named after the file)
  python membrane_thickness.py control.csv lacy.csv --out results/

  # a thicker membrane: widen the windows and check the figure
  python membrane_thickness.py polymersomes.csv --search-max 14 \\
      --sep-max 25 --half-width 30 --diagnose

  # compare two groups, vesicle by vesicle
  python membrane_thickness.py control.csv lacy.csv --compare control lacy

  # override the pixel size when the CSV has no usable distance axis
  python membrane_thickness.py profiles.csv --pixel-size 0.16
""")
    p.add_argument("inputs", nargs="+",
                   help="ImageJ multi-plot CSV files, or directories of them")
    p.add_argument("--out", default=".",
                   help="output directory (default: current)")
    p.add_argument("--group", action="append", default=None, metavar="NAME",
                   help="group name for each input, in order; repeat once per "
                        "input. Default: the file name without extension")
    p.add_argument("--pixel-size", type=float, default=None, metavar="NM",
                   help="nm per sample. Default: read from the distance axis")
    p.add_argument("--half-width", type=float, default=None, metavar="NM",
                   help="half-width of the common grid, shared by every "
                        "input. Default: --search-max + --shoulder-width + "
                        f"{GRID_MARGIN_NM} nm, i.e. 14 nm at the defaults")
    p.add_argument("--search-min", type=float, default=DEF_SEARCH_NM[0],
                   metavar="NM", help=f"nearest a dark band may lie to the "
                                      f"membrane centre (default {DEF_SEARCH_NM[0]})")
    p.add_argument("--search-max", type=float, default=DEF_SEARCH_NM[1],
                   metavar="NM", help=f"furthest a dark band may lie from the "
                                      f"centre (default {DEF_SEARCH_NM[1]}). "
                                      f"Raise for thick membranes")
    p.add_argument("--sep-min", type=float, default=DEF_SEP_NM[0], metavar="NM",
                   help=f"smallest plausible thickness (default {DEF_SEP_NM[0]})")
    p.add_argument("--sep-max", type=float, default=DEF_SEP_NM[1], metavar="NM",
                   help=f"largest plausible thickness (default {DEF_SEP_NM[1]})")
    p.add_argument("--min-depth", type=float, default=DEF_MIN_DEPTH,
                   metavar="GREY",
                   help=f"least band depth below the local shoulder, in grey "
                        f"units (default {DEF_MIN_DEPTH})")
    p.add_argument("--shoulder-width", type=float, default=DEF_SHOULDER_NM,
                   metavar="NM",
                   help=f"width of the band just outside the search window "
                        f"used as the brightness reference for band depth "
                        f"(default {DEF_SHOULDER_NM}). Affects which profiles "
                        f"pass QC; keep it fixed within a study")
    p.add_argument("--smooth", type=int, default=DEF_SMOOTH_PX, metavar="N",
                   help=f"Savitzky-Golay window in samples, odd "
                        f"(default {DEF_SMOOTH_PX})")
    p.add_argument("--max-shift", type=float, default=DEF_MAXSHIFT_NM,
                   metavar="NM", help=f"alignment search limit "
                                      f"(default {DEF_MAXSHIFT_NM})")
    p.add_argument("--align-iter", type=int, default=DEF_ALIGN_ITER, metavar="N",
                   help=f"class-average refinement rounds (default {DEF_ALIGN_ITER})")
    p.add_argument("--column-pattern", default=DEF_COLUMN_PATTERN, metavar="REGEX",
                   help="regex with named groups 'vesicle' and 'line' matched "
                        "against column labels")
    p.add_argument("--drop-columns", default="", metavar="A,B",
                   help="comma-separated column labels to ignore")
    p.add_argument("--keep-columns", default="", metavar="A,B",
                   help="comma-separated column labels to treat as profiles "
                        "even if they look like a distance axis")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None,
                   help="two group names to compare, vesicle by vesicle")
    p.add_argument("--sensitivity", action="store_true",
                   help="repeat with several smoothing windows and report how "
                        "much the group means move")
    p.add_argument("--diagnose", action="store_true",
                   help="write the class-average figure with search windows. "
                        "Do this the first time you run on a new system")
    p.add_argument("--quiet", action="store_true", help="suppress notes")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    return p


def collect_inputs(inputs):
    """Expand directories into the CSV files they contain."""
    files = []
    for item in inputs:
        if os.path.isdir(item):
            found = sorted(f for f in os.listdir(item) if f.lower().endswith(".csv"))
            if not found:
                raise ProfileError(f"{item}: no CSV files in this directory.")
            files.extend(os.path.join(item, f) for f in found)
        elif os.path.isfile(item):
            files.append(item)
        else:
            raise ProfileError(f"{item}: no such file or directory.")
    return files


def main(argv=None):
    args = build_parser().parse_args(argv)
    verbose = not args.quiet

    if args.smooth % 2 == 0 or args.smooth < 5:
        raise ProfileError("--smooth must be an odd number of at least 5.")
    if args.search_min >= args.search_max:
        raise ProfileError("--search-min must be below --search-max.")
    if args.sep_min >= args.sep_max:
        raise ProfileError("--sep-min must be below --sep-max.")

    files = collect_inputs(args.inputs)
    if args.group and len(args.group) != len(files):
        raise ProfileError(
            f"--group given {len(args.group)} time(s) for {len(files)} input "
            "file(s); give one per file, in order.")
    groups = args.group or [None] * len(files)

    search = (args.search_min, args.search_max)
    sep_range = (args.sep_min, args.sep_max)
    drop = tuple(c.strip() for c in args.drop_columns.split(",") if c.strip())
    keep = tuple(c.strip() for c in args.keep_columns.split(",") if c.strip())

    # Load everything first: the grid half-width must be decided across all
    # inputs, before any of them is measured.
    datasets = []
    for path, group in zip(files, groups):
        if verbose:
            print(f"reading {path}")
        profiles, px = load_profiles(path, drop, keep, args.pixel_size,
                                     verbose=verbose)
        datasets.append((path, group, profiles, px))

    pxs = {round(px, 6) for _, _, _, px in datasets}
    if len(pxs) > 1:
        raise ProfileError(
            f"inputs have different pixel sizes ({sorted(pxs)} nm). Thickness "
            "from differently calibrated images cannot be pooled; run them "
            "separately, or pass --pixel-size if one axis is mislabelled.")

    half_width = choose_half_width(datasets, args.search_max,
                                   args.shoulder_width, args.half_width,
                                   verbose)

    rows, qc_rows, averages = [], [], {}
    for path, group, profiles, px in datasets:
        r, qc, avg = analyse_file(
            path, profiles, px, half_width, group=group,
            window=args.smooth, search=search,
            min_depth=args.min_depth, sep_range=sep_range,
            shoulder_nm=args.shoulder_width,
            align_iter=args.align_iter, maxshift_nm=args.max_shift,
            column_pattern=args.column_pattern, verbose=verbose)
        rows.extend(r)
        qc_rows.append(qc)
        if avg["group"] in averages:
            raise ProfileError(
                f"two inputs share the group name {avg['group']!r}. Use "
                "--group to name them apart.")
        averages[avg["group"]] = avg

    if not rows:
        print("\nNo profile passed QC. Run again with --diagnose and check "
              "that the search windows bracket the two dark bands.",
              file=sys.stderr)
        return 1

    per_trace = pd.DataFrame(rows).sort_values(["group", "vesicle", "line"])
    per_vesicle = (per_trace.groupby(["group", "vesicle"], as_index=False)
                   .agg(sep_nm=("sep_nm", "mean"), n_lines=("sep_nm", "size"))
                   .sort_values(["group", "vesicle"]))

    os.makedirs(args.out, exist_ok=True)
    per_trace.to_csv(os.path.join(args.out, "thickness_per_profile.csv"), index=False)
    per_vesicle.to_csv(os.path.join(args.out, "thickness_per_vesicle.csv"), index=False)

    fmt = lambda v: f"{v:.2f}"                                   # noqa: E731
    qc = pd.DataFrame(qc_rows)
    print("\n=== QC ===")
    print(qc.drop(columns=["reasons"]).to_string(index=False, float_format=fmt))
    for _, r in qc.iterrows():
        if r.reasons:
            print(f"  {r.group}: {r.reasons}")
    if (qc.shift_sd_nm > 2.0).any():
        print("  warning: alignment shifts vary by more than 2 nm in at least "
              "one group. The lines may not be centred on the membrane.")

    print("\n=== Thickness by group (vesicles are the unit of analysis) ===")
    summary = summarise(per_vesicle)
    print(summary.to_string(index=False, float_format=fmt))
    summary.to_csv(os.path.join(args.out, "thickness_summary.csv"), index=False)

    print("\n=== Variance components ===")
    vc = variance_components(per_trace)
    print(vc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    vc.to_csv(os.path.join(args.out, "variance_components.csv"), index=False)

    if args.compare:
        print("\n=== Comparison ===")
        c = compare(per_vesicle, *args.compare)
        print(f"  {c['group_a']} ({c['n_a']} vesicles) vs "
              f"{c['group_b']} ({c['n_b']} vesicles)")
        print(f"  {c['mean_a_nm']:.2f} vs {c['mean_b_nm']:.2f} nm; "
              f"difference {c['diff_nm']:+.3f} nm, "
              f"95% CI [{c['ci_low_nm']:+.3f}, {c['ci_high_nm']:+.3f}]")
        print(f"  Welch p = {c['welch_p']:.4f}, "
              f"Mann-Whitney p = {c['mannwhitney_p']:.4f}")
        pd.DataFrame([c]).to_csv(os.path.join(args.out, "comparison.csv"),
                                 index=False)

    if args.sensitivity:
        print("\n=== Smoothing sensitivity (group means, nm) ===")
        windows = sorted({max(5, args.smooth - 2), args.smooth,
                          args.smooth + 4, args.smooth + 10})
        cols = {}
        for w in windows:
            if w % 2 == 0:
                continue
            vals = []
            for path, group, profiles, px in datasets:
                r, _, _ = analyse_file(
                    path, profiles, px, half_width, group=group,
                    window=w, search=search,
                    min_depth=args.min_depth, sep_range=sep_range,
                    shoulder_nm=args.shoulder_width,
                    align_iter=args.align_iter, maxshift_nm=args.max_shift,
                    column_pattern=args.column_pattern, verbose=False)
                vals.extend(r)
            t = pd.DataFrame(vals)
            t = t.groupby(["group", "vesicle"], as_index=False).sep_nm.mean()
            cols[f"{w}px"] = t.groupby("group").sep_nm.mean()
        sens = pd.DataFrame(cols)
        sens["range_nm"] = sens.max(axis=1) - sens.min(axis=1)
        print(sens.to_string(float_format=fmt))
        sens.to_csv(os.path.join(args.out, "smoothing_sensitivity.csv"))
        if (sens.range_nm > 0.2).any():
            print("  warning: a group mean moves by more than 0.2 nm with the "
                  "smoothing window. Report this as a systematic uncertainty.")

    if args.diagnose:
        diagnostic_figure(averages, per_trace, search, sep_range,
                          os.path.join(args.out, "class_averages.png"))
        thickness_figure(per_vesicle, os.path.join(args.out, "thickness_per_vesicle.png"))
        print(f"\nFigures written to {args.out}. Check class_averages.png: the "
              "two dark bands must fall inside the shaded search windows.")

    print(f"\nTables written to {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ProfileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
