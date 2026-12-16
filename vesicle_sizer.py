#!/usr/bin/env python3
"""
vesicle_sizer - measure the diameter of spherical vesicles in cryo-TEM image crops.

Each input image is expected to be a crop holding ONE vesicle, roughly centred.
For every image the tool

  1. masks carbon-film edges (bright Fresnel fringe) and large dense particles,
  2. finds the vesicle centre and the radius of its membrane midline by scoring the
     azimuthally averaged radial intensity profile for a lipid/polymer bilayer
     (two dark leaflet bands 4.6-7.2 nm apart, against the background 4 nm inside
     and outside the membrane),
  3. traces the membrane midline all around the vesicle by dynamic programming in a
     narrow band around that circle, and
  4. reports the equivalent-circle DIAMETER of the traced midline (nm), plus shape
     descriptors (ellipse aspect ratio, circularity, solidity).

Which vesicles count as "spherical" is decided by the user: `measure` writes a CSV
with an `include` column pre-filled from the aspect ratio, and review sheets with the
traced outline drawn on every image. Edit `include` / `note` in the CSV, then run
`summarize` for statistics per group.

Commands
--------
  measure    images -> measurements.csv, contours.json, review sheets, overlays
  summarize  measurements.csv -> summary table (n, median, IQR, mean, SD, %PD, PDI)
             and pairwise Mann-Whitney U tests between groups
  plot       measurements.csv -> box plot of included diameters per group

Run `python vesicle_sizer.py <command> -h` for options.

Requirements: Python >= 3.9, numpy, scipy, pillow, opencv-python-headless,
matplotlib (for review sheets / plots).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

try:
    import cv2
except ImportError:  # pragma: no cover
    sys.exit("opencv is required: pip install opencv-python-headless")

__version__ = "1.1.0"

IMAGE_EXT = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}


# --------------------------------------------------------------------------- #
# Parameters (all lengths in nm; converted to pixels with the pixel size)
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    pixel_size: float = 0.16          # nm / px of the input images
    search_px: float = 0.40           # nm / px used for the centre/radius search
    min_diameter: float = 20.0        # nm, smallest midline diameter searched
    max_diameter: float | None = None  # nm, largest (None: 1.2 x crop size)
    leaflet_sep: tuple = (4.6, 7.2)   # nm, range of leaflet separations scored
    bg_offset: float = 4.0            # nm, background sampled this far beyond each leaflet
    min_ring_visible: float = 0.8     # fraction of the membrane ring that must be in-image and unmasked
    centre_span: float = 0.2          # centre searched within +/- this fraction of the crop around its middle
    band_frac: float = 0.06           # trace band half-width = band_frac * R + band_nm
    band_nm: float = 2.0
    n_angles: int = 360
    smooth_penalty: float = 0.3       # DP penalty per pixel of radius change between angles
    mask_carbon: bool = True


# --------------------------------------------------------------------------- #
# Image handling
# --------------------------------------------------------------------------- #
def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as a float32 2D array (any bit depth; colour -> luminance)."""
    im = Image.open(path)
    if im.mode in ("RGB", "RGBA", "P", "LA", "CMYK"):
        im = im.convert("L")
    a = np.asarray(im).astype(np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return a


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def find_images(root: Path, recursive: bool) -> list[Path]:
    it = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXT
             and not any(part.startswith(".") for part in p.relative_to(root).parts)]
    return sorted(files, key=lambda p: natural_key(str(p.relative_to(root))))


# --------------------------------------------------------------------------- #
# Core algorithm
# --------------------------------------------------------------------------- #
def valid_mask(a: np.ndarray, P: Params) -> np.ndarray:
    """True where the image may hold membrane; False on carbon edges and dense blobs."""
    if not P.mask_carbon:
        return np.ones(a.shape, bool)
    px = P.pixel_size
    valid = np.ones(a.shape, bool)
    # bright Fresnel fringe along carbon-film edges
    g = ndi.gaussian_filter(a, 1.0 / px)
    z = (g - np.median(g)) / (g.std() + 1e-9)
    b = ndi.binary_opening(z > 3.0, iterations=2)
    lab, n = ndi.label(b)
    if n:
        sizes = ndi.sum(b, lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.where(sizes > (8 / px) ** 2 / 4)[0])
        valid &= ~ndi.binary_dilation(keep, iterations=max(1, int(5 / px)))
    # large very dark regions (gold, ice contamination, thick carbon)
    zd = ndi.gaussian_filter(a, 3 / px)
    zd = (zd - np.median(zd)) / (zd.std() + 1e-9)
    dark = ndi.binary_opening(zd < -2.5, iterations=2)
    valid &= ~ndi.binary_dilation(dark, iterations=max(1, int(3 / px)))
    return valid


def _radial_profile(g, v, cy, cx, rmax):
    yy, xx = np.indices(g.shape)
    ri = np.round(np.hypot(yy - cy, xx - cx)).astype(int)
    m = ri < rmax
    num = np.bincount(ri[m], weights=(g * v)[m], minlength=rmax)
    den = np.bincount(ri[m], weights=v[m], minlength=rmax)
    prof = num / np.maximum(den, 1e-6)
    cover = den / np.maximum(2 * np.pi * np.arange(rmax), 1)  # pixels outside the image count as missing
    return prof, cover


def _score_profile(prof, cover, rmin, rmax_ring, hs, o, min_vis):
    best = (-np.inf, 0, 0)
    n = len(prof)
    for h in hs:
        top = n - h - o - 1 if rmax_ring is None else min(n - h - o - 1, rmax_ring)
        for R in range(max(rmin, h + o + 1), top):
            if cover[R - h:R + h + 1].min() < min_vis:
                continue
            s = (0.5 * (prof[R - h - o] + prof[R + h + o]) - 0.5 * (prof[R - h] + prof[R + h])) * np.sqrt(R)
            if s > best[0]:
                best = (s, R, h)
    return best


def detect_circle(a, valid, P: Params, dmin=None, dmax=None):
    """Centre (px), midline radius (px), leaflet separation (nm) and score of the best bilayer ring."""
    f = P.search_px / P.pixel_size
    g = cv2.resize(a, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    v = cv2.resize(valid.astype(np.float32), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    sp = P.search_px
    g = ndi.gaussian_filter(g, 0.8 / sp)
    g = g - ndi.gaussian_filter(g, 20 / sp)
    h_, w_ = g.shape
    dmin = dmin if dmin is not None else P.min_diameter
    dmax = dmax if dmax is not None else P.max_diameter
    rmin = int(dmin / 2 / sp)
    if dmax:
        rmax, rmax_ring = int(dmax / 2 / sp) + int(8 / sp), int(dmax / 2 / sp)
    else:
        rmax, rmax_ring = int(0.6 * max(h_, w_)), None
    hs = range(int(P.leaflet_sep[0] / 2 / sp), int(P.leaflet_sep[1] / 2 / sp) + 1)
    o = int(P.bg_offset / sp)
    best = (-np.inf, h_ / 2, w_ / 2, 0, hs[0])
    # coarse grid (3 nm) over the middle of the crop, then fine grid (0.8 nm) around the best
    for step, span, around in ((3 / sp, P.centre_span, False), (0.8 / sp, 3 / sp, True)):
        step = max(1, int(step))
        if around:
            cys = np.arange(best[1] - span, best[1] + span + 1, step)
            cxs = np.arange(best[2] - span, best[2] + span + 1, step)
        else:
            cys = np.arange(h_ * (0.5 - span), h_ * (0.5 + span) + 1, step)
            cxs = np.arange(w_ * (0.5 - span), w_ * (0.5 + span) + 1, step)
        for cy in cys:
            for cx in cxs:
                prof, cov = _radial_profile(g, v, cy, cx, rmax)
                s, R, h = _score_profile(prof, cov, rmin, rmax_ring, hs, o, P.min_ring_visible)
                if s > best[0]:
                    best = (s, cy, cx, R, h)
    s, cy, cx, R, h = best
    if not np.isfinite(s):
        raise RuntimeError("no membrane ring found (vesicle cut off, masked, or outside the size range)")
    return cy * f, cx * f, R * f, 2 * h * sp, float(s)


def _darkness(a, px):
    g = ndi.gaussian_filter(a, 0.6 / px)
    bg = ndi.gaussian_filter(a, 12 / px)
    d = -(g - bg)
    return d / (d.std() + 1e-9)


def trace_midline(a, valid, cy, cx, R, sep_nm, P: Params):
    """Free outline of the membrane midline near the detected circle (x, y in px)."""
    px = P.pixel_size
    D = _darkness(a, px)
    hh, o = sep_nm / 2 / px, P.bg_offset / px
    band = P.band_frac * R + P.band_nm / px
    rs = np.arange(max(1, int(R - band)), int(R + band) + 1)
    th = np.linspace(0, 2 * np.pi, P.n_angles, endpoint=False)

    def pol(img, rr):
        return ndi.map_coordinates(img, [cy + np.outer(np.sin(th), rr), cx + np.outer(np.cos(th), rr)],
                                   order=1, cval=0)

    B = pol(D, rs - hh) + pol(D, rs + hh) - pol(D, rs - hh - o) - pol(D, rs + hh + o)
    V = pol(valid.astype(np.float32), rs) > 0.5
    # Soft saturation, not a hard clip. A hard clip makes the score
    # flat-topped in radius wherever the membrane is strong, and the DP
    # then resolves the tie to the smallest radius in the plateau, which
    # biases every diameter low by of order a nanometre -- more for
    # higher-contrast membranes, so the bias differs between conditions.
    # tanh keeps the same purpose (one very dark artifact cannot dominate)
    # but is strictly monotonic, so the maximum stays where the membrane is.
    B = 3.0 * np.tanh(np.where(V, B, 0) / 3.0)
    B = ndi.uniform_filter1d(B, 9, axis=0, mode="wrap")
    # dynamic programming around the circle (three turns, keep the middle one -> closed contour)
    m, sm = len(rs), max(1, int(R / 150))
    PP = np.vstack([B, B, B])
    cost = np.zeros(m)
    back = np.zeros(PP.shape, int)
    shifts = range(-sm, sm + 1)
    for i in range(len(PP)):
        c = np.stack([np.roll(cost, dj) - P.smooth_penalty * abs(dj) for dj in shifts])
        for k, dj in enumerate(shifts):
            if dj > 0:
                c[k, :dj] = -1e9
            elif dj < 0:
                c[k, dj:] = -1e9
        arg = c.argmax(0)
        cost = c.max(0) + PP[i]
        back[i] = np.arange(m) - (arg - sm)
    j = int(cost.argmax())
    path = [j]
    for i in range(len(PP) - 1, 0, -1):
        j = back[i][j]
        path.append(j)
    path = np.array(path[::-1])[P.n_angles:2 * P.n_angles]
    rr = ndi.gaussian_filter1d(rs[path].astype(float), 4, mode="wrap")
    visible = float(V[np.arange(P.n_angles), path].mean())
    return cx + rr * np.cos(th), cy + rr * np.sin(th), visible


def shape_metrics(xs, ys):
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    area = abs((xs * y2 - x2 * ys).sum() / 2)
    perim = np.hypot(x2 - xs, y2 - ys).sum()
    (_, _), (e1, e2), _ = cv2.fitEllipse(np.c_[xs, ys].astype(np.float32))
    solidity = area / ConvexHull(np.c_[xs, ys]).volume
    return dict(d_eq=2 * np.sqrt(area / np.pi), major=max(e1, e2), minor=min(e1, e2),
                circularity=4 * np.pi * area / perim ** 2, solidity=solidity)


def measure_image(path: str, P: Params, dmin=None, dmax=None) -> dict:
    a = load_gray(path)
    v = valid_mask(a, P)
    cy, cx, R, sep, score = detect_circle(a, v, P, dmin, dmax)
    xs, ys, vis = trace_midline(a, v, cy, cx, R, sep, P)
    s = shape_metrics(xs, ys)
    px = P.pixel_size
    d_eq, d_circle = s["d_eq"] * px, 2 * R * px
    return dict(
        diameter_nm=d_eq, circle_diameter_nm=d_circle,
        circle_offset_nm=abs(d_eq - d_circle),
        major_nm=s["major"] * px, minor_nm=s["minor"] * px, aspect_ratio=s["major"] / s["minor"],
        circularity=s["circularity"], solidity=s["solidity"], leaflet_sep_nm=sep,
        ring_score=score, visible_fraction=vis, centre_x_px=float(cx), centre_y_px=float(cy),
        width_px=a.shape[1], height_px=a.shape[0],
        contour=[np.round(xs, 2).tolist(), np.round(ys, 2).tolist()],
    )


# --------------------------------------------------------------------------- #
# Review graphics
# --------------------------------------------------------------------------- #
def _display(a, px):
    g = ndi.gaussian_filter(a, max(1.0, 0.6 / px))
    lo, hi = np.percentile(g, [1, 99])
    return np.clip((g - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)


def draw_overlay(path, rec, px, out_path, colour=(0, 200, 90)):
    a = load_gray(path)
    im = Image.fromarray(_display(a, px)).convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(2, int(max(a.shape) / 250))
    if rec.get("contour"):
        xs, ys = rec["contour"]
        d.line(list(zip(xs, ys)) + [(xs[0], ys[0])], fill=colour, width=lw)
    bar = 20 / px  # 20 nm scale bar
    h, w = a.shape
    d.rectangle([w - bar - 10, h - 12 - lw, w - 10, h - 12], fill=(255, 255, 255))
    canvas = Image.new("RGB", (max(w, 520), h + 34), "white")
    canvas.paste(im, (0, 34))
    txt = (f"{rec['image']}  d = {rec['diameter_nm']:.1f} nm  AR {rec['aspect_ratio']:.2f}"
           if rec.get("diameter_nm") not in (None, "") else f"{rec['image']}  {rec.get('error', '')}")
    ImageDraw.Draw(canvas).text((6, 10), txt + "   (bar 20 nm)", fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def review_sheet(entries, out_path, px, tile=300, cols=6):
    """Contact sheet: every image of a group with its outline and diameter."""
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 24)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (path, rec) in enumerate(entries):
        a = load_gray(path)
        im = Image.fromarray(_display(a, px)).convert("RGB")
        h, w = a.shape
        sc = tile / max(h, w)
        ok = rec.get("diameter_nm") not in (None, "")
        if ok:
            xs, ys = rec["contour"]
            col = (0, 200, 90) if rec.get("include") == "yes" else (230, 60, 40)
            ImageDraw.Draw(im).line(list(zip(xs, ys)) + [(xs[0], ys[0])], fill=col, width=max(2, int(2.5 / sc)))
        im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))))
        x, y = (i % cols) * tile, (i // cols) * (tile + 24)
        sheet.paste(im, (x, y + 24))
        label = (f"{rec['image']}: {rec['diameter_nm']:.1f} nm, AR {rec['aspect_ratio']:.2f}" if ok
                 else f"{rec['image']}: failed")
        d.text((x + 4, y + 6), label, fill=(0, 110, 50) if rec.get("include") == "yes" else (170, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
CSV_FIELDS = ["group", "image", "include", "note", "diameter_nm", "circle_diameter_nm",
              "circle_offset_nm", "major_nm", "minor_nm",
              "aspect_ratio", "circularity", "solidity", "leaflet_sep_nm", "ring_score", "visible_fraction",
              "centre_x_px", "centre_y_px", "width_px", "height_px", "hint_dmin_nm", "hint_dmax_nm", "path"]


def circle_offset_limit(d_eq: float, P: Params, frac: float) -> float:
    """Largest tolerable disagreement between the traced outline and the circle.

    `frac` of the diameter, but never less than a few steps of the
    centre/radius search grid, so that small vesicles are not flagged for
    what is only the quantisation of that search.
    """
    return max(frac * d_eq, 2.5 * P.search_px)


def _read_hints(path):
    """CSV with columns group,image,dmin_nm,dmax_nm (group may be empty / '.' for top-level images)."""
    hints = {}
    if not path:
        return hints
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = ((r.get("group") or ".").strip(), r["image"].strip())
            fv = lambda k: float(r[k]) if r.get(k, "").strip() else None
            hints[key] = (fv("dmin_nm"), fv("dmax_nm"))
    return hints


def _worker(job):
    path, pdict, dmin, dmax = job
    try:
        return measure_image(path, Params(**pdict), dmin, dmax)
    except Exception as e:  # keep going on bad images
        return {"error": f"{type(e).__name__}: {e}"}


def cmd_measure(args):
    root = Path(args.input).resolve()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    P = Params(pixel_size=args.pixel_size, min_diameter=args.min_diameter, max_diameter=args.max_diameter,
               mask_carbon=not args.no_carbon_mask)
    files = find_images(root, args.recursive)
    if not files:
        sys.exit(f"no images found in {root}" + ("" if args.recursive else " (use --recursive for subfolders)"))
    hints = _read_hints(args.hints)
    jobs, meta = [], []
    for f in files:
        rel = f.relative_to(root)
        group = str(rel.parent).replace(os.sep, "/") if str(rel.parent) != "." else "."
        image = rel.name
        dmin, dmax = hints.get((group, image), (None, None))
        jobs.append((str(f), asdict(P), dmin, dmax))
        meta.append((group, image, str(f), dmin, dmax))
    print(f"measuring {len(files)} images with {args.jobs} worker(s), pixel size {P.pixel_size} nm/px ...",
          file=sys.stderr)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            results = list(ex.map(_worker, jobs))
    else:
        results = [_worker(j) for j in jobs]

    rows, contours = [], {}
    for (group, image, path, dmin, dmax), res in zip(meta, results):
        row = dict(group=group, image=image, path=path, hint_dmin_nm=dmin or "", hint_dmax_nm=dmax or "")
        if "error" in res:
            row.update(include="no", note=f"failed: {res['error']}")
        else:
            contours[f"{group}/{image}"] = res.pop("contour")
            row.update(res)
            # The traced outline and the independently detected circle must
            # agree. They disagree when the trace could not follow the
            # membrane -- above all on elongated vesicles, where the trace
            # stays near-circular, the reported aspect ratio is pulled back
            # towards 1 and the diameter can be wrong by many nanometres.
            # Without this check such a vesicle passes the aspect-ratio test
            # and is included silently.
            off_limit = circle_offset_limit(res["diameter_nm"], P, args.max_circle_offset)
            shape_ok = res["circle_offset_nm"] <= off_limit
            auto_ok = (res["aspect_ratio"] <= args.max_aspect
                       and res["visible_fraction"] >= 0.8 and shape_ok)
            row["include"] = "yes" if auto_ok else "no"
            notes = []
            if res["aspect_ratio"] > args.max_aspect:
                notes.append(f"aspect ratio > {args.max_aspect}")
            if res["visible_fraction"] < 0.8:
                notes.append("membrane partly masked/outside image")
            if not shape_ok:
                notes.append(f"outline disagrees with the detected circle by "
                             f"{res['circle_offset_nm']:.1f} nm "
                             f"(limit {off_limit:.1f}); trace may not have "
                             f"followed the membrane -- check the review sheet")
            if dmin or dmax:
                notes.append("size hint used")
            row["note"] = "; ".join(notes)
        rows.append(row)
        status = (f"{row['diameter_nm']:7.1f} nm  AR {row['aspect_ratio']:.2f}" if "error" not in res
                  else row["note"])
        print(f"  {group}/{image}: {status}", file=sys.stderr)

    with open(out / "measurements.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(out / "contours.json", "w") as fh:
        json.dump(dict(pixel_size_nm=P.pixel_size, version=__version__, contours=contours), fh)

    # review sheets per group (+ per-image overlays on request)
    by_group = {}
    for r in rows:
        rec = dict(r)
        rec["contour"] = contours.get(f"{r['group']}/{r['image']}")
        by_group.setdefault(r["group"], []).append((r["path"], rec))
    for g, entries in by_group.items():
        name = "review_" + (g.replace("/", "_") if g != "." else "images") + ".png"
        review_sheet(entries, out / name, P.pixel_size)
        if args.overlays:
            for path, rec in entries:
                draw_overlay(path, rec, P.pixel_size, out / "overlays" / g / (Path(rec["image"]).stem + ".png"))
    print(f"\nwrote {out/'measurements.csv'}, contours.json and {len(by_group)} review sheet(s) to {out}",
          file=sys.stderr)
    print("Next: check the review sheets, set include=yes/no (and a note) in measurements.csv, "
          "then run `summarize`.", file=sys.stderr)


def _load_included(csv_path, group_by):
    groups = {}
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("include", "").strip().lower() not in ("yes", "y", "1", "true"):
                continue
            if not r.get("diameter_nm"):
                continue
            if group_by == "all":
                key = "all"
            elif group_by.startswith("level"):
                parts = r["group"].split("/")
                n = int(group_by[5:])
                key = "/".join(parts[:n])
            else:
                key = r["group"]
            groups.setdefault(key, []).append(float(r["diameter_nm"]))
    return {k: np.array(v) for k, v in groups.items()}


def describe(d: np.ndarray) -> dict:
    mean, sd = d.mean(), (d.std(ddof=1) if len(d) > 1 else float("nan"))
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return dict(n=len(d), median_nm=med, q1_nm=q1, q3_nm=q3, mean_nm=mean, sd_nm=sd,
                min_nm=d.min(), max_nm=d.max(), pd_percent=100 * sd / mean, pdi=(sd / mean) ** 2)


def cmd_summarize(args):
    from scipy import stats
    groups = _load_included(args.csv, args.group_by)
    if not groups:
        sys.exit("no included vesicles in the CSV")
    keys = sorted(groups, key=natural_key)
    table = [dict(group=k, **describe(groups[k])) for k in keys]
    cols = list(table[0].keys())
    print("\t".join(cols))
    for t in table:
        print("\t".join(str(t[c]) if isinstance(t[c], (str, int)) else f"{t[c]:.3g}" for c in cols))
    if args.output:
        with open(args.output, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(table)
    if len(keys) > 1:
        print("\nTwo-sided Mann-Whitney U tests (no multiple-comparison correction):")
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = groups[keys[i]], groups[keys[j]]
                if len(a) > 1 and len(b) > 1:
                    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
                    print(f"  {keys[i]}  vs  {keys[j]}:  p = {p:.3g}")
        if len(keys) > 2 and all(len(groups[k]) > 1 for k in keys):
            print(f"Kruskal-Wallis across all groups: p = {stats.kruskal(*[groups[k] for k in keys]).pvalue:.3g}")
    print("\n%PD = SD/mean x 100; PDI = (SD/mean)^2 (number-weighted; not comparable 1:1 with DLS).",
          file=sys.stderr)


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = _load_included(args.csv, args.group_by)
    keys = sorted(groups, key=natural_key)
    fig, ax = plt.subplots(figsize=(max(4, 1.3 * len(keys) + 1.5), 4.2), dpi=200)
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys):
        v = groups[k]
        ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, medianprops=dict(color="black"))
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=10, alpha=0.8, zorder=3)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{k}\nn={len(groups[k])}" for k in keys], fontsize=7, rotation=0)
    ax.set_ylabel("Diameter, bilayer midline (nm)")
    ax.set_ylim(bottom=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.output)
    print(f"wrote {args.output}", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="vesicle_sizer", description=__doc__.split("Commands")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="measure vesicles in a folder of image crops")
    m.add_argument("input", help="folder of image crops (one vesicle per image)")
    m.add_argument("-o", "--output", required=True, help="output folder")
    m.add_argument("-p", "--pixel-size", type=float, required=True, help="nm per pixel of the images")
    m.add_argument("-r", "--recursive", action="store_true",
                   help="include subfolders; each subfolder path becomes the 'group'")
    m.add_argument("--hints", help="CSV group,image,dmin_nm,dmax_nm to restrict the diameter search per image")
    m.add_argument("--min-diameter", type=float, default=20.0, help="smallest diameter searched, nm (default 20)")
    m.add_argument("--max-diameter", type=float, default=None, help="largest diameter searched, nm (default: crop)")
    m.add_argument("--max-aspect", type=float, default=1.16,
                   help="aspect ratio above which include is pre-set to 'no' (default 1.16)")
    m.add_argument("--max-circle-offset", type=float, default=0.03,
                   help="largest tolerable disagreement between the traced "
                        "outline and the detected circle, as a fraction of the "
                        "diameter, above which include is pre-set to 'no' "
                        "(default 0.03)")
    m.add_argument("--no-carbon-mask", action="store_true", help="do not mask carbon edges / dense particles")
    m.add_argument("--overlays", action="store_true", help="also save one annotated PNG per image")
    m.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel workers")
    m.set_defaults(func=cmd_measure)

    s = sub.add_parser("summarize", help="statistics of the included vesicles per group")
    s.add_argument("csv", help="measurements.csv (after review)")
    s.add_argument("-g", "--group-by", default="group",
                   help="'group' (full subfolder path, default), 'levelN' (first N folder levels) or 'all'")
    s.add_argument("-o", "--output", help="write the summary table to this CSV")
    s.set_defaults(func=cmd_summarize)

    pl = sub.add_parser("plot", help="box plot of the included diameters per group")
    pl.add_argument("csv")
    pl.add_argument("-g", "--group-by", default="group")
    pl.add_argument("-o", "--output", default="diameters_boxplot.png")
    pl.set_defaults(func=cmd_plot)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
