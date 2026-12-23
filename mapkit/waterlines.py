"""Engraved water-lines, as vectors.

The look of the hand-engraved maps of the nineteenth century: fine lines parallel to every coast, close together at
the shore and wider apart outward (each gap a fixed ratio wider than the last), each line smoother than the one
inside it, lines from neighbouring coasts running together across straits and between islands, small islands
ringed by fewer lines than large ones, and every line broken where it would cross lettering or a symbol (as the
engraver left the plate clear for the letters).

engrave() works on masks of one pixel grid (R px per mm): coast (1 where the lines start), water (1 where lines may be
drawn) and keep (1 where lettering and symbols are, already widened by the gap).  Each line is a level set of the
distance to the coast, after a Gaussian blur of that distance that grows with the line's distance (this rounds the inner
corners that a plain offset leaves sharp); the traced level sets are moved onto the exact level with a Newton step on the
blurred field and lightly smoothed along their length.  engrave_vector() does the same from vector shapes."""
from __future__ import annotations

import math

import cv2
import numpy as np

DEFAULTS = {
    "n": 6,                 # lines off the largest coasts
    "first_mm": 0.30,       # first line from the coast
    "gap_mm": 0.30,         # first gap; each next gap is `ratio` times wider
    "ratio": 1.25,
    "reach": [0.4, 1.2],    # an island of area A mm^2 carries lines out to a + b * sqrt(A / pi) mm
    "smooth": [0.10, 0.20], # blur of the distance field for a line at d mm: a + b * d mm
    "min_run_mm": 0.8,      # shorter pieces are left out
    "width_pt": [0.25, 0.15],     # first and last line
    "opacity": [0.9, 0.5],
}


def levels(P):
    d, g, out = P["first_mm"], P["gap_mm"], []
    for _ in range(P["n"]):
        out.append(d)
        d += g
        g *= P["ratio"]
    return out


def engrave_vector(coast, clip, keep, unit, P=None):
    """The same lines built from vector geometry, for the small maps in the margin (the polar insets).  coast, clip
    and keep are shapely geometries in page units, `unit` page units to the mm.  Each line is the outline of the
    coast grown by d mm, closed by a radius that grows with d (the raster version's blur, which rounds the bays
    of the outer lines), from the islands whose reach is at least d.  Returns [(level, [LineString, ...]), ...]."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    P = {**DEFAULTS, **(P or {})}
    polys = [g for g in getattr(coast, "geoms", [coast]) if isinstance(g, Polygon) and g.area > 0]
    reach = [P["reach"][0] + P["reach"][1] * math.sqrt(g.area / unit ** 2 / math.pi) for g in polys]
    land = coast.buffer(0.05 * unit)
    out = []
    for i, d in enumerate(levels(P)):
        ds = [g for g, r in zip(polys, reach) if r >= d]
        if not ds:
            break
        s = 1.5 * (P["smooth"][0] + P["smooth"][1] * d) * unit
        reg = unary_union([g.buffer(d * unit, quad_segs=12) for g in ds]).buffer(s, quad_segs=12).buffer(-s, quad_segs=12)
        ln = reg.boundary.intersection(clip).difference(keep).difference(land)
        parts = [g for g in getattr(ln, "geoms", [ln]) if g.geom_type == "LineString" and g.length >= P["min_run_mm"] * unit]
        out.append((i, [g.simplify(0.01 * unit) for g in parts]))
    return out


def _bilinear(f, x, y):
    h, w = f.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    a = f[y0, x0] * (1 - fx) + f[y0, x0 + 1] * fx
    b = f[y0 + 1, x0] * (1 - fx) + f[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def _smooth_closed(p, sig):
    if sig <= 0 or len(p) < 8:
        return p
    r = int(math.ceil(3 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    k /= k.sum()
    pad = np.concatenate([p[-r:], p, p[:r]], 0)
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(2)], 1)


def _runs(ok):
    """Index runs of True in a closed sequence: [(start, stop)] with stop exclusive, wrapping allowed."""
    n = len(ok)
    if ok.all():
        return [(0, n, True)]
    if not ok.any():
        return []
    # rotate so the sequence starts on a False
    s = int(np.argmin(ok))
    rot = np.roll(ok, -s)
    d = np.diff(np.r_[0, rot.astype(np.int8), 0])
    starts, stops = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [((a + s) % n, (b + s) % n if (b + s) % n else n, False) for a, b in zip(starts, stops)]


def engrave(coast, water, keep, R, P=None, log=print):
    """Returns [(level index, [Nx2 float arrays in pixel coordinates])]."""
    P = {**DEFAULTS, **(P or {})}
    ds = levels(P)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(coast.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64) / R ** 2
    reach = P["reach"][0] + P["reach"][1] * np.sqrt(area / math.pi)
    reach[0] = -1.0  # background
    ok_mask = (water > 0) & (keep == 0)
    out, stat = [], []
    for i, d in enumerate(ds):
        src = (reach >= d).astype(np.uint8)[lab]
        dist = cv2.distanceTransform((1 - src).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        sig = (P["smooth"][0] + P["smooth"][1] * d) * R
        f = cv2.GaussianBlur(dist, (0, 0), sig)
        lev = d * R
        inside = (f < lev).astype(np.uint8)
        conts, _ = cv2.findContours(inside, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        pieces, npts = [], 0
        for c in conts:
            if len(c) < 6:
                continue
            p = c[:, 0, :].astype(np.float64)
            for _ in range(2):  # Newton steps onto the level set of the blurred distance
                v = _bilinear(f, p[:, 0], p[:, 1])
                gx = _bilinear(f, p[:, 0] + 0.5, p[:, 1]) - _bilinear(f, p[:, 0] - 0.5, p[:, 1])
                gy = _bilinear(f, p[:, 0], p[:, 1] + 0.5) - _bilinear(f, p[:, 0], p[:, 1] - 0.5)
                g2 = np.maximum(gx * gx + gy * gy, 1e-4)
                step = np.clip((v - lev) / g2, -1.0, 1.0)
                p = p - np.c_[step * gx, step * gy]
            p = _smooth_closed(p, 1.2)
            xi = np.clip(np.round(p[:, 0]).astype(np.int64), 0, ok_mask.shape[1] - 1)
            yi = np.clip(np.round(p[:, 1]).astype(np.int64), 0, ok_mask.shape[0] - 1)
            ok = ok_mask[yi, xi]
            for a, b, closed in _runs(ok):
                q = p[a:b] if a < b else np.concatenate([p[a:], p[:b]], 0)
                if closed:
                    q = np.concatenate([q, q[:1]], 0)
                if len(q) < 2 or np.hypot(*np.diff(q, axis=0).T).sum() < P["min_run_mm"] * R:
                    continue
                q = cv2.approxPolyDP(q.astype(np.float32).reshape(-1, 1, 2), 0.08, False)[:, 0, :].astype(np.float64)
                pieces.append(q)
                npts += len(q)
        out.append((i, pieces))
        stat.append((round(d, 2), len(pieces), npts))
        log(f"  water-line {i + 1} at {d:.2f} mm: {len(pieces)} pieces, {npts} points")
    return out, stat


def pdf_page(lines, to_canvas, W, H, color, P=None):
    """One page W x H pt: the lines, the first widest and darkest.  to_canvas maps pixel (x, y) arrays to canvas
    pt (y down)."""
    import pikepdf
    P = {**DEFAULTS, **(P or {})}
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(W, H))
    page = pdf.pages[0]
    gs, ops = {}, []
    nl = max(len(lines) - 1, 1)
    r, g, b = color
    for i, pieces in lines:
        t = i / nl
        w = P["width_pt"][0] + (P["width_pt"][1] - P["width_pt"][0]) * t
        a = P["opacity"][0] + (P["opacity"][1] - P["opacity"][0]) * t
        gs[f"/W{i}"] = pikepdf.Dictionary(Type=pikepdf.Name.ExtGState, CA=round(a, 3))
        buf = [f"q /W{i} gs {w:.3f} w 1 J 1 j {r:.4f} {g:.4f} {b:.4f} RG"]
        for q in pieces:
            x, y = to_canvas(q[:, 0], q[:, 1])
            y = H - y
            seg = np.char.add(np.char.add(np.char.mod("%.2f", x), " "), np.char.mod("%.2f", y))
            buf.append(seg[0] + " m " + " l ".join(seg[1:]) + " l S")
        buf.append("Q")
        ops.append("\n".join(buf))
    page.obj.Resources = pikepdf.Dictionary(ExtGState=pikepdf.Dictionary(gs))
    page.obj.Contents = pdf.make_stream("\n".join(ops).encode("ascii"))
    import io
    bio = io.BytesIO()
    pdf.save(bio, compress_streams=True)
    return bio.getvalue()
