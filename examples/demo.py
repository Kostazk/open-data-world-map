"""A small world map in the Winkel Tripel projection: coasts with engraved water-lines, and city names that find their
own places.  Writes examples/out/demo.pdf and demo.png, then reads the PDF back and checks every letter.

    python examples/demo.py

The land and cities are Natural Earth's 1:110m data (public domain); the type is Alegreya (SIL OFL)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import shapefile
from shapely import transform
from shapely.geometry import Point, Polygon, shape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mapkit import labels as L, projections as P, waterlines as W  # noqa: E402

WIDTH_MM, MARGIN_MM, R = 300.0, 8.0, 10.0      # map width, margin, mask pixels per mm
PT = 72 / 25.4
INK, SEA, LAND, LINE, PAPER = (.13, .13, .15), (.86, .92, .95), (.96, .95, .92), (.25, .42, .55), (1, 1, 1)
SIZES = ((0, 7.0), (2, 6.0), (99, 5.0))        # Natural Earth scalerank up to -> type size, pt

xmax = float(P.winkel_tripel(180.0, 0.0)[0])
ymax = float(P.winkel_tripel(0.0, 90.0)[1])
K = WIDTH_MM * PT / (2 * xmax)
PAGE_W, PAGE_H = (WIDTH_MM + 2 * MARGIN_MM) * PT, 2 * ymax * K + 2 * MARGIN_MM * PT


def page_xy(lon, lat):
    x, y = P.winkel_tripel(np.asarray(lon, float), np.asarray(lat, float))
    return x * K + PAGE_W / 2, PAGE_H / 2 - y * K


def outline():
    a = np.linspace(-90, 90, 181)
    top = np.linspace(-180, 180, 361)
    lon = np.r_[np.full(181, -180.0), top, np.full(181, 180.0), top[::-1]]
    lat = np.r_[a, np.full(361, 90.0), a[::-1], np.full(361, -90.0)]
    return Polygon(np.c_[page_xy(lon, lat)])


def rings(g):
    for p in getattr(g, "geoms", [g]):
        yield [np.asarray(r.coords)[:, :2] for r in (p.exterior, *p.interiors)]


def draw(page, polys, fill=None, color=None, width=0.0):
    s = page.new_shape()
    for g in polys:
        for rr in rings(g):
            for r in rr:
                s.draw_polyline([pymupdf.Point(*q) for q in r])
            s.finish(fill=fill, color=color, width=width, even_odd=True, closePath=True)
    s.commit()


def main():
    oval = outline()
    data = HERE / "data"
    land = [transform(shape(s.__geo_interface__).segmentize(1.0), page_xy, interleaved=False)
            for s in shapefile.Reader(str(data / "ne_110m_land.shp")).shapes()]

    # the cities, the most important first: every dot is reserved before any name is placed
    ts = L.Typesetter({"text": HERE / "font" / "Alegreya-Medium.ttf"})
    occ = L.Occupancy(PAGE_W, PAGE_H)
    inside = np.zeros_like(occ.occ)
    cv2.fillPoly(inside, [np.round(np.asarray(oval.exterior.coords) * occ.K).astype(np.int32)], 1)
    occ.inside = inside
    cities = [r.as_dict() for r in shapefile.Reader(str(data / "ne_110m_populated_places_simple.shp"), encoding="utf8").records()]
    cities.sort(key=lambda r: (r["scalerank"], -r["pop_max"]))
    dots = []
    for r in cities:
        x, y = map(float, page_xy(r["longitude"], r["latitude"]))
        dots.append((x, y))
        occ.add(Point(x, y).buffer(1.3))
    placed, left_out = [], []
    for i, (r, (x, y)) in enumerate(zip(cities, dots)):
        name = L.tidy_spaces(r["name"])
        size = next(s for k, s in SIZES if r["scalerank"] <= k)
        lab = L.Label(name, "text", size, "ink", "city", f"ne_110m_populated_places_simple:{i}", name)
        (placed if L.place(lab, x, y, 2.2, ts, occ) else left_out).append(lab)

    # water-lines, on masks of R pixels per mm, broken round the type and the dots
    q = R / PT                                 # mask pixels per pt
    shp = (int(np.ceil(PAGE_H * q)), int(np.ceil(PAGE_W * q)))
    px = lambda r: np.round(np.asarray(r) * q).astype(np.int32)  # noqa: E731
    coast, sea, keep = (np.zeros(shp, np.uint8) for _ in range(3))
    cv2.fillPoly(sea, [px(oval.exterior.coords)], 1)
    sea = cv2.erode(sea, np.ones((7, 7), np.uint8))
    for g in land:
        for rr in rings(g):
            cv2.fillPoly(coast, [px(r) for r in rr], 1)
    sea[coast > 0] = 0
    for lab in placed:
        cv2.fillPoly(keep, [px(lab.poly.exterior.coords)], 1)
    for x, y in dots:
        cv2.circle(keep, (int(x * q), int(y * q)), int(1.6 * q), 1, -1)
    lines, _ = W.engrave(coast, sea, keep, R, {"n": 4}, log=lambda *a: None)

    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    draw(page, [oval], fill=SEA)
    draw(page, land, fill=LAND, color=LINE, width=0.35)
    over = pymupdf.open("pdf", W.pdf_page(lines, lambda x, y: (x / q, y / q), PAGE_W, PAGE_H, LINE, {"n": 4}))
    page.show_pdf_page(page.rect, over, 0)
    draw(page, [oval], color=INK, width=0.7)
    for x, y in dots:
        page.draw_circle((x, y), 1.0, color=INK, fill=PAPER, width=0.45)
    L.write_labels(page, placed, ts, {"ink": INK})

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    pdf, _ = L.fix_widths(doc.tobytes(garbage=3, deflate=True))
    (out / "demo.pdf").write_bytes(pdf)
    page = pymupdf.open("pdf", pdf)[0]
    page.get_pixmap(dpi=200).save(out / "demo.png")
    chk, names = L.verify_labels(page, placed, ts), L.check_strings(placed, ts)
    print(f"{len(placed)} of {len(cities)} names placed; {len(left_out)} found no free place")
    print(f"{chk['glyphs_expected']} letters checked in the PDF: {chk['missing']} missing or moved, {chk['unexpected']} unexpected")
    return 0 if chk["ok"] and names["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
