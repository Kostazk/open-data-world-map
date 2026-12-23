"""python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapkit import currents, labels as L, projections as P, sea_ice, waterlines as W  # noqa: E402,F401

FONT = {"text": ROOT / "examples" / "font" / "Alegreya-Medium.ttf"}


class Projections(unittest.TestCase):
    def test_there_and_back(self):
        lon, lat = map(np.ravel, np.meshgrid(np.arange(-170, 171, 20.0), np.arange(-80, 81, 10.0)))
        for name, f in P.FORWARD.items():
            lo, la = P.inverse(name, *f(lon, lat))
            self.assertLess(max(np.abs(lo - lon).max(), np.abs(la - lat).max()), 1e-6, name)


class Labels(unittest.TestCase):
    def setUp(self):
        self.ts, self.occ = L.Typesetter(FONT), L.Occupancy(200, 100)

    def label(self, text="Example"):
        return L.Label(text, "text", 8.0, "ink", "city", "test:0", text)

    def test_names_never_overlap(self):
        placed = [b for b in (self.label(t) for t in ("First", "Second", "Third", "Fourth"))
                  if L.place(b, 100, 50, 2.5, self.ts, self.occ)]
        self.assertGreaterEqual(len(placed), 2)
        for i, a in enumerate(placed):
            for b in placed[i + 1:]:
                self.assertLess(a.poly.intersection(b.poly).area, 1.0)

    def test_no_room(self):
        self.occ.add(box(1, 1, 199, 99))
        self.assertFalse(L.place(self.label(), 100, 50, 2.5, self.ts, self.occ))

    def check(self, change=lambda lab: None):
        lab = self.label()
        self.assertTrue(L.place(lab, 100, 50, 2.5, self.ts, self.occ))
        doc = pymupdf.open()
        L.write_labels(doc.new_page(width=200, height=100), [lab], self.ts, {"ink": (0, 0, 0)})
        change(lab)
        page = pymupdf.open("pdf", L.fix_widths(doc.tobytes())[0])[0]
        return L.verify_labels(page, [lab], self.ts)

    def test_check_passes_a_good_page(self):
        self.assertTrue(self.check()["ok"])

    def test_check_finds_an_overlap(self):
        lab = self.label()
        L.place(lab, 100, 50, 2.5, self.ts, self.occ)
        doc = pymupdf.open()
        L.write_labels(doc.new_page(width=200, height=100), [lab], self.ts, {"ink": (0, 0, 0)})
        page = pymupdf.open("pdf", L.fix_widths(doc.tobytes())[0])[0]
        far, near = [(0, 0, 5, 5)], [(lab.cx - 2, lab.cy - 2, lab.cx + 2, lab.cy + 2)]
        self.assertTrue(L.verify_labels(page, [lab], self.ts, master_boxes=far)["ok"])
        self.assertFalse(L.verify_labels(page, [lab], self.ts, master_boxes=near)["ok"])

    def test_check_finds_a_moved_letter(self):
        def move(lab):
            c, x, y, f, s = lab.glyphs[3]
            lab.glyphs[3] = (c, x + 0.5, y, f, s)
        self.assertEqual(self.check(move)["missing"], 1)

    def test_check_finds_a_wrong_letter(self):
        def swap(lab):
            _, x, y, f, s = lab.glyphs[3]
            lab.glyphs[3] = ("z", x, y, f, s)
        r = self.check(swap)
        self.assertEqual((r["missing"], r["unexpected"]), (1, 1))


class Waterlines(unittest.TestCase):
    def test_lines_keep_their_distance_and_break_at_type(self):
        coast = np.zeros((400, 400), np.uint8)
        yy, xx = np.mgrid[:400, :400]
        rad = np.hypot(xx - 200, yy - 200)
        coast[rad < 100] = 1
        keep = np.zeros_like(coast)
        keep[190:210, 300:] = 1
        lines, _ = W.engrave(coast, 1 - coast, keep, 10.0, log=lambda *a: None)
        for (_, pieces), d in zip(lines, W.levels(W.DEFAULTS)):
            self.assertTrue(pieces)
            q = np.concatenate(pieces)
            r = np.hypot(q[:, 0] - 200, q[:, 1] - 200)
            self.assertLess(np.abs(r - (100 + 10 * d)).max(), 1.5)
            self.assertFalse(((q[:, 0] > 301) & (q[:, 1] > 191) & (q[:, 1] < 208)).any())


if __name__ == "__main__":
    unittest.main()
