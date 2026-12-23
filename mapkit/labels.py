"""Names on the map: setting them, finding each a free place, and checking the finished page letter by letter.

The order of work: make an Occupancy the size of the page and add every symbol to it; take the places in order of
importance and call place(), which tries the usual positions round the dot and takes the first free one; write the
labels with write_labels(); save the PDF through fix_widths(); then open it again and run verify_labels(), which reads
the type back from the page and compares every letter's character and position with what was meant."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf
from shapely import affinity, transform
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

# PyMuPDF reports these for '-', ' ' and the middle dot
HYPHENS = {"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u2219": "\u00b7"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    for a, b in (("ø", "o"), ("Ø", "O"), ("ł", "l"), ("Ł", "L"), ("ß", "SS"), ("ı", "i"), ("’", "'"), ("ʻ", "'")):
        s = s.replace(a, b)
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def tidy_spaces(s):
    """A source name's spacing as printed: no doubled spaces, no space before a full stop or comma
    (Natural Earth's 'ELLESMERE  ISLAND' and 'Kopet Dag Mts .').  Letters are never changed."""
    if not s:
        return s
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s{2,}", " ", s)).strip()


@dataclass
class Label:
    text: str
    font: str
    size: float
    color: str            # palette key
    kind: str             # class, for the checks and masks
    source: str           # "dataset:record id"
    expected: str         # the string re-derived from the source record
    cx: float = 0.0
    cy: float = 0.0
    angle: float = 0.0    # degrees, counter-clockwise as seen on the page
    tracking: float = 0.0 # em
    lines: list = field(default_factory=list)  # [(text, font, size, dy)] for multi-line labels
    glyphs: list = field(default_factory=list)  # [(char, x, y, font, size)] page pt, unrotated about (cx, cy)
    poly: object = None
    light: bool = False   # mid-tone ink (needs the lighter knock-out ground)


class Typesetter:
    """Sets labels in the given fonts: {key: path of a TrueType or OpenType file}."""

    def __init__(self, fonts):
        self.fonts = {k: pymupdf.Font(fontfile=str(v)) for k, v in fonts.items()}

    def covered(self, text, font):
        f = self.fonts[font]
        return all(f.has_glyph(ord(c)) or c == " " for c in text)

    def adv(self, ch, font, size):
        return self.fonts[font].text_length(ch, fontsize=size)

    def layout(self, lab: Label, cx, cy, angle=0.0, pad=0.45):
        """Glyph positions (unrotated, about the label centre) and the rotated footprint."""
        # tracking in whole thousandths of an em: PyMuPDF writes a run of glyphs as one TJ array whose spacing is
        # rounded to 1/1000 em, so any finer tracking would drift along a long line
        lab.tracking = round(float(lab.tracking), 3)
        rows = lab.lines or [(lab.text, lab.font, lab.size, 0.0)]
        glyphs, w_max, top, bot = [], 0.0, 1e9, -1e9
        widths = []
        for text, font, size, dy in rows:
            tr = lab.tracking * size
            w = sum(self.adv(c, font, size) for c in text) + tr * max(len(text) - 1, 0)
            widths.append(w)
            w_max = max(w_max, w)
            caps = text.upper() == text
            top = min(top, dy - 0.70 * size)
            bot = max(bot, dy + (0.05 if caps else 0.22) * size)
        ymid = (top + bot) / 2
        for (text, font, size, dy), w in zip(rows, widths):
            tr = lab.tracking * size
            x = cx - w / 2
            for c in text:
                glyphs.append((c, x, cy + dy - ymid, font, size))
                x += self.adv(c, font, size) + tr
        hw, hh = w_max / 2 + pad, (bot - top) / 2 + pad
        poly = Polygon([(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)])
        angle = 0.0 if abs(angle) < 1.0 else round(float(angle), 1)
        if angle:
            poly = affinity.rotate(poly, -angle, origin=(cx, cy))  # y-down page: negative = CCW on screen
        lab.cx, lab.cy, lab.angle, lab.glyphs, lab.poly = cx, cy, angle, glyphs, poly
        return lab


def town_candidates(x, y, off, w, size):
    """Label positions around a town dot, in order of preference: right, left, above, below, the four
    corners, then the same set nudged half a line up or down (12 + 4 positions)."""
    up, dn = 0.52 * size + off * 0.5, 0.56 * size + off * 0.5
    base = [(x + off + w / 2, y), (x - off - w / 2, y), (x, y - off - up), (x, y + off + dn),
            (x + off * 0.7 + w / 2, y - up), (x + off * 0.7 + w / 2, y + dn),
            (x - off * 0.7 - w / 2, y - up), (x - off * 0.7 - w / 2, y + dn)]
    more = [(x + off + w / 2, y - 0.3 * size), (x + off + w / 2, y + 0.3 * size),
            (x - off - w / 2, y - 0.3 * size), (x - off - w / 2, y + 0.3 * size),
            (x + w * 0.3, y - off - up), (x - w * 0.3, y - off - up), (x + w * 0.3, y + off + dn), (x - w * 0.3, y + off + dn)]
    return [(a, b, 0) for a, b in base + more]


class Occupancy:
    """What is already printed, as a bitmap at K px per pt: a name may stand only where nothing else does."""
    K = 4.0

    def __init__(self, w, h):
        self.w, self.h = int(math.ceil(w * self.K)), int(math.ceil(h * self.K))
        self.occ = np.zeros((self.h, self.w), np.uint8)
        self.water = None
        self.inside = None
        self.res = None  # temporary reservations, checked but never written to occ
        self.lead = None  # leader lines: they block names, but a dot may sit at a leader's tip

    def _poly_px(self, poly):
        return [np.round(np.asarray(poly.exterior.coords) * self.K).astype(np.int32)]

    def _window(self, poly):
        x0, y0, x1, y1 = poly.bounds
        X0, Y0 = max(int(x0 * self.K) - 1, 0), max(int(y0 * self.K) - 1, 0)
        X1, Y1 = min(int(x1 * self.K) + 2, self.w), min(int(y1 * self.K) + 2, self.h)
        return X0, Y0, X1, Y1

    def mask_of(self, poly):
        X0, Y0, X1, Y1 = self._window(poly)
        if X1 <= X0 or Y1 <= Y0:
            return None, (X0, Y0, X1, Y1)
        m = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        pts = [p - np.array([X0, Y0], np.int32) for p in self._poly_px(poly)]
        cv2.fillPoly(m, pts, 1)
        return m, (X0, Y0, X1, Y1)

    def free(self, poly, dot=False):
        m, (X0, Y0, X1, Y1) = self.mask_of(poly)
        if m is None or X0 <= 0 or Y0 <= 0 or X1 >= self.w or Y1 >= self.h:
            return False
        if self.inside is not None and (m & (1 - self.inside[Y0:Y1, X0:X1])).any():
            return False
        if self.res is not None and (m & self.res[Y0:Y1, X0:X1]).any():
            return False
        if self.lead is not None and not dot and (m & self.lead[Y0:Y1, X0:X1]).any():
            return False
        return not (m & self.occ[Y0:Y1, X0:X1]).any()

    def water_frac(self, poly):
        m, (X0, Y0, X1, Y1) = self.mask_of(poly)
        if m is None or m.sum() == 0:
            return 0.0
        return float((m & self.water[Y0:Y1, X0:X1]).sum()) / float(m.sum())

    def add(self, poly):
        m, (X0, Y0, X1, Y1) = self.mask_of(poly)
        if m is not None:
            self.occ[Y0:Y1, X0:X1] |= m

    def add_rect(self, x0, y0, x1, y1):
        X0, Y0 = max(int(x0 * self.K), 0), max(int(y0 * self.K), 0)
        X1, Y1 = min(int(math.ceil(x1 * self.K)), self.w), min(int(math.ceil(y1 * self.K)), self.h)
        if X1 > X0 and Y1 > Y0:
            self.occ[Y0:Y1, X0:X1] = 1


def place(lab, x, y, off, ts, occ, ok=lambda poly: True):
    """Set lab at the first free position round the dot at (x, y); False if there is none.  off: the gap between the
    dot's centre and the name (pt).  ok: a further test of the name's footprint, e.g. "on the right side of a border"."""
    w = sum(ts.adv(c, lab.font, lab.size) for c in lab.text) + lab.tracking * lab.size * max(len(lab.text) - 1, 0)
    for cx, cy, angle in town_candidates(x, y, off, w, lab.size):
        ts.layout(lab, cx, cy, angle)
        if occ.free(lab.poly) and ok(lab.poly):
            occ.add(lab.poly)
            return True
    return False


def fix_widths(data):
    """PDF bytes with each embedded TrueType CID font's /W widths taken from the font's own advance widths.  MuPDF
    writes /W by truncating its float advances (Alegreya Medium 'o': 506 units, read as 505.99998, written as 505), and
    in a run of glyphs set as one TJ array every glyph after such a letter then lands 1/1000 em short: 0.08 pt by the
    end of a long line (found by the letter-by-letter check).  Returns (bytes, fonts fixed)."""
    import io
    import pikepdf
    from fontTools.ttLib import TTFont
    pdf = pikepdf.open(io.BytesIO(data))
    n = 0
    for obj in pdf.objects:
        if not isinstance(obj, pikepdf.Dictionary) or obj.get("/Subtype") != pikepdf.Name.CIDFontType2:
            continue
        if obj.get("/CIDToGIDMap", pikepdf.Name.Identity) != pikepdf.Name.Identity:
            continue
        ff = obj.FontDescriptor.get("/FontFile2")
        if ff is None:
            continue
        tt = TTFont(io.BytesIO(ff.read_bytes()), lazy=True)
        upm, hm = tt["head"].unitsPerEm, tt["hmtx"]
        ws = []
        for g in tt.getGlyphOrder():
            w = hm[g][0] * 1000 / upm
            ws.append(int(w) if float(w).is_integer() else round(w, 3))
        obj.W = pikepdf.Array([0, pikepdf.Array(ws)])
        n += 1
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue(), n


def write_labels(page, labels, ts, colors, mode="color"):
    """mode 'color': in their inks; 'mask': all in black; 'light': only mid-tone inks, in black."""
    plain = {}
    for lab in labels:
        if mode == "light" and not lab.light:
            continue
        col = colors[lab.color] if mode == "color" else (0, 0, 0)
        if lab.angle:
            tw = pymupdf.TextWriter(page.rect)
            for c, gx, gy, f, s in lab.glyphs:
                tw.append(pymupdf.Point(gx, gy), c, font=ts.fonts[f], fontsize=s)
            # PyMuPDF applies the morph in PDF (y-up) space: a positive angle turns counter-clockwise on screen
            tw.write_text(page, color=col, morph=(pymupdf.Point(lab.cx, lab.cy), pymupdf.Matrix(lab.angle)))
        else:
            tw = plain.get(col)
            if tw is None:
                tw = plain[col] = pymupdf.TextWriter(page.rect)
            for c, gx, gy, f, s in lab.glyphs:
                tw.append(pymupdf.Point(gx, gy), c, font=ts.fonts[f], fontsize=s)
    for col, tw in plain.items():
        tw.write_text(page, color=col)


def expected_glyphs(labels):
    """(char, x, y, label index, rotated) of every glyph origin, rotation applied (CCW on screen)."""
    out = []
    for li, lab in enumerate(labels):
        a = math.radians(lab.angle)
        ca, sa = math.cos(a), math.sin(a)
        for c, gx, gy, f, sz in lab.glyphs:
            dx, dy = gx - lab.cx, gy - lab.cy
            out.append((c, lab.cx + dx * ca + dy * sa, lab.cy - dx * sa + dy * ca, li, bool(lab.angle)))
    return out


def verify_labels(page, labels, ts, xf=lambda x, y: (x, y), scale=1.0, tol=0.08, tol_rot=0.15, master_boxes=None,
                  region=None, is_ours=lambda font: True):
    """Letter-by-letter check of a rendered page: every glyph is present with the right character at
    the right place, nothing else is there, and (optionally) no label overlaps the boxes in master_boxes.  region: only glyphs
    inside this canvas rectangle are compared (x0, y0, x1, y1).  is_ours: which
    font names to look at, when the page also carries other type."""
    exp = expected_glyphs(labels)
    want = [(c, *xf(x, y), li, rot) for c, x, y, li, rot in exp if c != " "]  # spaces are invisible: counted
    inreg = (lambda x, y: True) if region is None else (lambda x, y: region[0] <= x <= region[2] and region[1] <= y <= region[3])
    want = [w for w in want if inreg(w[1], w[2])]
    got, n_space = [], 0
    for sp in page.get_texttrace():
        if not is_ours(sp["font"]):
            continue
        for ch in sp["chars"]:
            # the font maps U+002D and U+2011 (and U+0020, U+00A0) to one glyph; ToUnicode reports the latter
            c = HYPHENS.get(chr(ch[0]), chr(ch[0]))
            if not inreg(ch[2][0], ch[2][1]):
                continue
            if c == " ":
                n_space += 1
                continue
            got.append((c, ch[2][0], ch[2][1]))
    cells = {}
    for i, (c, x, y) in enumerate(got):
        cells.setdefault((c, int(x // 1), int(y // 1)), []).append(i)
    used = bytearray(len(got))
    miss = []
    for c, x, y, li, rot in want:
        t = (tol_rot if rot else tol) * scale
        hit = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for i in cells.get((c, int(x // 1) + dx, int(y // 1) + dy), ()):
                    if not used[i] and abs(got[i][1] - x) <= t and abs(got[i][2] - y) <= t:
                        hit = i
                        break
                if hit is not None:
                    break
            if hit is not None:
                break
        if hit is None:
            miss.append((labels[li].text, c, round(x, 2), round(y, 2), labels[li].kind))
        else:
            used[hit] = 1
    overlaps = []
    if master_boxes is not None:
        tree = STRtree([box(*b) for b in master_boxes])
        for lab in labels:
            poly = ts.layout(Label(**{**lab.__dict__, "glyphs": [], "poly": None}), lab.cx, lab.cy, lab.angle, pad=0.0).poly
            poly = transform(poly, xf, interleaved=False)
            for i in tree.query(poly):
                if poly.intersection(tree.geometries[i]).area > 0.05 * scale * scale:
                    overlaps.append((lab.text, lab.kind))
                    break
    return {"labels": len(labels), "glyphs_expected": len(want), "glyphs_found": len(got), "missing": len(miss),
            "unexpected": len(got) - sum(used), "spaces_expected": sum(1 for e in exp if e[0] == " "), "spaces_found": n_space,
            "examples_missing": miss[:10], "labels_overlapping_master_type": len(overlaps), "overlap_examples": overlaps[:10],
            "missing_by_label": sorted(((k, v) for k, v in
                                        Counter((m[4], m[0][:50]) for m in miss).items()),
                                       key=lambda t: -t[1])[:20],
            "tolerance_pt": tol * scale, "tolerance_rotated_pt": tol_rot * scale,
            "ok": not miss and len(got) == sum(used) and not overlaps}


def check_strings(labels, ts):
    """Each shown string equals the string re-derived from its record; glyphs exist; canonical Unicode."""
    bad = []
    for lab in labels:
        shown = "|".join(t for t, *_ in lab.lines) if lab.lines else lab.text
        if shown != lab.expected:
            bad.append((lab.kind, shown, lab.expected))
        for c, _, _, f, _ in lab.glyphs:
            if c != " " and not ts.fonts[f].has_glyph(ord(c)):
                bad.append((lab.kind, lab.text, f"missing glyph {c!r}"))
            if unicodedata.category(c) in ("Mn", "Mc", "Me", "Cf", "Co", "Cn", "Cc"):
                bad.append((lab.kind, lab.text, f"combining/format character U+{ord(c):04X}"))
        if not unicodedata.is_normalized("NFC", shown):
            bad.append((lab.kind, shown, "not NFC"))
    return {"labels": len(labels), "glyphs": sum(len(l.glyphs) for l in labels), "mismatches": bad[:20], "ok": not bad}
