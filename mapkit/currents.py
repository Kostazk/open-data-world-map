"""Ocean currents as lines traced through the mean surface current.

The mean flow is the AVISO geostrophic current from satellite altimetry (NOAA ERD CoastWatch ERDDAP, dataset
erdTAgeomday_LonPM180), smoothed over 1.5 deg.  Within 3-7 deg of the equator, where geostrophy fails, it fades into
NOAA GODAS (monthly long-term means 1991-2020 of the current at 5 m).  Each current is traced from a seed on its core,
back and forward along the flow (a midpoint step of STEP_KM), and ends where the mean flow fades below VMIN, meets land
or turns back on itself (into its gyre's other limb).

The data is not included: docs/data.md says where to get it.  EXAMPLES holds three rough seeds to start from."""
from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np

AVISO = "aviso_geostrophic.dods"
GODAS_U = "godas_ucur_5m.ascii"
GODAS_V = "godas_vcur_5m.ascii"
STEP_KM, VMIN = 12.0, 0.012  # km per step; m/s below which a line ends

# (name, warm?, seed (lon, lat) near the current's core, km traced back, km traced forward)
EXAMPLES = [
    ("Gulf Stream", True, (-74.0, 34.5), 1000, 2000),
    ("Kuroshio", True, (135.0, 31.0), 1000, 2000),
    ("Canary Current", False, (-17.0, 25.0), 1000, 1500),
]


def _dods_mean(path):
    """ERDDAP .dods (DAP2 binary): GRIDs of float32 [time][altitude][lat][lon] with float64 maps -> {name: time mean
    (NaN where fewer than 60% of the months have a value)}, plus lat and lon."""
    raw = Path(path).read_bytes()
    i = raw.index(b"\nData:\n")
    dds = raw[:i].decode("ascii")
    buf = memoryview(raw)[i + 7:]
    pos, out = 0, {}
    for m in re.finditer(r"ARRAY:\s*Float32 (\w+)\[time = (\d+)\]\[altitude = (\d+)\]\[latitude = (\d+)\]"
                         r"\[longitude = (\d+)\];", dds):
        name, nt, na, ny, nx = m.group(1), *map(int, m.groups()[1:])
        n = int(np.frombuffer(buf[pos:pos + 4], ">u4")[0])
        assert n == nt * na * ny * nx, (n, nt, na, ny, nx)
        a = np.frombuffer(buf[pos + 8:pos + 8 + 4 * n], ">f4").astype(np.float64).reshape(nt, na, ny, nx)[:, 0]
        pos += 8 + 4 * n
        maps = []
        for cnt in (nt, na, ny, nx):
            k = int(np.frombuffer(buf[pos:pos + 4], ">u4")[0])
            assert k == cnt
            maps.append(np.frombuffer(buf[pos + 8:pos + 8 + 8 * k], ">f8").astype(np.float64))
            pos += 8 + 8 * k
        a[(a < -1e5) | ~np.isfinite(a)] = np.nan
        cnt = np.isfinite(a).sum(0)
        with np.errstate(invalid="ignore"):
            s = np.nansum(a, axis=0)
        out[name] = np.where(cnt >= nt * 0.6, s / np.maximum(cnt, 1), np.nan)
        out["lat"], out["lon"] = maps[2], maps[3]
    assert pos == len(buf), (pos, len(buf))
    return out


def _ascii_grid(path):
    """An OPeNDAP ASCII grid (NOAA PSL THREDDS) -> {array name: ndarray} for its data array and its maps."""
    out = {}
    hdr = re.compile(r"^(\w+)\.(\w+)((?:\[\d+\])+)\s*$")
    body = Path(path).read_text(encoding="ascii").split("-" * 45, 1)[1]
    lines = body.strip().splitlines()
    i = 0
    while i < len(lines):
        m = hdr.match(lines[i].strip())
        if not m:
            i += 1
            continue
        name = m.group(2)
        shape = [int(x) for x in re.findall(r"\[(\d+)\]", m.group(3))]
        i += 1
        vals = []
        while i < len(lines) and not hdr.match(lines[i].strip()):
            t = lines[i].strip()
            if t:
                if t.startswith("["):
                    t = t.split(",", 1)[1] if "," in t else ""
                vals.extend(float(v) for v in t.split(",") if v.strip())
            i += 1
        a = np.array(vals, np.float64)
        assert a.size == int(np.prod(shape)), (path, name, a.size, shape)
        out[name] = a.reshape(shape)
    return out


def _smooth(A, r):
    """NaN-aware box mean over (2r+1)^2 cells; NaN where the centre is NaN."""
    ok = np.isfinite(A)
    B = np.where(ok, A, 0.0)
    k = 2 * r + 1
    num = cv2.blur(B, (k, k), borderType=cv2.BORDER_REPLICATE)
    den = cv2.blur(ok.astype(float), (k, k), borderType=cv2.BORDER_REPLICATE)
    return np.where(ok & (den > 0), num / np.maximum(den, 1e-9), np.nan)


class Field:
    def __init__(self, data_dir):
        d = Path(data_dir)
        av = _dods_mean(d / AVISO)
        self.AU, self.AV = _smooth(av["u_current"], 1), _smooth(av["v_current"], 1)
        self.ALAT, self.ALON = av["lat"], av["lon"]
        self.DA = float(self.ALAT[1] - self.ALAT[0])
        gu, gv = _ascii_grid(d / GODAS_U), _ascii_grid(d / GODAS_V)
        U, V = gu["ucur"][:, 0].astype(float), gv["vcur"][:, 0].astype(float)
        U[np.abs(U) > 1e10] = np.nan
        V[np.abs(V) > 1e10] = np.nan
        with np.errstate(invalid="ignore"):
            cu, cv_ = np.isfinite(U).sum(0), np.isfinite(V).sum(0)
            U = np.where(cu > 0, np.nansum(U, 0) / np.maximum(cu, 1), np.nan)
            V = np.where(cv_ > 0, np.nansum(V, 0) / np.maximum(cv_, 1), np.nan)
        self.U, self.V = _smooth(U, 2), _smooth(V, 2)
        self.LAT, self.LON = gu["lat"].astype(float), gu["lon"].astype(float)
        self.dlon = float(self.LON[1] - self.LON[0])

    def godas(self, lo, la):
        LAT, LON = self.LAT, self.LON
        if la <= LAT[0] or la >= LAT[-1]:
            return math.nan, math.nan
        NY, NX = self.U.shape
        x = ((lo - LON[0]) % 360.0) / self.dlon
        y = float(np.interp(la, LAT, np.arange(NY)))
        i0 = int(math.floor(x)) % NX
        i1 = (i0 + 1) % NX
        fx = x - math.floor(x)
        j0 = int(math.floor(y))
        j1 = min(j0 + 1, NY - 1)
        fy = y - j0
        w = np.array([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        out = []
        for A in (self.U, self.V):
            c = np.array([A[j0, i0], A[j0, i1], A[j1, i0], A[j1, i1]])
            ok = np.isfinite(c)
            if w[ok].sum() < 0.6:
                return math.nan, math.nan
            out.append(float((c[ok] * w[ok]).sum() / w[ok].sum()))
        return out

    def aviso(self, lo, la):
        x = (((lo + 180) % 360) - 180 - self.ALON[0]) / self.DA
        y = (la - self.ALAT[0]) / self.DA
        if not (0 <= y < len(self.ALAT) - 1):
            return math.nan, math.nan
        n = len(self.ALON)
        i0 = int(math.floor(x)) % n
        i1 = (i0 + 1) % n
        j0 = int(y)
        fx, fy = x - math.floor(x), y - j0
        w = np.array([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        out = []
        for A in (self.AU, self.AV):
            c = np.array([A[j0, i0], A[j0, i1], A[j0 + 1, i0], A[j0 + 1, i1]])
            ok = np.isfinite(c)
            if w[ok].sum() < 0.5:
                return math.nan, math.nan
            out.append(float((c[ok] * w[ok]).sum() / w[ok].sum()))
        return out

    def vel(self, lo, la):
        """AVISO's weight 0 within 3 deg of the equator, 1 beyond 7 deg; GODAS's the rest."""
        w = min(max((abs(la) - 3.0) / 4.0, 0.0), 1.0)
        a = self.aviso(lo, la) if w > 0 else (math.nan, math.nan)
        g = self.godas(lo, la) if w < 1 else (math.nan, math.nan)
        if math.isnan(a[0]):
            return g if w < 0.5 else (math.nan, math.nan)
        if math.isnan(g[0]):
            return a if w > 0.5 else (math.nan, math.nan)
        return w * a[0] + (1 - w) * g[0], w * a[1] + (1 - w) * g[1]

    def trace(self, lo, la, km, sign):
        pts, d = [(lo, la)], 0.0

        def dirn(lo, la):
            u, v = self.vel(lo, la)
            if math.isnan(u):
                return None
            sp = math.hypot(u, v)
            if sp < VMIN:
                return None
            c = max(math.cos(math.radians(la)), 0.1)
            return sign * u / sp * STEP_KM / (111.32 * c), sign * v / sp * STEP_KM / 110.57
        turn, hp = 0.0, None
        while d < km:
            a = dirn(lo, la)
            if a is None:
                break
            b = dirn(lo + a[0] / 2, la + a[1] / 2)
            if b is None:
                break
            h = math.degrees(math.atan2(b[1], b[0] * max(math.cos(math.radians(la)), 0.1)))
            if hp is not None:
                turn += (h - hp + 180) % 360 - 180
                if abs(turn) > 150:  # the line turns back on itself, into its gyre's other limb: it ends here
                    break
            hp = h
            lo, la = lo + b[0], la + b[1]
            pts.append((lo, la))
            d += STEP_KM
        return pts

    def snap(self, seed, r=1.5):
        """The fastest point of the mean flow within r deg of the seed: the current's core."""
        best = (-1.0, seed)
        for dl in np.arange(-r, r + 1e-9, 0.5):
            for da in np.arange(-r, r + 1e-9, 0.5):
                u, v = self.vel(seed[0] + dl, seed[1] + da)
                if not math.isnan(u) and math.hypot(u, v) > best[0]:
                    best = (math.hypot(u, v), (seed[0] + dl, seed[1] + da))
        return best[1]


def flow_lines(data_dir, currents=EXAMPLES):
    """[{"name", "warm", "seed", "pieces": [n x 2 arrays of (lon, lat)]}], split at the antimeridian."""
    F = Field(data_dir)
    out = []
    for name, warm, seed, back, fwd in currents:
        s0 = F.snap(seed)
        b = F.trace(s0[0], s0[1], back, -1)[::-1]
        f = F.trace(s0[0], s0[1], fwd, +1)
        ll = np.array(b[:-1] + f, float)
        ll[:, 0] = (ll[:, 0] + 180) % 360 - 180
        cuts = np.flatnonzero(np.abs(np.diff(ll[:, 0])) > 180) + 1
        out.append({"name": name, "warm": warm, "seed": s0, "pieces": [q for q in np.split(ll, cuts) if len(q) >= 4]})
    return out
