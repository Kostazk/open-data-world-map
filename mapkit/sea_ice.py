"""The usual limits of sea ice, from the NSIDC Sea Ice Index, version 4 (G02135): the median ice edge of
1981-2010 at the end of winter (March in the north, September in the south) and at the end of summer (September in
the north, February in the south), as NSIDC's polylines on its polar stereographic grids (EPSG:3411 in the north,
EPSG:3412 in the south: the Hughes 1980 ellipsoid, true scale at 70 degrees, north centred on 45 W).

edges(data_dir) -> {"winter": [(lon, lat), ...], "summer": [...]}: numpy arrays in degrees, each line split where it
crosses the antimeridian, so that a line never jumps across the map."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import shapefile

A, F = 6378273.0, 1 / 298.279411123064  # the Hughes 1980 ellipsoid of NSIDC's grids
E = math.sqrt(2 * F - F * F)
SETS = {("N", "03"): "winter", ("N", "09"): "summer", ("S", "09"): "winter", ("S", "02"): "summer"}


def inv_polar_stereo(x, y, south):
    """Snyder (1987), equations 21-38 and 21-39 (the inverse of the ellipsoidal polar stereographic with a standard
    parallel), standard parallel 70 degrees; NSIDC's north grid is centred on 45 W, its south grid on 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if south:
        x, y = -x, -y
    pc = math.radians(70.0)
    tc = math.tan(math.pi / 4 - pc / 2) / ((1 - E * math.sin(pc)) / (1 + E * math.sin(pc))) ** (E / 2)
    mc = math.cos(pc) / math.sqrt(1 - E * E * math.sin(pc) ** 2)
    t = np.hypot(x, y) * tc / (A * mc)
    chi = math.pi / 2 - 2 * np.arctan(t)
    e2, e4, e6, e8 = E ** 2, E ** 4, E ** 6, E ** 8
    phi = (chi + (e2 / 2 + 5 * e4 / 24 + e6 / 12 + 13 * e8 / 360) * np.sin(2 * chi)
           + (7 * e4 / 48 + 29 * e6 / 240 + 811 * e8 / 11520) * np.sin(4 * chi)
           + (7 * e6 / 120 + 81 * e8 / 1120) * np.sin(6 * chi) + (4279 * e8 / 161280) * np.sin(8 * chi))
    lam = np.degrees(np.arctan2(x, -y)) + (0.0 if south else -45.0)
    lat = np.degrees(phi)
    if south:
        lat, lam = -lat, -lam
    return (lam + 180) % 360 - 180, lat


def _split(lon, lat):
    cut = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
    return [(lon[a:b], lat[a:b]) for a, b in zip(np.r_[0, cut], np.r_[cut, len(lon)]) if b - a >= 2]


def edges(data_dir):
    d = Path(data_dir)
    out = {"winter": [], "summer": []}
    for (pole, month), season in SETS.items():
        shp = next(d.glob(f"median_extent_{pole}_{month}_1981-2010_polyline_v4.0/*.shp"))
        for s in shapefile.Reader(str(shp)).shapes():
            if not s.points:
                continue
            pts = np.array(s.points, float)
            parts = list(s.parts) + [len(pts)]
            for i in range(len(parts) - 1):
                p = pts[parts[i]:parts[i + 1]]
                out[season] += _split(*inv_polar_stereo(p[:, 0], p[:, 1], pole == "S"))
    return out

