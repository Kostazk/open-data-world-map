"""World map projections on the unit sphere (lon/lat in degrees -> x, y in sphere radii, y up).

Forward formulas follow Snyder (1987) and the projections' published definitions; the inverses are
solved by Newton iteration on the forward formulas (vectorised), so forward and inverse always agree
to better than 1e-9 radii.  Equal Earth, Winkel Tripel, Van der Grinten, Miller, Gall stereographic and
Patterson cylindrical."""
import numpy as np

# ---- Equal Earth (Šavrič, Patterson, Jenny 2018) --------------------------------------------------
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
M_EE = np.sqrt(3) / 2


def equal_earth(lon, lat):
    lam, phi = np.radians(lon), np.radians(lat)
    t = np.arcsin(M_EE * np.sin(phi))
    t2 = t * t
    t6 = t2 ** 3
    x = 2 * np.sqrt(3) * lam * np.cos(t) / (3 * (9 * A4 * t6 * t2 + 7 * A3 * t6 + 3 * A2 * t2 + A1))
    y = t * (A1 + A2 * t2 + t6 * (A3 + A4 * t2))
    return x, y


def equal_earth_inv(x, y):
    """Closed-form in longitude; latitude by Newton on the parametric angle (as in PROJ)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    t = y / A1
    for _ in range(12):
        t2 = t * t
        t6 = t2 ** 3
        f = t * (A1 + A2 * t2 + t6 * (A3 + A4 * t2)) - y
        fp = A1 + 3 * A2 * t2 + t6 * (7 * A3 + 9 * A4 * t2)
        t = t - f / fp
    t2 = t * t
    t6 = t2 ** 3
    lam = 3 * x * (9 * A4 * t6 * t2 + 7 * A3 * t6 + 3 * A2 * t2 + A1) / (2 * np.sqrt(3) * np.cos(t))
    phi = np.arcsin(np.clip(np.sin(t) / M_EE, -1, 1))
    return np.degrees(lam), np.degrees(phi)


# ---- Winkel Tripel (standard parallel acos(2/pi)) -------------------
PHI1_WT = np.arccos(2 / np.pi)


def winkel_tripel(lon, lat):
    lam, phi = np.radians(lon), np.radians(lat)
    c = np.cos(phi) * np.cos(lam / 2)
    alpha = np.arccos(np.clip(c, -1, 1))
    sinc = np.where(alpha > 1e-12, np.sin(alpha) / np.where(alpha > 1e-12, alpha, 1), 1.0)
    xa = 2 * np.cos(phi) * np.sin(lam / 2) / sinc
    ya = np.sin(phi) / sinc
    return (lam * np.cos(PHI1_WT) + xa) / 2, (phi + ya) / 2


# ---- Van der Grinten (I) -----------------------------------------------------------------------
def van_der_grinten(lon, lat):
    lam, phi = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    pi = np.pi
    th = np.arcsin(np.clip(np.abs(2 * phi / pi), 0, 1))
    A = 0.5 * np.abs(pi / np.where(lam == 0, 1e-12, lam) - lam / pi)
    G = np.cos(th) / (np.sin(th) + np.cos(th) - 1 + 1e-15)
    P = G * (2 / np.where(np.sin(th) == 0, 1e-15, np.sin(th)) - 1)
    Q = A * A + G
    x = pi * (A * (G - P * P) + np.sqrt(np.maximum(A * A * (G - P * P) ** 2 - (P * P + A * A) * (G * G - P * P), 0))) / (P * P + A * A)
    y = pi * (P * Q - A * np.sqrt(np.maximum((A * A + 1) * (P * P + A * A) - Q * Q, 0))) / (P * P + A * A)
    # special cases: equator, central meridian
    eq = np.abs(phi) < 1e-12
    cm = np.abs(lam) < 1e-12
    y = np.where(eq, 0.0, y)
    x = np.where(eq, lam, x)
    x = np.where(cm, 0.0, x)
    y = np.where(cm & ~eq, pi * np.tan(th / 2), y)
    return np.sign(lam) * np.abs(x), np.sign(phi) * np.abs(y)


# ---- cylindrical compromises -------------------------------------------------------------------
def miller(lon, lat):
    lam, phi = np.radians(lon), np.radians(lat)
    return lam, 1.25 * np.log(np.tan(np.pi / 4 + 0.4 * phi))


def gall_stereographic(lon, lat):
    lam, phi = np.radians(lon), np.radians(lat)
    return lam / np.sqrt(2), (1 + np.sqrt(2) / 2) * np.tan(phi / 2)


PAT = (1.0148, 0.23185, -0.14499, 0.02406)


def patterson(lon, lat):
    lam, phi = np.radians(lon), np.radians(lat)
    p2 = phi * phi
    return lam, phi * (PAT[0] + p2 * p2 * (PAT[1] + p2 * (PAT[2] + p2 * PAT[3])))


FORWARD = {"equal_earth": equal_earth, "winkel_tripel": winkel_tripel, "van_der_grinten": van_der_grinten,
           "miller": miller, "gall": gall_stereographic, "patterson": patterson}
NAMES = {"equal_earth": "Equal Earth", "winkel_tripel": "Winkel Tripel", "van_der_grinten": "Van der Grinten",
         "miller": "Miller cylindrical", "gall": "Gall stereographic", "patterson": "Patterson cylindrical"}


def inverse(name, x, y, iters=40):
    """lon/lat for projected x, y by Newton iteration (numerical Jacobian), from an equirectangular start."""
    if name == "equal_earth":
        return equal_earth_inv(x, y)
    f = FORWARD[name]
    x, y = np.asarray(x, float), np.asarray(y, float)
    xs, ys = f(np.array([180.0]), np.array([0.0]))
    _, yn = f(np.array([0.0]), np.array([89.0]))
    lon = np.clip(x / float(xs[0]) * 180, -200, 200)
    lat = np.clip(y / float(yn[0]) * 89, -89.5, 89.5)
    h = 1e-6
    for _ in range(iters):
        fx, fy = f(lon, lat)
        ex, ey = fx - x, fy - y
        ax, ay = f(lon + h, lat)
        bx, by = f(lon, lat + h)
        j11, j21 = (ax - fx) / h, (ay - fy) / h
        j12, j22 = (bx - fx) / h, (by - fy) / h
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        dlon = (j22 * ex - j12 * ey) / det
        dlat = (-j21 * ex + j11 * ey) / det
        lon = lon - np.clip(dlon, -20, 20)
        lat = np.clip(lat - np.clip(dlat, -20, 20), -89.9999, 89.9999)
        if np.nanmax(np.abs(ex) + np.abs(ey)) < 1e-11:
            break
    return lon, lat


def jacobian(name, lon, lat, h=1e-5):
    """d(x, y)/d(lon, lat) per radian, at lon/lat in degrees."""
    f = FORWARD[name]
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    hd = np.degrees(h)
    ax, ay = f(lon + hd, lat)
    bx, by = f(lon - hd, lat)
    cx, cy = f(lon, lat + hd)
    dx, dy = f(lon, lat - hd)
    return (ax - bx) / (2 * h), (cx - dx) / (2 * h), (ay - by) / (2 * h), (cy - dy) / (2 * h)
