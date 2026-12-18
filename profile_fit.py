"""profile_fit.py — traced polylines into editable curves: lines, arcs, circles.

A contour traced off a grid (marching squares) or a tessellation is hundreds of chord
points; the part's designer drew six lines and a bore. This module turns the trace back
into that: corner detection splits the ring, each span is fitted as a line or an arc
(DXF bulge convention, which the IR and every emitter already speak), and whatever
refuses to fit within tolerance stays a polyline — the fit must EARN each curve.

The only entry point is fit_wire(). It self-checks: the fitted wire is resampled and
compared against every input point, and if the worst deviation exceeds the budget the
original polyline comes back unchanged. The caller's verification gates re-judge the
whole tree afterwards either way; nothing here can loosen a claim.
"""
import math

import numpy as np

CORNER_DEG = 32.0        # a turn sharper than this splits the ring
MIN_SPAN = 4             # spans shorter than this stay chords
FULL_CIRCLE_PTS = 12     # a ring with no corners and this many points may be one circle
MIN_BULGE = 0.04         # flatter arcs (sweep under ~9°) are noise reading as curvature:
                         # refuse them so near-straight spans stay honest lines


def _circle_fit(P):
    """(cx, cy, r) by the Kasa algebraic fit, or None."""
    if len(P) < 3:
        return None
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    b = P[:, 0] ** 2 + P[:, 1] ** 2
    try:
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = c[0] / 2.0, c[1] / 2.0
    r2 = c[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    return float(cx), float(cy), math.sqrt(float(r2))


def _line_dev(P):
    """Max distance of points from the chord between the span's endpoints."""
    a, b = P[0], P[-1]
    ab = b - a
    L = np.hypot(*ab)
    if L < 1e-12:
        return float(np.hypot(*(P - a).T).max())
    return float((np.abs(np.cross(ab, P - a)) / L).max()) if len(P) > 2 else 0.0


def _arc_of(P, tol):
    """The span as one arc: (bulge, max radial deviation), or None when it is not one.
    bulge is DXF: tan(sweep/4), positive counter-clockwise from first to last point."""
    fit = _circle_fit(P)
    if fit is None:
        return None
    cx, cy, r = fit
    d = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
    dev = float(np.abs(d - r).max())
    if dev > tol or r < 1e-6:
        return None
    ang = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
    sweep = float(ang[-1] - ang[0])
    if not (1e-3 < abs(sweep) < 2 * math.pi - 1e-3):
        return None
    steps = np.diff(ang)
    if np.any(np.sign(steps) != np.sign(sweep)):      # doubles back: not one arc
        return None
    bulge = math.tan(sweep / 4.0)
    if abs(bulge) < MIN_BULGE:
        return None
    return bulge, dev


def _corners(P, w):
    """Indices where the ring turns hard (local maxima of the turning angle)."""
    n = len(P)
    turn = np.empty(n)
    for i in range(n):
        u = P[i] - P[(i - w) % n]
        v = P[(i + w) % n] - P[i]
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu < 1e-12 or nv < 1e-12:
            turn[i] = 0.0
            continue
        c = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
        turn[i] = math.degrees(math.acos(c))
    out = []
    for i in range(n):
        window = [turn[(i + k) % n] for k in range(-w, w + 1)]
        if turn[i] >= CORNER_DEG and turn[i] >= max(window) - 1e-9:
            if not out or (i - out[-1]) % n > w:
                out.append(i)
    return out


def _piece_of(Q, lo, hi, tol):
    """Q[lo..hi] as one piece: 0.0 for a line, a bulge for an arc, None if neither holds."""
    P = Q[lo:hi + 1]
    if len(P) <= 2:
        return 0.0
    ld = _line_dev(P)
    if ld <= tol:
        return 0.0
    arc = _arc_of(P, tol)
    if arc is None:
        return None
    if ld <= 2.0 * tol and arc[1] > 0.5 * ld:
        return None         # a nearly-straight span: curvature must EARN its place by
                            # fitting clearly better than the line, or two lines it is
    return arc[0]


def _fit_span(Q, lo, hi, tol, depth=0):
    """Indices lo..hi of Q -> list of (end_index, bulge) pieces covering the span."""
    if hi - lo <= 1 or (hi - lo < MIN_SPAN and depth):
        return [(k, 0.0) for k in range(lo + 1, hi + 1)]
    b = _piece_of(Q, lo, hi, tol)
    if b is not None:
        return [(hi, b)]
    if depth >= 6:
        return [(k, 0.0) for k in range(lo + 1, hi + 1)]
    P = Q[lo:hi + 1]
    a, e = P[0], P[-1]
    ae = e - a
    L = max(np.hypot(*ae), 1e-12)
    k = int(np.argmax(np.abs(np.cross(ae, P - a)) / L))
    k = lo + max(1, min(len(P) - 2, k))
    return _fit_span(Q, lo, k, tol, depth + 1) + _fit_span(Q, k, hi, tol, depth + 1)


def _resample(wire, step):
    """The fitted wire back as points at most `step` apart, arcs swept, for the self-check.
    The check measures trace points against these, so the spacing must be well inside the
    deviation budget or straight segments read as far away at their midpoints."""
    pts = []
    n = len(wire)
    for i in range(n):
        x0, y0, b = wire[i]
        x1, y1, _ = wire[(i + 1) % n]
        pts.append((x0, y0))
        dx, dy = x1 - x0, y1 - y0
        ch = math.hypot(dx, dy)
        if abs(b) <= 1e-9:
            k = max(1, int(math.ceil(ch / step)))
            for t in range(1, k):
                f = t / k
                pts.append((x0 + f * dx, y0 + f * dy))
        else:
            sweep = 4.0 * math.atan(b)
            if ch > 1e-12:
                r = ch / (2.0 * math.sin(abs(sweep) / 2.0))
                mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                h = r * math.cos(abs(sweep) / 2.0)
                s = 1.0 if sweep > 0 else -1.0
                cx, cy = mx - s * h * dy / ch, my + s * h * dx / ch
                a0 = math.atan2(y0 - cy, x0 - cx)
                k = max(2, int(math.ceil(r * abs(sweep) / step)))
                for t in range(1, k):
                    a = a0 + sweep * t / k
                    pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.asarray(pts)


def fit_wire(pts, tol):
    """Closed ring (sequence of (x, y)) -> [[x, y, bulge], ...] of fitted lines and arcs.
    Falls back to the input polyline whenever the fit cannot hold `tol`."""
    P = np.asarray([p[:2] for p in pts], float)
    if len(P) >= 2 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    n = len(P)
    plain = [[round(float(x), 4), round(float(y), 4), 0.0] for x, y in P]
    if n < 8:
        return plain
    w = max(2, n // 100)
    corners = _corners(P, w)
    if not corners:
        if n >= FULL_CIRCLE_PTS:
            arc_test = _circle_fit(P)
            if arc_test is not None:
                cx, cy, r = arc_test
                if float(np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r).max()) <= tol:
                    # one full circle: two half-arcs (a single wire vertex cannot close)
                    a0 = math.atan2(P[0, 1] - cy, P[0, 0] - cx)
                    p0 = (cx + r * math.cos(a0), cy + r * math.sin(a0))
                    p1 = (cx - r * math.cos(a0), cy - r * math.sin(a0))
                    b = math.tan((math.pi if _ring_ccw(P) else -math.pi) / 4.0)
                    b = -b                        # emitter convention (see fit_wire tail)
                    return [[round(p0[0], 4), round(p0[1], 4), b],
                            [round(p1[0], 4), round(p1[1], 4), b]]
        corners = [0]
    # unwrap the ring at the first corner so every span is a plain slice
    Q = np.vstack([P[corners[0]:], P[:corners[0] + 1]])          # closed: Q[0] == Q[-1]
    breaks = [c - corners[0] for c in corners] + [n]
    segs = []                                                    # (lo, hi, bulge) over Q
    for ci in range(len(breaks) - 1):
        lo = breaks[ci]
        for (end, bulge) in _fit_span(Q, lo, breaks[ci + 1], tol):
            segs.append([lo, end, float(bulge)])
            lo = end
    # merge: noise splits a side in two and a sweep in arc+arc; neighbors that refit as
    # ONE line or arc within tol become one (corners survive — a joint fit across a real
    # corner cannot hold the tolerance)
    merged = True
    while merged and len(segs) > 2:
        merged = False
        for i in range(len(segs) - 1):
            lo, hi = segs[i][0], segs[i + 1][1]
            b = _piece_of(Q, lo, hi, tol)
            if b is not None:
                segs[i:i + 2] = [[lo, hi, float(b)]]
                merged = True
                break
    wire = [[float(Q[lo][0]), float(Q[lo][1]), bulge] for lo, _, bulge in segs]
    if len(wire) < 3:
        return plain
    # the self-check: the fitted wire must stay near every traced point
    try:
        R = _resample(wire, max(tol / 2.0, 1e-3))
        from scipy.spatial import cKDTree
        worst = float(cKDTree(R).query(P, k=1)[0].max())
        if worst > 1.6 * tol:
            return plain
        from shapely.geometry import Polygon
        if not Polygon(R).is_valid:
            return plain        # an arc within tolerance can still cross its neighbor
                                # near a vertex; the emitter cannot build that wire
    except Exception:
        return plain
    # the IR's emitters read bulge with the OPPOSITE sign to DXF (positive = sagitta to
    # the LEFT of travel; verified against b3d_emit on a slot: +1 caps point inward, -1
    # outward). The fit and its checks above speak DXF; the shipped wire flips the sign.
    out, last = [], None
    for x, y, b in wire:
        v = [round(x, 4), round(y, 4), round(-b, 6)]
        if last is None or v[:2] != last[:2]:            # rounding can coincide vertices
            out.append(v)
            last = v
    if len(out) >= 2 and out[0][:2] == out[-1][:2]:
        out = out[:-1]
    if len(out) < 3:
        return plain
    try:                        # the final word is the emitter's own face builder: what
        import b3d_emit         # it cannot build does not ship (seen: an arc wire OCC
        from build123d import Plane                       # turns into a compound face)
        b3d_emit._poly_face(out, Plane.XY)
    except Exception:
        return plain
    return out


def _ring_ccw(P):
    return float(np.cross(P, np.roll(P, -1, axis=0)).sum()) > 0
