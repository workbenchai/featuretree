"""profile_fit: traced polylines come back as the designer's lines and arcs — or, when
nothing fits within tolerance, exactly as the polyline they were (never something worse)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from profile_fit import fit_wire  # noqa: E402

RNG = np.random.default_rng(3)
TOL = 0.06


def _noisy(pts, s=0.015):
    return np.asarray(pts) + RNG.normal(0, s, (len(pts), 2))


def _trace_line(a, b, n=50):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return [a + t * (b - a) for t in np.linspace(0, 1, n, endpoint=False)]


def _trace_arc(c, r, a0, a1, n=60):
    return [[c[0] + r * math.cos(a), c[1] + r * math.sin(a)]
            for a in np.linspace(a0, a1, n, endpoint=False)]


def test_hexagon_is_lines():
    v = [[10 * math.cos(a), 10 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    tr = [p for i in range(6) for p in _trace_line(v[i], v[(i + 1) % 6])]
    w = fit_wire(_noisy(tr), TOL)
    assert len(w) <= 8                                   # six sides, noise may split one
    assert all(abs(b) < 1e-6 for _, _, b in w)           # every segment a line


def test_circle_is_two_arcs():
    tr = _trace_arc((0, 0), 5.0, 0, 2 * math.pi, 200)
    w = fit_wire(_noisy(tr), TOL)
    assert len(w) == 2
    assert all(abs(abs(b) - 1.0) < 0.05 for _, _, b in w)    # two semicircles


def test_slot_is_two_lines_two_arcs():
    tr = (_trace_line((-6, -4), (6, -4), 80)
          + _trace_arc((6, 0), 4.0, -math.pi / 2, math.pi / 2)
          + _trace_line((6, 4), (-6, 4), 80)
          + _trace_arc((-6, 0), 4.0, math.pi / 2, 3 * math.pi / 2))
    w = fit_wire(_noisy(tr), TOL)
    assert len(w) <= 6                                   # ideal 4; noise may split once
    arcs = [b for _, _, b in w if abs(b) > 1e-6]
    assert len(arcs) >= 2                                # both semicircle ends found
    assert sum(abs(b) > 0.5 for b in arcs) == 2          # as large arcs, not slivers


def test_tiny_ring_passes_through():
    ring = [[0, 0], [1, 0], [1, 1], [0, 1]]
    w = fit_wire(ring, 0.05)
    assert [[x, y] for x, y, _ in w] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert all(b == 0.0 for _, _, b in w)


def test_garbage_falls_back_to_input():
    # a jagged ring nothing clean fits: the fallback must preserve the points verbatim
    ring = [[math.cos(a) * (3 + (i % 5)), math.sin(a) * (3 + ((i * 2) % 7))]
            for i, a in enumerate(np.linspace(0, 2 * math.pi, 40, endpoint=False))]
    w = fit_wire(ring, 0.01)
    assert len(w) == 40
    assert all(b == 0.0 for _, _, b in w)
