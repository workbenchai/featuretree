"""prism_recognize.py — feature trees for PRISMATIC scanned parts: extruded profiles stacked
along one axis, with lobes, bores and pockets. The turned-part recognizer (mesh_compare) reads
round steps; this module reads arbitrary cross-sections, and reads them from a ray-marched
occupancy field rather than planar slices, so the open shells scanners produce still count.

The core is one 3D field: the scan's inside/outside on a uniform grid, signed by the
generalized winding number (sdf_recognize.sdf — well defined for open meshes). Marching that
field along the part's axis turns every grid column into entry/exit intervals; everything
else is two ideas applied to that field:

  similarity   consecutive cross-section masks are the same level iff their 2D IoU stays
               high — profile similarity replaces mesh_compare's roundness test, which is
               the one assumption that locked recognition to turned parts. The same metric
               arbitrates candidate axes (a prismatic part is the one whose cross-sections
               are most self-similar along the axis).
  diffing      the finished tree is diffed against the scan (sdf_recognize.residual) and the
               disagreement components are reported per feature-candidate, signed: material
               the tree lacks, material it wrongly claims. What the diff names, a later pass
               can convert; what it cannot, the notes state.

Emitted vocabulary: one base sketch+pad, prism_pad per additional level region, prism_cut per
hole — the same IR (and the same verification) as the STEP recognizer.
"""
import math

import numpy as np

MIN_LEVEL_IOU = 0.95        # consecutive masks at least this similar = one level
MIN_LEVEL_MM = 0.5          # a thinner level merges into its more similar neighbour
MIN_SPECK_MM2 = 0.4         # regions smaller than this are scanner crumbs
MAX_CELLS = 4e6


# ---------- similarity metrics (the module's working currency) ----------

def mask_iou(a, b):
    """2D similarity of two boolean masks: |a & b| / |a | b| (1.0 for two empties)."""
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum()) / float(u)


def profile_iou(poly_a, poly_b):
    """2D similarity of two shapely polygons, area IoU."""
    u = poly_a.union(poly_b).area
    return 1.0 if u == 0 else poly_a.intersection(poly_b).area / u


def prismaticity(mesh, axis):
    """How prismatic the mesh is about `axis`: the area fraction of faces whose normals are
    parallel or perpendicular to it. An extrusion scores ~1, a freeform blob ~0.5."""
    d = np.abs(mesh.face_normals @ np.asarray(axis, float))
    ok = (d > 0.97) | (d < 0.10)
    return float(mesh.area_faces[ok].sum() / mesh.area_faces.sum())


def candidate_axes(mesh):
    """Axes worth trying, best first: the dominant face-normal directions (area-weighted,
    folded onto a hemisphere) and the principal axes, scored by prismaticity."""
    n = mesh.face_normals * np.where(mesh.face_normals[:, 2:3] < 0, -1, 1)   # one hemisphere
    key = np.round(n * 6).astype(int)                                        # ~9 deg bins
    bins = {}
    for k, nv, a in zip(map(tuple, key), n, mesh.area_faces):
        s = bins.setdefault(k, np.zeros(4))
        s[:3] += a * nv                           # the bin's true mean normal, not its centre:
        s[3] += a                                 # a quantised axis tilts every level boundary
    tops = sorted(bins.values(), key=lambda s: -s[3])[:4]
    cands = [s[:3] / np.linalg.norm(s[:3]) for s in tops if np.linalg.norm(s[:3]) > 1e-9]
    T = mesh.principal_inertia_transform
    cands += [T[:3, :3].T[i] for i in range(3)]
    seen, out = [], []
    for c in cands:
        if all(abs(float(c @ s)) < 0.98 for s in seen):
            seen.append(c)
            out.append((prismaticity(mesh, c), c))
    out.sort(key=lambda t: -t[0])
    return out


# ---------- the occupancy field and its levels ----------

def occupancy(mesh, max_cells=MAX_CELLS):
    """(occ, origin, h): the scan's inside mask on a uniform grid, winding-number signed,
    with the part's axis already along the grid's z. Rotate the mesh first."""
    import sdf_recognize
    origin, h, shape = sdf_recognize.grid_for(mesh.bounds, margin=1.5, max_cells=max_cells)
    ds = sdf_recognize.sdf(mesh, origin, h, shape)
    return ds < 0.0, origin, h


def levels_of(occ, h):
    """Group the field's z-layers into levels by mask similarity. Returns a list of
    {"k0", "k1", "mask"} (layer index range, majority mask), gaps and specks dropped."""
    nz = occ.shape[2]
    filled = [occ[:, :, k] for k in range(nz)]
    counts = np.array([m.sum() for m in filled])
    floor = max(9, int(MIN_SPECK_MM2 / (h * h)))
    runs, start = [], None
    for k in range(nz + 1):
        live = k < nz and counts[k] >= floor
        if live and start is None:
            start = k
        elif not live and start is not None:
            runs.append((start, k)); start = None
    levels = []
    for a, b in runs:
        lv_start = a
        for k in range(a + 1, b):
            if mask_iou(filled[k], filled[lv_start]) < MIN_LEVEL_IOU:
                levels.append((lv_start, k)); lv_start = k
        levels.append((lv_start, b))
    # a sliver level joins whichever neighbour it resembles more
    min_layers = max(2, int(MIN_LEVEL_MM / h))
    out = []
    for a, b in levels:
        if out and b - a < min_layers and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    mask = lambda a, b: np.mean(occ[:, :, a:b], axis=2) >= 0.5
    # refine each boundary: divergence was measured against a level's START, so transition
    # layers land late — reassign every layer between two levels to the more similar one
    for i in range(len(out) - 1):
        (a0, b0), (a1, b1) = out[i], out[i + 1]
        if b0 != a1:
            continue
        ma, mb = mask(a0, b0), mask(a1, b1)
        sims = [(mask_iou(filled[k], ma) >= mask_iou(filled[k], mb)) for k in range(a0, b1)]
        split = max(range(len(sims) + 1),
                    key=lambda s: sum(sims[:s]) + sum(not v for v in sims[s:]))
        cut = a0 + split
        if a0 < cut < b1:
            out[i], out[i + 1] = (a0, cut), (cut, b1)
    return [{"k0": a, "k1": b, "mask": mask(a, b)} for a, b in out if b > a]


def polygons_of(mask, origin, h):
    """The mask's regions as shapely polygons (holes included), simplified, in mm."""
    from shapely.geometry import Polygon
    from skimage import measure as skm
    pad = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2))
    pad[1:-1, 1:-1] = mask
    rings = []
    for c in skm.find_contours(pad, 0.5):
        xy = np.stack([origin[0] + (c[:, 0] - 1) * h, origin[1] + (c[:, 1] - 1) * h], axis=1)
        p = Polygon(xy)
        if p.is_valid and p.area >= MIN_SPECK_MM2:
            rings.append(p)
    if not rings:
        return []
    # nest by containment: even depth is an outer boundary, depth+1 inside it is its hole
    # (a union here would swallow every hole into its outer ring)
    depth = [sum(1 for j, q in enumerate(rings) if j != i and q.contains(p))
             for i, p in enumerate(rings)]
    out = []
    for i, p in enumerate(rings):
        if depth[i] % 2:
            continue
        holes = [list(q.exterior.coords) for j, q in enumerate(rings)
                 if depth[j] == depth[i] + 1 and p.contains(q)]
        g = Polygon(list(p.exterior.coords), holes)
        if not g.is_valid:
            g = g.buffer(0)
        g = g.simplify(0.2 * h)      # knock down staircase noise only: _wire's curve
                                     # fitting needs the trace density arcs leave behind
        if g.geom_type == "Polygon" and g.area >= MIN_SPECK_MM2:
            out.append(g)
    return out


def _wire(ring, h):
    """A traced ring -> an IR wire of fitted lines and arcs (bulge), the designer's curves
    rather than the grid's chords; falls back to the polyline when nothing fits."""
    import profile_fit
    pts = list(ring.coords)[:-1]
    return profile_fit.fit_wire(pts, tol=max(0.8 * h, 0.02))


# ---------- the tree ----------

def _face_z(counts, k, a_lo, a_hi, z0, h):
    """The sub-layer z of the horizontal face near layer boundary `k`: where the per-layer
    occupied count crosses midway between the areas on either side. A face lands between
    grid samples; reading it off the count profile beats quantising to the nearer layer."""
    target = 0.5 * (a_lo + a_hi)
    for j in range(max(0, k - 2), min(len(counts) - 1, k + 2)):
        c0, c1 = float(counts[j]), float(counts[j + 1])
        if min(c0, c1) <= target <= max(c0, c1) and c0 != c1:
            return z0 + (j + (target - c0) / (c1 - c0)) * h
    return z0 + k * h


def tree_prism(mesh, occ, origin, h, name, notes):
    """A feature tree for the occupancy field: a prism_pad per level region (faces placed
    at sub-layer precision from the count profile), a prism_cut per hole."""
    import ir as IR
    lvls = levels_of(occ, h)
    if not lvls:
        raise ValueError("the field shows no readable cross-sections along this axis")
    counts = occ.sum(axis=(0, 1))
    z0 = origin[2]
    eps = min(0.05, h / 2)
    feats, cuts = [], []
    for i, lv in enumerate(lvls):
        A = float(lv["mask"].sum())
        a_lo = float(lvls[i - 1]["mask"].sum()) if i and lvls[i - 1]["k1"] == lv["k0"] else 0.0
        a_hi = (float(lvls[i + 1]["mask"].sum())
                if i + 1 < len(lvls) and lvls[i + 1]["k0"] == lv["k1"] else 0.0)
        za = _face_z(counts, lv["k0"], a_lo, A, z0, h)
        zb = _face_z(counts, lv["k1"], A, a_hi, z0, h)
        if zb - za < h:
            za, zb = z0 + lv["k0"] * h, z0 + lv["k1"] * h
        sink = eps if a_lo else 0.0                      # weld to the level below, never into air
        regions = polygons_of(lv["mask"], origin, h)
        regions.sort(key=lambda g: -g.area)
        for j, g in enumerate(regions):
            feats.append(IR.prism_pad(
                f"lv{i + 1}r{j + 1}", (0, 0, round(za - sink, 4)), (0, 0, 1),
                (1, 0, 0), round(zb - za + sink, 4), polys=[_wire(g.exterior, h)]))
            for hole_k, ring in enumerate(g.interiors):
                cuts.append(IR.prism_cut(
                    f"lv{i + 1}r{j + 1}h{hole_k + 1}", (0, 0, round(za - eps, 4)), (0, 0, 1),
                    (1, 0, 0), round(zb - za + 2 * eps, 4), polys=[_wire(ring, h)]))
        if i + 1 < len(lvls) and lvls[i + 1]["k0"] > lv["k1"] + 1:
            notes.append(f"scan blank z {zb - z0:.1f}..{(lvls[i + 1]['k0']) * h:.1f} mm: "
                         "left empty (no data, no claim)")
    if not feats:
        raise ValueError("no region large enough for a profile")
    notes.append(f"{len(lvls)} level(s) by mask similarity (IoU >= {MIN_LEVEL_IOU}), "
                 f"grid {h:.3f} mm, faces placed from the count profile")
    return IR.part(name, *(feats + cuts))


def cavity_recover(spec, mesh, occ, origin, h, notes):
    """Shelled parts: the winding number fills an open cavity, so the occupancy field cannot
    see it — but the scanner RECORDED its walls. Every scan point lying well inside the
    rebuilt solid is surface the tree cannot explain; projected along the axis they outline
    the cavity, and the cavity becomes a prism_cut. Returns (spec, True) when a cut was
    added. Verification afterwards must lean on deviation: field IoU against a filled
    occupancy is not meaningful for a shelled part."""
    import igl
    from scipy import ndimage

    import ir as IR
    import mesh_compare
    tm = mesh_compare.spec_mesh(spec)
    d = igl.signed_distance(mesh.vertices.astype(np.float64),
                            tm.vertices.astype(np.float64), tm.faces.astype(np.int64),
                            igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
    inside = mesh.vertices[d < -3 * h]
    if len(inside) < 500:
        return spec, False
    nx, ny = occ.shape[0], occ.shape[1]
    ij = np.floor((inside[:, :2] - np.array(origin[:2])) / h).astype(int)
    keep = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    ij = ij[keep]
    hits = np.zeros((nx, ny), bool)
    hits[ij[:, 0], ij[:, 1]] = True
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(hits, iterations=3))
    # never through the outer wall: the cut stays inside the part's own footprint, eroded
    footprint = ndimage.binary_erosion(occ.max(axis=2), iterations=2)
    mask &= footprint
    regions = polygons_of(mask, origin, h)
    if not regions:
        return spec, False
    za = float(np.percentile(inside[keep][:, 2], 5))     # the cavity floor, from its points
    zb = float(origin[2] + occ.shape[2] * h)             # out through the open side
    cuts = [IR.prism_cut(f"cavity{j + 1}", (0, 0, round(za, 4)), (0, 0, 1), (1, 0, 0),
                         round(zb - za, 4), polys=[_wire(g.exterior, h)])
            for j, g in enumerate(sorted(regions, key=lambda g: -g.area))]
    notes.append(f"shelled part: {len(cuts)} cavity cut(s) recovered from {len(inside)} scan "
                 f"points the solid could not explain, floor at z {za - origin[2]:.2f} mm")
    return IR.part(spec["name"], *(spec["features"] + cuts)), True


def diff_notes(scan_mesh, spec, notes, max_components=6):
    """The tree diffed against the scan: sdf_recognize.residual's signed components, as
    notes a later pass can convert into features."""
    try:
        import sdf_recognize
        vol = float(abs(scan_mesh.volume)) or 1.0
        res = sdf_recognize.residual(scan_mesh, spec, spin=0.0,
                                     min_volume=max(0.5, 0.002 * vol), min_reach=0.3)
        for side in ("added", "removed"):
            comps = sorted(res.get(side, []), key=lambda c: -c["volume_mm3"])[:max_components]
            for c in comps:
                notes.append(f"diff {side}: {c['volume_mm3']:.1f} mm3 at "
                             f"{[round(v, 1) for v in c['centroid']]}, reach {c['reach_mm']:.2f} mm")
        if not res.get("added") and not res.get("removed"):
            notes.append("diff: no component above threshold disagrees with the scan")
    except Exception as e:
        notes.append(f"diff skipped ({type(e).__name__}: {e})")


def field_score(spec, occ, origin, h):
    """3D similarity of the tree against the occupancy field it was read from: the rebuilt
    solid sampled on the SAME grid, then field IoU and volume difference. This judge works
    where planar slicing cannot (open shells), because both sides are winding-filled fields."""
    import mesh_compare
    import sdf_recognize
    t = sdf_recognize.sdf(mesh_compare.spec_mesh(spec), origin, h, occ.shape) < 0.0
    inter, union = np.logical_and(occ, t).sum(), np.logical_or(occ, t).sum()
    vs, vt = float(occ.sum()), float(t.sum())
    return {"iou_pct": round(100.0 * inter / union, 2) if union else 0.0,
            "dvol_pct": round(100.0 * (vt - vs) / vs, 2) if vs else float("nan")}


def recognise(mesh, name, notes, max_cells=MAX_CELLS, axes_to_try=3):
    """(spec, oriented_mesh, field_score, axis_label): the best prismatic tree over the top
    candidate axes, arbitrated by field IoU on the occupancy grid. Raises ValueError when no
    axis yields a tree at all."""
    import trimesh
    best, tried = None, []
    for score, axis in candidate_axes(mesh)[:axes_to_try]:
        R = trimesh.geometry.align_vectors(axis, [0, 0, 1])
        m = mesh.copy()
        m.apply_transform(R)
        m.apply_translation([0.0, 0.0, -float(m.bounds[0][2])])
        try:
            occ, origin, h = occupancy(m, max_cells)
            local_notes = []
            spec = tree_prism(m, occ, origin, h, name, local_notes)
            cmp_ = field_score(spec, occ, origin, h)
            tried.append(f"axis {np.round(axis, 2).tolist()} (prismaticity {score:.2f}): "
                         f"field IoU {cmp_['iou_pct']}%, dvol {cmp_['dvol_pct']:+}%")
            if best is None or cmp_["iou_pct"] > best[0]["iou_pct"]:
                best = (cmp_, spec, m, local_notes, axis, (occ, origin, h))
        except ValueError as e:
            tried.append(f"axis {np.round(axis, 2).tolist()}: {e}")
    if best is None:
        raise ValueError("no candidate axis yields a prismatic tree: " + "; ".join(tried))
    cmp_, spec, m, local_notes, axis, field = best
    notes.extend(local_notes)
    notes.extend(tried)
    return spec, m, cmp_, f"prism[{np.round(axis, 2).tolist()}]", field
