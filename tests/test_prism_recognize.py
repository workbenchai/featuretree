"""prism_recognize on synthetic prismatic parts: build a known solid, tessellate it like a
scan would land (arbitrary pose), recognise it back, and hold the tree to the field judge."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("igl")
pytest.importorskip("skimage")


def _known_part():
    """A prism stack with every vocabulary item: plate, lobe on top, through-bore."""
    import b3d_emit
    import ir as IR
    spec = IR.part(
        "synth",
        IR.prism_pad("plate", (0, 0, 0), (0, 0, 1), (1, 0, 0), 4.0,
                     polys=[[[0, 0, 0], [30, 0, 0], [30, 20, 0], [0, 20, 0]]]),
        IR.prism_pad("lobe", (0, 0, 3.9), (0, 0, 1), (1, 0, 0), 6.1,
                     polys=[[[8, 4, 0], [22, 4, 0], [22, 16, 0], [8, 16, 0]]]),
        IR.prism_cut("bore", (0, 0, -0.5), (0, 0, 1), (1, 0, 0), 11.0,
                     polys=[[[13, 8, 0], [17, 8, 0], [17, 12, 0], [13, 12, 0]]]),
    )
    part, _ = b3d_emit.emit(spec)
    vs, ts = part.tessellate(0.05, 0.1)
    return trimesh.Trimesh(np.array([[v.X, v.Y, v.Z] for v in vs]), np.array(ts)), part.volume


def test_round_trip_posed():
    """Tilted into an arbitrary pose, the part comes back: right axis, right volume."""
    import prism_recognize as PR
    mesh, vol = _known_part()
    R = trimesh.transformations.rotation_matrix(math.radians(31), [1, 0.4, 0.2])
    mesh.apply_transform(R)
    notes = []
    spec, oriented, cmp_, label, _field = PR.recognise(mesh, "synth", notes)
    assert cmp_["iou_pct"] >= 97.0, notes
    assert abs(cmp_["dvol_pct"]) <= 2.0, notes
    kinds = [f["kind"] for f in spec["features"]]
    assert "prism_cut" in kinds, "the bore must come back as a cut"


def test_levels_by_similarity():
    """Level formation runs on mask similarity: two levels for plate+lobe, no roundness."""
    import prism_recognize as PR
    mesh, _ = _known_part()
    occ, origin, h = PR.occupancy(mesh)
    lvls = PR.levels_of(occ, h)
    assert len(lvls) == 2, [(lv["k0"], lv["k1"]) for lv in lvls]
    areas = sorted(float(lv["mask"].sum()) * h * h for lv in lvls)
    assert abs(areas[1] - (30 * 20 - 16)) < 25        # plate minus bore
    assert abs(areas[0] - (14 * 12 - 16)) < 25        # lobe minus bore


def test_open_shell_still_reads():
    """Drop 20% of the faces (scanner holes): the winding-number field still reads it."""
    import prism_recognize as PR
    mesh, vol = _known_part()
    rng = np.random.default_rng(7)
    keep = rng.random(len(mesh.faces)) > 0.2
    holey = trimesh.Trimesh(mesh.vertices, mesh.faces[keep])
    notes = []
    spec, oriented, cmp_, label, _field = PR.recognise(holey, "synth", notes)
    assert cmp_["iou_pct"] >= 95.0, notes
