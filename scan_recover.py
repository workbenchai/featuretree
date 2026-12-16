"""Scan in, CAD out — the one-call driver a scanner app needs.

Takes a merged scan mesh (any orientation, open shells allowed), finds the orientation
featuretree can read (the part's axis along +Z, standing on z = 0), recognises a feature
tree (mesh_compare.measure + tree, with the relief measured when plain levels refuse),
rebuilds it and writes:

    <out>/<name>.ir.json    the feature tree
    <out>/<name>.step       the CAD solid
    <out>/<name>_cad.stl    the same solid tessellated, for a viewer
    <out>/<name>_cad.json   the summary: scores, notes, file names — or the honest refusal

The summary's "ok" is false when featuretree cannot describe the part; "reason" then says
why in the recognizer's own words. No tree is ever emitted for a part it cannot describe.

CLI: scan_recover.py MESH.stl --out DIR [--name NAME]
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def _candidates(mesh):
    """Orientations worth trying: as-scanned, and each principal axis up or down."""
    import trimesh
    out = [("scan", np.eye(4)), ("scan-flip", trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))]
    T = mesh.principal_inertia_transform
    for k, name in enumerate(("pca-x", "pca-y", "pca-z")):
        for flip in (1, -1):
            R = np.eye(4)
            if k == 0:
                R = trimesh.transformations.rotation_matrix(flip * math.pi / 2, [0, 1, 0])
            elif k == 1:
                R = trimesh.transformations.rotation_matrix(flip * math.pi / 2, [1, 0, 0])
            elif flip < 0:
                R = trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])
            out.append((f"{name}{'+' if flip > 0 else '-'}", R @ T))
    return out


def _stand(mesh, M):
    m = mesh.copy()
    m.apply_transform(M)
    m.apply_translation([0.0, 0.0, -float(m.bounds[0][2])])
    return m


def _prism(mesh, name, turned_reason):
    """The prismatic path (prism_recognize): tried whenever the turned-part path refuses.
    Returns a summary triple either way; summary["ok"] says whether it claimed a model."""
    import prism_recognize
    import sdf_recognize
    notes = []
    print("PROGRESS 30 75 60 Prismatic recognition (ray-marched occupancy)", flush=True)
    try:
        spec, oriented, cmp_, label, field = prism_recognize.recognise(mesh, name, notes)
    except ValueError as e:
        return {"ok": False, "name": name,
                "reason": f"turned path: {turned_reason}; prismatic path: {e}"}, None, None
    dev = sdf_recognize.deviation(oriented, spec)
    method = "prismatic"
    if dev["p90_mm"] > 0.5 and cmp_["iou_pct"] >= 85.0:
        # the shell signature: the filled field agrees but recorded points sit deep inside
        print("PROGRESS 70 80 40 Recovering the cavity from unexplained scan points", flush=True)
        spec2, did = prism_recognize.cavity_recover(spec, oriented, *field, notes)
        if did:
            dev2 = sdf_recognize.deviation(oriented, spec2)
            if dev2["p90_mm"] < dev["p90_mm"]:
                spec, dev, method = spec2, dev2, "prismatic-shelled"
    ok = dev["p90_mm"] <= 0.5 and not math.isnan(cmp_["dvol_pct"]) and (
        cmp_["iou_pct"] >= 90.0 or method == "prismatic-shelled")
    if not ok:
        import re
        reason = (f"prismatic tree built but it misses the scan: field IoU {cmp_['iou_pct']}% "
                  f"(claim bar 90%), 90th-percentile deviation {dev['p90_mm']} mm (bar 0.5) "
                  "— no model")
        lv = re.search(r"(\d+) level\(s\)", " ".join(notes))
        if lv and int(lv.group(1)) > 12:
            reason += (f"; the cross-section varies continuously along the best axis "
                       f"({lv.group(1)} levels) — a curved or moulded shell, outside the "
                       "prism vocabulary")
        return {"ok": False, "name": name, "axis": label,
                "reason": reason, "notes": notes}, None, None
    if method == "prismatic-shelled":
        notes.append("verified by point deviation; field IoU is against the winding-filled "
                     "scan, which a shelled part cannot match")
    print("PROGRESS 75 90 30 Diffing the tree against the scan", flush=True)
    prism_recognize.diff_notes(oriented, spec, notes)
    return {"ok": True, "name": name, "axis": label, "method": method,
            "features": len(spec["features"]), "notes": notes,
            "iou_pct": cmp_["iou_pct"], "dvol_pct": cmp_["dvol_pct"],
            "deviation_mm": {k: dev[k] for k in ("median_mm", "p90_mm", "p99_mm")}}, spec, oriented


def recover(mesh_path, name=None):
    """(summary, spec, oriented_mesh): recognise `mesh_path` from its best orientation.
    The turned-part path runs first; when it refuses, the prismatic path (ray-marched
    occupancy, prism_recognize) gets the part. summary["ok"] is False — and spec is None —
    when neither path yields a tree it can defend."""
    import trimesh

    import mesh_compare
    name = name or os.path.splitext(os.path.basename(mesh_path))[0].lower()
    mesh = mesh_compare.load(mesh_path) if hasattr(mesh_compare, "load") else trimesh.load(mesh_path)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:                                   # scanner crumbs: keep every real patch
        biggest = max(len(p.faces) for p in parts)       # (a merged scan is SEVERAL patches —
        keep = [p for p in parts if len(p.faces) >= 0.05 * biggest]
        mesh = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]

    print(f"PROGRESS 0 30 {max(8, len(mesh.faces) // 60000)} Finding the part's axis", flush=True)
    best = None                                          # (cover, label, measured, oriented mesh)
    for label, M in _candidates(mesh):
        m = _stand(mesh, M)
        try:
            meas = mesh_compare.measure(m)
        except Exception:
            continue
        cover = sum(lv["z"][1] - lv["z"][0] for lv in meas["levels"])
        if best is None or cover > best[0]:
            best = (cover, label, meas, m)
    if best is None or not best[2]["levels"]:
        return _prism(mesh, name, "no orientation shows the part as steps along an axis")
    cover, label, measured, oriented = best
    h = float(oriented.extents[2])
    print(f"axis: {label} ({cover:.1f} of {h:.1f} mm in readable levels)", flush=True)
    if cover < 0.5 * h:                                  # a tree of slivers is not a model of the part
        return _prism(mesh, name, f"only {cover:.1f} of the part's {h:.1f} mm reads as "
                                  "steps along an axis")

    print(f"PROGRESS 30 60 20 Recognising the feature tree", flush=True)
    spec = notes = None
    tried = []
    for attempt in ("plain", "relief", "relief-envelope"):
        try:
            if attempt != "plain" and "relief" not in measured:
                measured["relief"] = mesh_compare.relief(oriented)
            spec, notes = mesh_compare.tree(measured, core="envelope" if attempt == "relief-envelope" else "auto")
            break
        except ValueError as e:
            tried.append(f"{attempt}: {e}")
    if spec is None:
        return _prism(mesh, name,
                      tried[-1].split(": ", 1)[1] if tried else "recognition refused")
    spec["name"] = name

    print(f"PROGRESS 60 90 30 Rebuilding the solid and scoring it", flush=True)
    try:
        score = mesh_compare.compare(spec, oriented)
    except Exception as e:
        return _prism(mesh, name, f"the turned tree does not rebuild into a valid solid "
                                  f"({type(e).__name__})")
    summary = {"ok": True, "name": name, "axis": label, "method": "turned",
               "features": len(spec["features"]), "notes": notes,
               "iou_pct": score["iou_pct"], "dvol_pct": score["dvol_pct"]}
    return summary, spec, oriented


def main():
    ap = argparse.ArgumentParser(description="Recover a CAD model (feature tree + STEP) from a scan mesh.")
    ap.add_argument("mesh")
    ap.add_argument("--out", required=True, help="directory the results are written into")
    ap.add_argument("--name", help="base name for the outputs (default: the mesh's name)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary, spec, oriented = recover(a.mesh, a.name)
    name = summary["name"]
    if summary["ok"]:
        import b3d_emit
        from build123d import export_step
        part, _ = b3d_emit.emit(spec)
        with open(os.path.join(a.out, f"{name}.ir.json"), "w") as fh:
            json.dump(spec, fh, indent=1)
        export_step(part, os.path.join(a.out, f"{name}.step"))
        vs, ts = part.tessellate(0.05, 0.1)
        import trimesh
        trimesh.Trimesh(np.array([[v.X, v.Y, v.Z] for v in vs]), np.array(ts)).export(
            os.path.join(a.out, f"{name}_cad.stl"))
        summary["files"] = {k: f"{name}{s}" for k, s in
                            (("ir", ".ir.json"), ("step", ".step"), ("stl", "_cad.stl"))}
        print(f"{name}: {summary['features']} features, overlap {summary['iou_pct']}%, "
              f"volume {summary['dvol_pct']:+}% -> {name}.step", flush=True)
        for n in summary["notes"]:
            print(f"  note: {n}", flush=True)
    else:
        print(f"{name}: no CAD model: {summary['reason']}", flush=True)
    with open(os.path.join(a.out, f"{name}_cad.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    sys.exit(0 if summary["ok"] else 3)


if __name__ == "__main__":
    main()
