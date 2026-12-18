"""cadbench_score.py — score cadbench_run.py outputs with CADBench's OWN metric code.

Runs in a modern-Python venv holding the official dependencies (pymeshlab for
alpha_wrap, open3d for point sampling, manifold3d for booleans). The per-part
sequence replays CADBenchEval/CADBench/Eval/_main.py verbatim: alpha-wrap both
meshes, bbox-normalize the ground truth, IoU/Chamfer both ways (max/min), surface
IoU, then inertia alignment for the Aligned metrics. A part with no generated
solid (featuretree refused, crashed or timed out) scores 0 IoU / 0 SIoU, exactly
as the official harness scores a failed program.

    cadbench_score.py RUN_DIR --cadbench-repo PATH [--out metrics.json]

Aggregates follow the paper: median IoU / Surface IoU with failures as zero,
median Chamfer over scored parts only, VSR = parts with a valid solid.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--cadbench-repo", required=True)
    ap.add_argument("--out")
    ap.add_argument("--records", help="records file (default <run_dir>/records.jsonl)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.cadbench_repo) / "CADBenchEval"))
    import trimesh
    from CADBench.Eval.geometry._utils import (align_shapes, alpha_wrap,
                                               chamfer_distance, iou,
                                               normalize_shape_bounding_box,
                                               surface_iou)

    run = Path(a.run_dir)
    records = [json.loads(l) for l in open(a.records or run / "records.jsonl") if l.strip()]
    per, ious, sious, cds, n_valid = [], [], [], [], 0
    for i, rec in enumerate(records, 1):
        fid = rec["file_id"]
        row = {"file_id": fid, "emitted": bool(rec.get("emitted")),
               "verified": rec.get("verified"), "featuretree_reason": rec.get("reason", "")}
        gen_p = run / "gen" / f"{fid}.stl"
        try:
            if not gen_p.exists():
                raise FileNotFoundError("no generated solid")
            gt = trimesh.load(run / "gt" / f"{fid}.stl", force="mesh")
            gen = trimesh.load(gen_p, force="mesh")
            gt = alpha_wrap(gt)
            gen = alpha_wrap(gen)
            gt = normalize_shape_bounding_box(gt)
            iou_score = iou(gen, gt)
            cd_score = chamfer_distance(gen, gt)
            gen = normalize_shape_bounding_box(gen)
            bbox_iou = max(iou(gen, gt), iou_score)
            bbox_cd = min(chamfer_distance(gen, gt), cd_score)
            bbox_siou = surface_iou(gen, gt)
            try:
                aligned, _ = align_shapes(gen, gt)
                al_iou = iou(aligned, gt)
                al_cd = chamfer_distance(aligned, gt)
                al_siou = surface_iou(aligned, gt)
            except Exception:
                al_iou, al_cd, al_siou = bbox_iou, bbox_cd, bbox_siou
            al_iou = max(al_iou, bbox_iou)
            al_cd = min(al_cd, bbox_cd)
            al_siou = max(al_siou, bbox_siou)
            row.update({"aligned_iou": round(float(al_iou), 4),
                        "aligned_cd": round(float(al_cd), 5),
                        "aligned_siou": round(float(al_siou), 4),
                        "naive_iou": round(float(bbox_iou), 4), "status": 1})
            ious.append(al_iou)
            sious.append(al_siou)
            cds.append(al_cd)
            n_valid += 1
        except Exception as e:
            row.update({"aligned_iou": 0.0, "aligned_siou": 0.0,
                        "status": 0, "error": f"{type(e).__name__}: {e}"})
            ious.append(0.0)
            sious.append(0.0)
        per.append(row)
        if i % 10 == 0 or i == len(records):
            print(f"  scored {i}/{len(records)}", flush=True)

    summary = {
        "parts": len(records),
        "VSR": round(n_valid / len(records), 4) if records else 0.0,
        "median_aligned_IoU_failures_as_0": round(float(np.median(ious)), 4),
        "mean_aligned_IoU_failures_as_0": round(float(np.mean(ious)), 4),
        "median_aligned_SIoU_failures_as_0": round(float(np.median(sious)), 4),
        "median_aligned_CD_scored_only": round(float(np.median(cds)), 5) if cds else None,
        "featuretree_verified_rate": round(
            sum(1 for r in records if r.get("verified")) / len(records), 4) if records else 0.0,
    }
    out = {"summary": summary, "per_item": per}
    path = a.out or str(run / "metrics.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
