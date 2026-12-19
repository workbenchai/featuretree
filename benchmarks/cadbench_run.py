"""cadbench_run.py — featuretree over a CADBench shard: STEP in, rebuilt solid out.

Stage 1 of the CADBench entry (https://huggingface.co/datasets/DeCoDELab/CADBench).
Reads parquet shard(s), runs the STEP recognizer on each part in its OWN subprocess
(an OCC crash or hang costs that part, never the run), and writes per part:

    <out>/gt/<file_id>.stl      the benchmark's ground-truth tessellation, as shipped
    <out>/gen/<file_id>.stl     featuretree's rebuilt solid (absent on refusal)
    <out>/gen/<file_id>.ir.json the recovered feature tree
    <out>/records.jsonl         one line per part: verified, reason, features, seconds

Scoring happens separately (cadbench_score.py, official CADBench metric code).

    cadbench_run.py SHARD.parquet [...] --out DIR [--limit N] [--workers W]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def one(step_path, out_dir, file_id, timeout):
    """Run the single-part worker in a fresh process; returns the record dict.

    The worker spawns its own _isolated grandchildren, so it gets a fresh process
    GROUP and a timeout kills the whole group -- subprocess.run's own timeout only
    killed the direct child, orphaning grandchildren that spun for hours (48 of
    them wedged the first campaign box)."""
    t0 = time.time()
    try:
        p = subprocess.Popen(
            [sys.executable, __file__, "--single", step_path, "--out", out_dir,
             "--name", file_id],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True)
        try:
            out_s, _ = p.communicate(timeout=timeout)
            line = (out_s.strip().splitlines() or ["{}"])[-1]
            rec = json.loads(line) if line.startswith("{") else {
                "verified": False, "reason": f"worker died (exit {p.returncode})"}
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                p.kill()
            p.communicate()
            rec = {"verified": False, "reason": f"timeout after {timeout}s"}
    except Exception as e:
        rec = {"verified": False, "reason": f"{type(e).__name__}: {e}"}
    rec.update({"file_id": file_id, "seconds": round(time.time() - t0, 1)})
    return rec


def single(step_path, out_dir, name):
    """Worker body: recognise one STEP, emit the rebuilt solid, print one JSON line."""
    sys.path.insert(0, str(HERE))
    import numpy as np
    import trimesh

    import b3d_emit
    import step_recognize
    spec, report = step_recognize.recognize(step_path, name=name)
    rec = {"verified": bool(report.get("verified")),
           "reason": report.get("reason", ""),
           "features": len(spec["features"]) if spec else 0,
           "gates": {k: report[k] for k in ("dvol_pct", "iou_pct") if k in report}}
    if spec:
        part, _ = b3d_emit.emit(spec)
        vs, ts = part.tessellate(0.05, 0.1)
        gen = Path(out_dir) / "gen"
        gen.mkdir(parents=True, exist_ok=True)
        trimesh.Trimesh(np.array([[v.X, v.Y, v.Z] for v in vs]), np.array(ts)).export(
            gen / f"{name}.stl")
        with open(gen / f"{name}.ir.json", "w") as fh:
            json.dump(spec, fh)
        rec["emitted"] = True
    print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps-list", help="text file of STEP paths (one per line) "
                                         "instead of parquet shards; file stem = id")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--name", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.single:
        return single(a.single, a.out, a.name)

    out = Path(a.out)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    steps_dir = out / "steps"
    steps_dir.mkdir(exist_ok=True)
    done = set()
    rec_path = out / "records.jsonl"
    if rec_path.exists():                                   # resume: skip finished parts
        done = {json.loads(l)["file_id"] for l in open(rec_path) if l.strip()}
    todo = []
    if a.steps_list:
        for line in open(a.steps_list):
            p = line.strip()
            if not p:
                continue
            fid = Path(p).stem
            if fid in done or (a.limit and len(todo) + len(done) >= a.limit):
                continue
            todo.append((p, fid))
    import pyarrow.parquet as pq
    for shard in a.shards:
        t = pq.read_table(shard, columns=["file_id", "step", "stl"])
        for fid, step_b, stl_b in zip(t.column("file_id").to_pylist(),
                                      t.column("step").to_pylist(),
                                      t.column("stl").to_pylist()):
            if fid in done or (a.limit and len(todo) + len(done) >= a.limit):
                continue
            sp = steps_dir / f"{fid}.step"
            if not sp.exists():
                sp.write_bytes(step_b)
            gt = out / "gt" / f"{fid}.stl"
            if not gt.exists():
                gt.write_bytes(stl_b)
            todo.append((str(sp), fid))
    print(f"{len(todo)} parts to run ({len(done)} already done)", flush=True)

    n_ok = 0
    with open(rec_path, "a") as log, ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(one, sp, str(out), fid, a.timeout) for sp, fid in todo]
        for i, f in enumerate(futs, 1):
            rec = f.result()
            n_ok += bool(rec.get("emitted"))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {n_ok} emitted", flush=True)


if __name__ == "__main__":
    main()
