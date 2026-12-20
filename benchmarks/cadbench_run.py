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


class Worker:
    """One persistent worker process; the owning thread feeds it parts."""

    def __init__(self, out_dir, timeout):
        self.out_dir, self.timeout, self.p = out_dir, timeout, None

    def _spawn(self):
        self.p = subprocess.Popen(
            [sys.executable, __file__, "--worker", self.out_dir, "--out", self.out_dir],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, start_new_session=True)

    def _kill(self):
        if self.p is not None:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except Exception:
                self.p.kill()
            self.p.wait()
            self.p = None

    def run(self, step_path, file_id):
        import selectors
        t0 = time.time()
        if self.p is None or self.p.poll() is not None:
            self._spawn()
        try:
            self.p.stdin.write(f"{step_path}\t{file_id}\n")
            self.p.stdin.flush()
            sel = selectors.DefaultSelector()
            sel.register(self.p.stdout, selectors.EVENT_READ)
            rec = None
            while rec is None:
                left = self.timeout - (time.time() - t0)
                if left <= 0 or not sel.select(left):
                    self._kill()
                    rec = {"verified": False, "reason": f"timeout after {self.timeout}s"}
                    break
                line = self.p.stdout.readline()
                if not line:                                  # EOF: the worker died
                    self._kill()
                    rec = {"verified": False, "reason": "worker crashed"}
                elif line.startswith("@@REC@@"):
                    rec = json.loads(line[len("@@REC@@"):])
        except Exception as e:
            self._kill()
            rec = {"verified": False, "reason": f"{type(e).__name__}: {e}"}
        rec.update({"file_id": file_id, "seconds": round(time.time() - t0, 1)})
        return rec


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


def worker_loop(out_dir):
    """Persistent worker: import the CAD stack once, then one part per stdin line
    ("step_path\\tname"), one @@REC@@-tagged JSON line per part on stdout. The risky
    OCC calls inside recognition still run in forkserver children, so a segfault
    there costs a candidate, not this worker; if the worker itself dies, the parent
    respawns it and the part is recorded as crashed."""
    sys.path.insert(0, str(HERE))
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        step_path, name = line.split("\t")
        try:
            single(step_path, out_dir, name, tag="@@REC@@")
        except BaseException as e:   # keep serving: one bad part must not end the worker
            print("@@REC@@" + json.dumps({"verified": False,
                  "reason": f"{type(e).__name__}: {e}"}), flush=True)


def single(step_path, out_dir, name, tag=""):
    """Worker body: recognise one STEP, emit the rebuilt solid, print one JSON line."""
    sys.path.insert(0, str(HERE))
    import numpy as np
    import trimesh

    import b3d_emit
    import step_recognize

    # Normalized-unit datasets (CADBench bench0/bench1B: parts ~2 units across) sit
    # below the recognizer's millimetre-calibrated tolerances; recognise them scaled
    # up and scale the emitted mesh back so downstream scoring sees original units.
    sfac = 1.0
    from build123d import import_step, export_step, scale as _b3d_scale
    shp = import_step(step_path)
    bb = shp.bounding_box()
    diag = (bb.size.X ** 2 + bb.size.Y ** 2 + bb.size.Z ** 2) ** 0.5
    if 0 < diag < 20.0:
        sfac = 100.0 / diag
        scaled = Path(out_dir) / "steps_scaled"
        scaled.mkdir(parents=True, exist_ok=True)
        step_path = str(scaled / f"{name}.step")
        export_step(_b3d_scale(shp, sfac), step_path)
    del shp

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
        trimesh.Trimesh(np.array([[v.X, v.Y, v.Z] for v in vs]) / sfac, np.array(ts)).export(
            gen / f"{name}.stl")
        with open(gen / f"{name}.ir.json", "w") as fh:
            json.dump(spec, fh)
        rec["emitted"] = True
    if sfac != 1.0:
        rec["scale"] = round(sfac, 3)
    print(tag + json.dumps(rec), flush=True)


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
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--fresh-process", action="store_true",
                    help="one fresh process per part (the old, slow isolation)")
    a = ap.parse_args()
    if a.worker:
        return worker_loop(a.worker)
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
    if a.fresh_process:
        runner = lambda sp, fid: one(sp, str(out), fid, a.timeout)
    else:
        import threading
        _local = threading.local()
        def runner(sp, fid):
            w = getattr(_local, "w", None)
            if w is None:
                w = _local.w = Worker(str(out), a.timeout)
            return w.run(sp, fid)
    with open(rec_path, "a") as log, ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(runner, sp, fid) for sp, fid in todo]
        for i, f in enumerate(futs, 1):
            rec = f.result()
            n_ok += bool(rec.get("emitted"))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {n_ok} emitted", flush=True)


if __name__ == "__main__":
    main()
