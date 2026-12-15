"""Benchmark: featuretree vs a plain multimodal model (GPT-6.3 Astra) on scan-to-CAD.

Both contenders get the same part and are scored by the same judge:
  featuretree   scan mesh -> scan_recover.py -> solid        (refuses when it cannot describe)
  plain model   6 shaded renders + measured extents -> build123d code -> solid
The judge is mesh-vs-mesh: sliced volumetric overlap (IoU, spin-searched about Z) and volume
difference against the scan, the same numbers the scanner app shows. Coverage (produced a solid
at all) and accuracy are reported separately — a model that always answers and a tool that
refuses honestly must both be visible in the result.

  astra_bench.py PART.stl [PART2.stl ...] --out DIR [--model gpt-6.3-astra] [--skip-llm]

Needs OPENAI_API_KEY for the model side. Generated code is executed in a fresh empty
directory with `python -I` and a timeout; it must write result.stl and nothing else is read.
"""
import argparse
import base64
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
sys.path.insert(0, FT)

PROMPT = """You are reverse-engineering a machined part from a 3D scan.
The images are 6 shaded views of the scan (front, back, left, right, top, bottom).
The part's bounding box is {ex[0]:.1f} x {ex[1]:.1f} x {ex[2]:.1f} mm; the scan's volume is ~{vol:.0f} mm^3.
Write a complete Python script using build123d that models this part at true scale in mm and ends with:
    from build123d import export_stl
    export_stl(part, "result.stl")
where `part` is the finished solid. Reply with ONLY the Python code, no fences, no commentary."""


def renders(mesh, out_dir):
    """Six shaded axis views of the mesh, saved as PNGs; returns their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    views = [("front", 0, -90), ("back", 0, 90), ("left", 0, 180), ("right", 0, 0),
             ("top", 89, -90), ("bottom", -89, -90)]
    tri = mesh.vertices[mesh.faces]
    c, r = mesh.bounds.mean(0), mesh.extents.max() * 0.62
    paths = []
    for name, elev, azim in views:
        fig = plt.figure(figsize=(5, 5), facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        ax.add_collection3d(Poly3DCollection(tri, facecolors="#9aa8b5", shade=True,
                            lightsource=matplotlib.colors.LightSource(azdeg=35, altdeg=55)))
        for setl, i in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            setl(c[i] - r, c[i] + r)
        ax.set_axis_off()
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=9)
        p = os.path.join(out_dir, f"view_{name}.png")
        fig.savefig(p, dpi=90, facecolor="white")
        plt.close(fig)
        paths.append(p)
    return paths


def ask_model(model, prompt, image_paths):
    """The model's code answer for the prompt + images (OpenAI API, key from the environment)."""
    import urllib.request
    content = [{"type": "input_text", "text": prompt}]
    for p in image_paths:
        b = base64.b64encode(open(p, "rb").read()).decode()
        content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b}"})
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps({"model": model, "input": [{"role": "user", "content": content}]}).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                 "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    text = "".join(c.get("text", "") for item in r.get("output", [])
                   for c in item.get("content", []) if isinstance(c, dict))
    return _strip_fences(text)


def _strip_fences(text):
    return text.strip().removeprefix("```python").removeprefix("```").removesuffix("```").strip()


def ask_cli(model, prompt, image_paths):
    """The same question through the codex CLI (`codex exec`), using its own login instead of an
    API key. Read-only sandbox and a reply-only prompt keep it a plain model call, not an agent run."""
    out = tempfile.mktemp(suffix=".txt")
    cmd = ["codex", "exec", "-m", model, "-s", "read-only", "--skip-git-repo-check", "-o", out]
    for p in image_paths:
        cmd += ["-i", p]
    cmd.append("-")                                       # the prompt rides stdin: a variadic -i eats a positional one
    subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                   input=prompt + "\nDo not run any tools or commands; reply with only the code.")
    text = open(out).read() if os.path.exists(out) else ""
    os.path.exists(out) and os.unlink(out)
    return _strip_fences(text)


def run_code(code, timeout=180):
    """Execute untrusted generated code in a fresh empty dir with -I; returns result.stl path or None."""
    d = tempfile.mkdtemp(prefix="astra_part_")
    with open(os.path.join(d, "gen.py"), "w") as fh:
        fh.write(code)
    try:
        r = subprocess.run([sys.executable, "-I", "gen.py"], cwd=d, timeout=timeout,
                           capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    out = os.path.join(d, "result.stl")
    if r.returncode != 0 or not os.path.exists(out):
        return None, (r.stderr or r.stdout or "no result.stl").strip()[-300:]
    return out, None


def mesh_iou(scan, cad, n=80):
    """compare()'s judge for two meshes: centred, stood on z=0, spin about Z searched;
    open scan bands (no closed cross-section inside the scan's own height) are skipped."""
    import mesh_compare
    from shapely import affinity
    top = max(scan.extents[2], cad.extents[2])
    zs = (np.arange(n) + 0.5) * top / n

    def cut(m):
        c = (m.bounds[0] + m.bounds[1]) / 2
        return [affinity.translate(s, -c[0], -c[1]).simplify(0.02) if s is not None else None
                for s in mesh_compare.slices(m, zs + m.bounds[0][2])]

    sa, sb = cut(scan), cut(cad)

    def iou(deg, idx):
        inter = union = 0.0
        for i in idx:
            p, q = sa[i], sb[i]
            if p is None and zs[i] < scan.extents[2]:
                continue
            if p is None or q is None:
                union += (p or q).area if (p or q) is not None else 0.0
                continue
            q = affinity.rotate(q, deg, origin=(0, 0))
            inter += p.intersection(q).area
            union += p.union(q).area
        return inter / union if union else 0.0

    few = range(0, n, max(1, n // 10))
    best = max(np.arange(0, 360, 2.0), key=lambda d: iou(d, few))
    best = max(np.arange(best - 2, best + 2.01, 0.25), key=lambda d: iou(d, few))
    va = float(np.mean([s.area for s in sa if s is not None])) * float(scan.extents[2])
    vb = float(np.mean([s.area for s in sb if s is not None])) * float(cad.extents[2])
    return {"iou_pct": round(100 * iou(best, range(n)), 2),
            "dvol_pct": round(100 * (vb - va) / va, 2)}


def main():
    import trimesh
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--skip-llm", action="store_true", help="featuretree side only (no API key needed)")
    ap.add_argument("--cli", action="store_true", help="call the model through `codex exec` (its login) instead of the HTTP API")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for part in a.parts:
        name = os.path.splitext(os.path.basename(part))[0]
        scan = trimesh.load(part)
        if isinstance(scan, trimesh.Scene):
            scan = scan.dump(concatenate=True)
        row = {"part": name, "extents_mm": [round(float(e), 2) for e in scan.extents]}

        ft_dir = os.path.join(a.out, "featuretree")
        cad_json = os.path.join(ft_dir, f"{name}_cad.json")
        if not os.path.exists(cad_json):                 # an earlier run's answer is reused as-is
            subprocess.run([sys.executable, os.path.join(FT, "scan_recover.py"), part,
                            "--out", ft_dir, "--name", name], capture_output=True, text=True)
        ft = json.load(open(cad_json)) if os.path.exists(cad_json) else {"ok": False, "reason": "crashed"}
        if ft.get("ok"):
            cad = trimesh.load(os.path.join(ft_dir, ft["files"]["stl"]))
            row["featuretree"] = {"answered": True, **mesh_iou(scan, cad), "features": ft["features"]}
        else:
            row["featuretree"] = {"answered": False, "reason": ft.get("reason")}

        if not a.skip_llm:
            rdir = os.path.join(a.out, f"renders_{name}")
            os.makedirs(rdir, exist_ok=True)
            views = renders(scan, rdir)
            ask = ask_cli if a.cli else ask_model
            code = ask(a.model, PROMPT.format(ex=scan.extents, vol=abs(scan.volume)), views)
            with open(os.path.join(a.out, f"{name}_{a.model}.py"), "w") as fh:
                fh.write(code)
            stl, err = run_code(code)
            if stl:
                kept = os.path.join(a.out, f"{name}_{a.model}.stl")
                trimesh.load(stl).export(kept)           # keep the contender's solid for the record
                row[a.model] = {"answered": True, **mesh_iou(scan, trimesh.load(stl))}
            else:
                row[a.model] = {"answered": False, "reason": err}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"wrote {os.path.join(a.out, 'results.json')}")


if __name__ == "__main__":
    main()
