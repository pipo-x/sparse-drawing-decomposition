"""Run the sparse rebuild on the many-symbols benchmark (the same reads as SAM 3's run in drawing-visual-search).

usage: python eval/run_bench.py cand <r> [--only dev|test|all]           candidate positions of every stamp, cached per read
       python eval/run_bench.py pursue <configs.json> <out dir> [--only dev|test|all]

A read = one labelled sheet ("unit", the first example per symbol type) and one of its searched sheets.
Split and file locations: bench.py.
configs.json: [{"name", "kind": "tm" | "mp", "r", "scales": [..], "geometry": bool, "alpha", "rho", "tau" (optional)}]
  tau = the lowest fit a candidate needs to take part (default: all candidates, fit >= mp_lib.TAU_MIN)
  tm  = template matching with no sparsity: every candidate, one box per spot within each type
  mp  = sparse pursuit (mp_lib.pursue), with ("geometry": true) or without line tokens
  The configs used are in eval/configs/: step1.json (tolerance and scales), step2.json (alpha, rho, tau), final.json.
Writes <out dir>/<name>.json in score_multi's record format (every asked type present, possibly with no box).
Processes: one per read, cv2 single-threaded, SDD_POOL processes at once (default 4).
Cost, measured on a laptop with 9 processes: "cand 1" over all 245 reads took 49 minutes; "pursue" with the 12
      step-1 configs over the 132 DEV reads took 27 minutes.
Does not check: accuracy (eval_halves.py scores the records).
"""

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import bench as B  # noqa: E402
import mp_lib as M  # noqa: E402

POOL = int(os.environ.get("SDD_POOL", "4"))


def reads(only):
    sp = B.split()
    rs = [(u["unit"], f) for u in B.units().values() for f in u["search"] if only == "all" or sp[u["unit"]] == only]
    if not rs:
        sys.exit("no read selected: that is a failure, not a result")
    return rs


def setup(unit, r):
    u = B.units()[unit]
    lab = M.ink_of(M.load_gray(B.BENCH / "images" / u["label"]))
    classes = [(c["cls"], c["examples"][0]) for c in u["classes"]]
    L, k = M.unit_sizes([b for _, b in classes], lab)
    stamps, left = M.make_stamps(lab, M.geometry(lab, L, k), classes, r)
    return u, classes, L, k, stamps, left


def init():
    cv2.setNumThreads(1)


def job_cand(args):
    unit, image, r = args
    out = B.CACHE / f"r{r}" / f"{unit}__{image}.npz"
    if out.exists():
        return unit, image, "cached", 0
    t0 = time.time()
    u, classes, L, k, stamps, left = setup(unit, r)
    ink = M.ink_of(M.load_gray(B.BENCH / "images" / image))
    D = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    si, xs, ys, fs = M.candidates(D, stamps)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, si=si, x=xs, y=ys, fit=fs, L=L, k=k, n_stamps=len(stamps),
                        left=json.dumps(left))
    tmp.rename(out)
    return unit, image, f"{len(si):,} candidates, {len(stamps)} stamps", round(time.time() - t0)


def job_pursue(args):
    unit, image, configs = args
    res = {}
    by_r = {}
    for c in configs:
        by_r.setdefault(c["r"], []).append(c)
    ink = M.ink_of(M.load_gray(B.BENCH / "images" / image))
    for r, cs in by_r.items():
        u, classes, L, k, stamps, left = setup(unit, r)
        z = np.load(B.CACHE / f"r{r}" / f"{unit}__{image}.npz")
        if int(z["n_stamps"]) != len(stamps):
            raise SystemExit(f"{unit} {image}: cached candidates were made with other stamps")
        cand_all = (z["si"], z["x"], z["y"], z["fit"])
        geo = M.geometry(ink, L, k)
        scale_of = np.array([s["scale"] for s in stamps])
        for c in cs:
            keep = np.isin(scale_of[cand_all[0]], c["scales"]) if len(cand_all[0]) else np.zeros(0, bool)
            keep &= cand_all[3] >= c.get("tau", 0.0)                # lowest fit a candidate needs to take part
            cand = tuple(a[keep] for a in cand_all)
            if c["kind"] == "tm":
                idx = M.nms_by_type(cand, stamps)
            else:
                R = (ink & (1 - geo)).astype(np.uint8) if c["geometry"] else ink.copy()
                idx = M.pursue(R, cand, stamps, r, c["alpha"], c["rho"])
            b = M.boxes_of(idx, cand, stamps)
            res[c["name"]] = {cls: b.get(cls, []) for cls, _ in classes}
    return unit, image, res


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else "all"
    rs = reads(only)
    us = B.units()
    size = {(k, f): len(us[k]["classes"]) * (1 if us[k]["source"] == "fpc" else 25) for k, f in rs}
    rs.sort(key=lambda t: -size[t])                                     # big reads first, for an even load
    t0 = time.time()
    with mp.get_context("spawn").Pool(POOL, initializer=init) as pool:
        if cmd == "cand":
            r = int(sys.argv[2])
            for n, (unit, image, what, sec) in enumerate(pool.imap_unordered(job_cand, [(k, f, r) for k, f in rs]), 1):
                print(f"{n}/{len(rs)} {unit} {image}: {what}, {sec}s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
        elif cmd == "pursue":
            configs = json.loads(Path(sys.argv[2]).read_text())
            out = Path(sys.argv[3])
            out.mkdir(parents=True, exist_ok=True)
            recs = {c["name"]: [] for c in configs}
            for n, (unit, image, res) in enumerate(pool.imap_unordered(job_pursue, [(k, f, configs) for k, f in rs]), 1):
                for name, per in res.items():
                    for cls, boxes in per.items():
                        recs[name].append({"arm": name, "unit": unit, "source": us[unit]["source"], "cls": cls,
                                           "image": image, "boxes": boxes})
                if n % 20 == 0 or n == len(rs):
                    print(f"{n}/{len(rs)} reads (total {(time.time() - t0) / 60:.1f} min)", flush=True)
            for name, rr in recs.items():
                done = sorted({f"{name}|{x['unit']}" for x in rr})
                (out / f"{name}.json").write_text(json.dumps({"preds": rr, "skipped": [], "done": done, "planned": done,
                                                              "pages": 0, "config": next(c for c in configs if c["name"] == name)}))
            print("wrote", len(recs), "configs to", out)
        else:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
