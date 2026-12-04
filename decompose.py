"""Rebuild one drawing (or one region of it) as a sparse overlay of vocabulary tokens; the symbol tokens placed are the
detections.

usage:
  python decompose.py SHEET.png --examples EXAMPLES.json [--label LABEL.png] [options]
  python decompose.py SHEET.png --tokens TOKEN_DIR [options]

Two ways to give the symbol tokens (the line tokens are always built by rule, see mp_lib.py):
  --examples  a JSON file {"examples": {name: [x0, y0, x1, y1], ...}}: one box per symbol type on a labelled sheet
              (--label, default: SHEET itself). This is how the benchmark was run. Ink of the labelled sheet that the
              line tokens explain (a wire through the box) is taken out of the stamp.
  --tokens    a folder of pictures, one symbol per file, dark ink on a light background; the file name is the
              symbol's name. For example clean legend symbols cut from the legend of the sheet set.
Options:
  --region x0 y0 x1 y1   search only this part of SHEET (boxes are reported in SHEET pixels)
  --r 1                  matching tolerance in pixels
  --alpha 0.5            weight of the stamp ink missing from the drawing
  --rho 0.5              sparsity price: a token must explain at least this share of its own ink as new ink
  --scales 1.0           stamp sizes tried (the benchmark found 0.8 and 1.25 hurt)
  --min-score 0.7        keep detections with score >= this; score = (fit - 0.6) / 0.4. The benchmark's cut-offs,
                         chosen on its tuning half, were 0.65 (P&ID), 0.7 (second electrical drawing), 0.85 (floor
                         plans) and 0.925 (school electrical, merged way)
  --no-lines             no line tokens (ablation)
  --every-match          no sparsity: every match kept, one box per spot within each type (ablation)
  --out FILE.json        write the detections (default: print them)
  --draw FILE.png        write the searched region with the detections boxed
Settings default to the ones chosen on the benchmark's tuning half (r = 1, alpha = 0.5, rho = 0.5, scale 1 only).
Does not check: whether a detection is right (there is no answer key here); see eval/ for the scored benchmark.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mp_lib as M  # noqa: E402

COLOURS = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (242, 166, 0), (238, 127, 172), (0, 138, 23),
           (106, 76, 226), (236, 70, 71)]


def vocab_from_examples(label_gray, examples, r, scales):
    """examples: {name: box}. -> dict with classes, stamps, left, L, k, label_ink, label_geo."""
    classes = [(c, b) for c, b in examples.items()]
    lab = M.ink_of(label_gray)
    L, k = M.unit_sizes([b for _, b in classes], lab)
    geo = M.geometry(lab, L, k)
    stamps, left = M.make_stamps(lab, geo, classes, r, scales)
    return {"classes": classes, "stamps": stamps, "left": left, "L": L, "k": k, "label_ink": lab, "label_geo": geo}


def vocab_from_folder(folder, r, scales):
    """One picture per token. The tokens are laid side by side on a blank canvas, which then serves as the labelled
    sheet. Each token's ink is taken against its own border grey, so a grey paper background is not ink."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not files:
        sys.exit(f"no picture in {folder}: that is a failure, not a result")
    inks = []
    for p in files:
        g = M.load_gray(p)
        border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
        inks.append((p.stem, M.ink_of(g, median=np.median(border))))
    pad = 8
    H = max(a.shape[0] for _, a in inks) + 2 * pad
    W = sum(a.shape[1] + pad for _, a in inks) + pad
    canvas = np.zeros((H, W), np.uint8)
    examples, x = {}, pad
    for name, a in inks:
        canvas[pad:pad + a.shape[0], x:x + a.shape[1]] = a
        examples[name] = [x, pad, x + a.shape[1], pad + a.shape[0]]
        x += a.shape[1] + pad
    classes = list(examples.items())
    L, k = M.unit_sizes([b for _, b in classes], canvas)
    geo = M.geometry(canvas, L, k)
    stamps, left = M.make_stamps(canvas, geo, classes, r, scales)
    return {"classes": classes, "stamps": stamps, "left": left, "L": L, "k": k, "label_ink": canvas, "label_geo": geo}


def decompose(gray, vocab, r=1, alpha=0.5, rho=0.5, lines=True, sparse=True, on_place=None):
    """-> dict: ink, geo (line-token ink), cand, placed (candidate indices), residual (ink left unexplained)."""
    ink = M.ink_of(gray)
    D = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    cand = M.candidates(D, vocab["stamps"])
    geo = M.geometry(ink, vocab["L"], vocab["k"]) if lines else np.zeros_like(ink)
    R = (ink & (1 - geo)).astype(np.uint8)
    start = R.copy()
    if sparse:
        placed = M.pursue(R, cand, vocab["stamps"], r, alpha, rho, on_place=on_place)
    else:
        placed = M.nms_by_type(cand, vocab["stamps"])
    return {"ink": ink, "geo": geo & ink, "start": start, "cand": cand, "placed": placed, "residual": R}


def detections(res, vocab, min_score, offset=(0, 0)):
    out = []
    for cls, bs in M.boxes_of(res["placed"], res["cand"], vocab["stamps"]).items():
        for b in bs:
            if b[4] >= min_score:
                out.append({"cls": cls, "box": [b[0] + offset[0], b[1] + offset[1], b[2] + offset[0], b[3] + offset[1]],
                            "score": b[4]})
    return sorted(out, key=lambda d: (-d["score"], d["cls"]))


def font(size):
    for f in ("DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(gray, dets, names, offset, path):
    col = {c: COLOURS[i % len(COLOURS)] for i, c in enumerate(names)}
    im = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(im)
    f = font(14)
    for det in dets:
        x0, y0, x1, y1 = (det["box"][0] - offset[0], det["box"][1] - offset[1], det["box"][2] - offset[0],
                          det["box"][3] - offset[1])
        d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=col[det["cls"]], width=3)
        d.text((x0, max(0, y0 - 17)), det["cls"], fill=col[det["cls"]], font=f)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--examples")
    g.add_argument("--tokens")
    ap.add_argument("--label")
    ap.add_argument("--region", type=int, nargs=4)
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0])
    ap.add_argument("--min-score", type=float, default=0.7)
    ap.add_argument("--no-lines", action="store_true")
    ap.add_argument("--every-match", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--draw")
    a = ap.parse_args()

    sheet = M.load_gray(a.sheet)
    if a.examples:
        ex = json.loads(Path(a.examples).read_text())["examples"]
        vocab = vocab_from_examples(M.load_gray(a.label) if a.label else sheet, ex, a.r, tuple(a.scales))
    else:
        vocab = vocab_from_folder(a.tokens, a.r, tuple(a.scales))
    if not vocab["stamps"]:
        sys.exit("no usable token: that is a failure, not a result")
    x0, y0, x1, y1 = a.region if a.region else (0, 0, sheet.shape[1], sheet.shape[0])
    gray = sheet[y0:y1, x0:x1]
    if gray.size == 0:
        sys.exit("the region is empty")
    res = decompose(gray, vocab, a.r, a.alpha, a.rho, lines=not a.no_lines, sparse=not a.every_match)
    dets = detections(res, vocab, a.min_score, (x0, y0))
    names = [c for c, _ in vocab["classes"]]
    out = {"sheet": Path(a.sheet).name, "region": [x0, y0, x1, y1],
           "settings": {"r": a.r, "alpha": a.alpha, "rho": a.rho, "scales": a.scales, "min_score": a.min_score,
                        "lines": not a.no_lines, "sparse": not a.every_match},
           "vocabulary": names, "line_length_px": vocab["L"], "left_out": vocab["left"],
           "candidates": int(len(res["cand"][0])), "placed": len(res["placed"]),
           "ink_px": int(res["ink"].sum()), "line_px": int(res["geo"].sum()),
           "left_unexplained_px": int(res["residual"].sum()), "detections": dets}
    print(f"{len(names)} symbol tokens, {len(vocab['stamps'])} poses, {out['candidates']} candidate placements, "
          f"{out['placed']} placed, {len(dets)} kept at score >= {a.min_score}", file=sys.stderr)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    else:
        print(json.dumps(out, indent=1))
    if a.draw:
        draw(gray, dets, names, (x0, y0), a.draw)


if __name__ == "__main__":
    main()
