"""Every picture in the README, rebuilt from this repository's own code, example sheets and result files.

usage: python scripts/make_figures.py          (about a minute on a laptop CPU; writes docs/*.png and docs/figure_run.json)

Pictures of the method are made by RUNNING it (mp_lib, settings chosen on the benchmark's tuning half: r = 1 px,
scale 1 only, alpha = 0.5, rho = 0.5) on one region of each of two public US Army Corps of Engineers sheets in
examples/. The pursuit is logged step by step through mp_lib.pursue's on_place hook.
  how_it_works_layers.png   the region = line tokens + symbol tokens + what is left
  how_it_works_vocab.png    the vocabulary: each example as cut, the stamp made from it, and the line-token rule
  how_it_works_steps.png    the greedy pursuit: what is explained and what ink is left after 0, 1, 3, 6, 11 and all steps
  how_it_works_result.png   every token placed, and the ones kept at the cut-off
  why_sparsity.png          the same region with every match kept vs with the sparsity price
  floor_plan_failure.png    a floor-plan region: no line tokens / every token placed / kept, with the misses ringed
  results_f1_by_set.png     F1 by drawing set (results/final_test.json): this method vs SAM 3, and the two ablations
The misses ringed on the floor plan were marked by hand (MISSED_DOORS below): the sheet has no answer key.
Does not check: anything beyond these two regions; the pictures illustrate, the benchmark (eval/) measures.
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import decompose as DC  # noqa: E402
import mp_lib as M  # noqa: E402

DOCS = ROOT / "docs"
EX = ROOT / "examples"
R_TOL, ALPHA, RHO = 1, 0.5, 0.5
# palette (dataviz reference): slot 1 blue = this method / line tokens; neutral grey = comparison; text inks
BLUE, ORANGE, AQUA, VIOLET, MAGENTA = (37, 125, 224), (244, 114, 48), (0, 184, 148), (106, 76, 226), (238, 127, 172)
RED, GREEN = (236, 70, 71), (0, 138, 23)
INK, SOFT, PALE = (25, 25, 25), (102, 102, 102), (205, 205, 205)
SYMBOL_COLOURS = [ORANGE, AQUA, VIOLET, MAGENTA]
# floor-plan doors the method missed, ringed by hand in the figure (sheet pixels: centre x, centre y, radius)
MISSED_DOORS = [(1440, 435, 50), (1505, 475, 40), (1580, 495, 40), (1440, 910, 50), (1505, 875, 40), (2070, 678, 50),
                (1870, 1055, 50), (1705, 1270, 60)]


def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def rgb(gray, fade=1.0):
    g = gray.astype(np.float32)
    g = 255 - (255 - g) * fade
    return np.stack([g] * 3, -1).astype(np.uint8)


def paint(img, mask, colour):
    img[mask.astype(bool)] = colour
    return img


def white(h, w):
    return np.full((h, w, 3), 255, np.uint8)


def titled(arr, title, sub=None, pad=10, size=24):
    """A panel with a title line (and an optional second line) above it."""
    im = Image.fromarray(arr) if isinstance(arr, np.ndarray) else arr
    th = size + 14 + (size + 6 if sub else 0)
    out = Image.new("RGB", (im.width + 2 * pad, im.height + th + pad), "white")
    d = ImageDraw.Draw(out)
    d.text((pad, 6), title, fill=INK, font=font(size, True))
    if sub:
        d.text((pad, 6 + size + 6), sub, fill=SOFT, font=font(size - 4))
    out.paste(im, (pad, th))
    d.rectangle([pad - 1, th - 1, pad + im.width, th + im.height], outline=PALE, width=1)
    return out


def grid(panels, cols, gap=16):
    rows = [panels[i:i + cols] for i in range(0, len(panels), cols)]
    W = max(sum(p.width for p in r) + gap * (len(r) - 1) for r in rows)
    H = sum(max(p.height for p in r) for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (W, H), "white")
    y = 0
    for r in rows:
        x = 0
        for p in r:
            out.paste(p, (x, y))
            x += p.width + gap
        y += max(p.height for p in r) + gap
    return out


def save(im, name):
    DOCS.mkdir(exist_ok=True)
    im.save(DOCS / name, optimize=True)
    print("wrote", DOCS / name, im.size)


def stamp_mask(st, x, y, H, W):
    m = np.zeros((H, W), bool)
    h, w = st["h"], st["w"]
    m[y:y + h, x:x + w] = st["S"][:max(0, min(h, H - y)), :max(0, min(w, W - x))].astype(bool)
    return m


def run_region(spec_file):
    """Load a sheet, its example boxes and region; build the vocabulary; run the pursuit with a step log."""
    spec = json.loads((EX / spec_file).read_text())
    sheet = M.load_gray(EX / spec["sheet"])
    vocab = DC.vocab_from_examples(sheet, spec["examples"], R_TOL, (1.0,))
    x0, y0, x1, y1 = spec["region"]
    gray = sheet[y0:y1, x0:x1]
    ink = M.ink_of(gray)
    D = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_TOL + 1, 2 * R_TOL + 1)))
    cand = M.candidates(D, vocab["stamps"])
    if not len(cand[0]):
        sys.exit(f"{spec_file}: no candidate in the region: that is a failure, not a result")
    geo = M.geometry(ink, vocab["L"], vocab["k"]) & ink
    start = (ink & (1 - geo)).astype(np.uint8)
    R = start.copy()
    log, snaps = [], []

    def on_place(i, new, gain):
        st = vocab["stamps"][cand[0][i]]
        log.append({"cls": st["cls"], "x": int(cand[1][i]), "y": int(cand[2][i]), "w": st["w"], "h": st["h"],
                    "fit": round(float(cand[3][i]), 3), "score": round(float((cand[3][i] - M.TAU_MIN) / (1 - M.TAU_MIN)), 3),
                    "own_ink": st["n"], "new_ink": int(new), "gain": round(float(gain), 1), "rot": st["rot"] * 90,
                    "mirrored": bool(st["flip"]), "stamp": int(cand[0][i])})
        snaps.append(R.copy())

    placed = M.pursue(R, cand, vocab["stamps"], R_TOL, ALPHA, RHO, on_place=on_place)
    if not placed:
        sys.exit(f"{spec_file}: nothing was placed: that is a failure, not a result")
    names = [c for c, _ in vocab["classes"]]
    return {"spec": spec, "sheet": sheet, "vocab": vocab, "gray": gray, "ink": ink, "geo": geo, "start": start,
            "cand": cand, "placed": placed, "log": log, "snaps": snaps, "R": R,
            "col": {c: SYMBOL_COLOURS[n % len(SYMBOL_COLOURS)] for n, c in enumerate(names)}, "names": names}


def symbol_layer(run, entries, base=None):
    H, W = run["gray"].shape
    a = white(H, W) if base is None else base
    for e in entries:
        st = run["vocab"]["stamps"][e["stamp"]]
        paint(a, stamp_mask(st, e["x"], e["y"], H, W), run["col"][e["cls"]])
    return a


def boxes(im, entries, run, width=3, pad=3, label=True, f=None):
    d = ImageDraw.Draw(im)
    f = f or font(15)
    for e in entries:
        c = run["col"][e["cls"]]
        d.rectangle([e["x"] - pad, e["y"] - pad, e["x"] + e["w"] + pad, e["y"] + e["h"] + pad], outline=c, width=width)
        if label:
            d.text((e["x"] - pad, max(0, e["y"] - pad - 18)), e["cls"], fill=c, font=f)
    return im


def legend_row(items, size=20):
    """A one-line key: [(colour, text)]."""
    f = font(size)
    w = sum(36 + int(f.getlength(t)) + 28 for _, t in items) + 10
    im = Image.new("RGB", (w, size + 16), "white")
    d = ImageDraw.Draw(im)
    x = 10
    for c, t in items:
        d.rectangle([x, 6, x + 24, 6 + size - 2], fill=c)
        d.text((x + 34, 4), t, fill=INK, font=f)
        x += 36 + int(f.getlength(t)) + 28
    return im


def fig_layers(run, cut):
    """The region = line tokens + the symbol tokens kept at the cut-off + what is left. The ink a kept token explains
    is taken out exactly as the pursuit does (mp_lib._window), in the order the tokens were placed."""
    gray, ink, geo, H, W = run["gray"], run["ink"], run["geo"], *run["gray"].shape
    kept = [e for e in run["log"] if e["score"] >= cut]
    R = run["start"].copy()
    for e in kept:
        win, sd = M._window(R, run["vocab"]["stamps"][e["stamp"]], e["x"], e["y"], R_TOL)
        R[win] &= (1 - sd).astype(np.uint8)
    lines = paint(white(H, W), geo, BLUE)
    syms = symbol_layer(run, kept)
    left = paint(white(H, W), R, INK)
    ink_px, line_px, left_px = int(ink.sum()), int(geo.sum()), int(R.sum())
    sym_px = int(run["start"].sum()) - left_px
    panels = [titled(rgb(gray), "The drawing (a region of a public sheet)"),
              titled(lines, f"= line tokens ({100 * line_px / ink_px:.0f}% of the ink)"),
              titled(syms, f"+ {len(kept)} symbol tokens ({100 * sym_px / ink_px:.0f}% of the ink)"),
              titled(left, f"+ what is left ({100 * left_px / ink_px:.0f}%): text, arrows, dashes")]
    save(grid(panels, 2), "how_it_works_layers.png")
    return {"ink_px": ink_px, "line_px": line_px, "kept_symbol_px": sym_px, "left_px": left_px, "kept": len(kept)}


def fig_vocab(run):
    v, sheet = run["vocab"], run["sheet"]
    lab_ink, lab_geo = v["label_ink"], v["label_geo"]
    Z, T = 4, 200
    cells = []
    for c, b in v["classes"]:
        x0, y0, x1, y1 = (int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3])))
        raw = sheet[y0:y1, x0:x1]
        st = next(s for s in v["stamps"] if s["cls"] == c and s["scale"] == 1.0 and s["rot"] == 0 and not s["flip"])
        poses = sum(1 for s in v["stamps"] if s["cls"] == c)
        m = white(*st["S"].shape)
        m[(lab_ink[y0:y1, x0:x1] & lab_geo[y0:y1, x0:x1]).astype(bool)[:m.shape[0], :m.shape[1]]] = (190, 215, 245)
        m[st["S"].astype(bool)] = run["col"][c]
        a = Image.fromarray(rgb(raw)).resize((raw.shape[1] * Z, raw.shape[0] * Z), Image.NEAREST)
        s = Image.fromarray(m).resize((m.shape[1] * Z, m.shape[0] * Z), Image.NEAREST)
        cell = Image.new("RGB", (2 * T + 60, T + 70), "white")
        d = ImageDraw.Draw(cell)
        cell.paste(a, ((T - a.width) // 2, (T - a.height) // 2))
        cell.paste(s, (T + 60 + (T - s.width) // 2, (T - s.height) // 2))
        d.text((T + 14, T // 2 - 16), "→", fill=SOFT, font=font(28))
        d.text((4, T + 8), f"“{c}”", fill=INK, font=font(22, True))
        d.text((4, T + 38), f"cut from the sheet → stamp, {poses} poses", fill=SOFT, font=font(18))
        cells.append(cell)
    sym = grid(cells, len(cells), gap=30)
    # the line tokens: the three named kinds, and the one rule that stands for them here
    lw = Image.new("RGB", (sym.width, 150), "white")
    d = ImageDraw.Draw(lw)
    for n, (name, ws) in enumerate((("straight line", (2,)), ("bold line", (7,)), ("double line", (2, 2)))):
        x = 10 + n * 260
        if len(ws) == 1:
            d.line([x, 40, x + 200, 40], fill=BLUE, width=ws[0])
        else:
            d.line([x, 32, x + 200, 32], fill=BLUE, width=2)
            d.line([x, 48, x + 200, 48], fill=BLUE, width=2)
        d.text((x, 66), name, fill=INK, font=font(20))
    d.text((800, 20), f"Line tokens, one rule for all three: any straight run of ink at", fill=INK, font=font(20))
    d.text((800, 48), f"least {run['vocab']['L']} px (1.1 x the largest example) at 0, 45, 90 or", fill=INK, font=font(20))
    d.text((800, 76), "135 degrees, and any solid fill wider than a symbol's solid part.", fill=INK, font=font(20))
    d.text((10, 112), "Pale blue in a stamp: ink a line token explains (a wire through the example box), taken out of the stamp.",
           fill=SOFT, font=font(18))
    out = grid([titled(sym, "Symbol tokens: one example per type, boxed by hand on another part of the sheet"),
                titled(lw, "Line tokens")], 1)
    save(out, "how_it_works_vocab.png")


def fig_steps(run):
    gray, geo, H, W = run["gray"], run["geo"], *run["gray"].shape
    n = len(run["log"])
    ks = sorted({0, 1, 3, 6, 12, n})
    panels = []
    for k in ks:
        a = paint(rgb(gray, 0.12), geo, (190, 215, 245))
        symbol_layer(run, run["log"][:k], a)
        resid = run["start"] if k == 0 else run["snaps"][k - 1]
        paint(a, resid, INK)
        im = Image.fromarray(a)
        if k:
            e = run["log"][k - 1]
            d = ImageDraw.Draw(im)
            d.rectangle([e["x"] - 6, e["y"] - 6, e["x"] + e["w"] + 6, e["y"] + e["h"] + 6], outline=INK, width=3)
        if k == 0:
            t, sub = "Start: line tokens took out the wires", f"{int(resid.sum()):,} ink pixels left to explain"
        else:
            e = run["log"][k - 1]
            t = f"After {k} token{'s' if k > 1 else ''}: last one “{e['cls']}”"
            sub = (f"{int(resid.sum()):,} ink px left; that token explained {e['new_ink']} new px "
                   f"(its own ink {e['own_ink']}), fit {e['fit']:.2f}")
            if k == n:
                t = f"The end, {n} tokens: nothing left can pay its price"
        panels.append(titled(im, t, sub, size=22))
    key = legend_row([(INK, "ink still to explain"), ((190, 215, 245), "explained by line tokens")] +
                     [(run["col"][c], f"explained by “{c}”") for c in run["names"]], size=18)
    save(grid([grid(panels, 2), key], 1), "how_it_works_steps.png")
    return ks


def fig_result(run, cut):
    gray = run["gray"]
    allp = boxes(Image.fromarray(rgb(gray, 0.55)), run["log"], run, label=False)
    kept = [e for e in run["log"] if e["score"] >= cut]
    keep = boxes(Image.fromarray(rgb(gray, 0.55)), kept, run, label=False)
    key = legend_row([(run["col"][c], c) for c in run["names"]], size=18)
    out = grid([titled(allp, f"Every token placed by the pursuit ({len(run['log'])})",
                       "the extra ones sit on text and fit poorly"),
                titled(keep, f"Kept: fit cut-off, score ≥ {cut} ({len(kept)} detections)",
                       "these are the detections: a name and a place each"), key], 1)
    save(out, "how_it_works_result.png")
    return len(kept)


def fig_sparsity(run):
    v, cand, gray = run["vocab"], run["cand"], run["gray"]
    every = M.nms_by_type(cand, v["stamps"])
    ent = []
    for i in every:
        st = v["stamps"][cand[0][i]]
        ent.append({"cls": st["cls"], "x": int(cand[1][i]), "y": int(cand[2][i]), "w": st["w"], "h": st["h"]})
    a = boxes(Image.fromarray(rgb(gray, 0.55)), ent, run, width=2, pad=0, label=False)
    b = boxes(Image.fromarray(rgb(gray, 0.55)), run["log"], run, width=2, pad=0, label=False)
    key = legend_row([(run["col"][c], c) for c in run["names"]], size=18)
    out = grid([titled(a, f"No sparsity: every match kept ({len(ent)} boxes)",
                       "every spot where a stamp's ink finds ink (fit ≥ 0.6), one box per spot and type"),
                titled(b, f"With the sparsity price: {len(run['log'])} tokens placed",
                       "before the fit cut-off; each token explained at least half its own ink as new ink"), key], 1)
    save(out, "why_sparsity.png")
    return len(ent)


def fig_floor(run, cut):
    spec, gray, v = run["spec"], run["gray"], run["vocab"]
    x0, y0 = spec["region"][:2]
    # no line tokens: the walls stay in the residual
    ink = run["ink"]
    R = ink.copy()
    nol = M.pursue(R, run["cand"], v["stamps"], R_TOL, ALPHA, RHO)
    ent = []
    for i in nol:
        st = v["stamps"][run["cand"][0][i]]
        ent.append({"cls": st["cls"], "x": int(run["cand"][1][i]), "y": int(run["cand"][2][i]), "w": st["w"], "h": st["h"]})
    a = boxes(Image.fromarray(rgb(gray, 0.5)), ent, run, width=2, pad=0, label=False)
    b = boxes(Image.fromarray(rgb(gray, 0.5)), run["log"], run, width=2, pad=0, label=False)
    kept = [e for e in run["log"] if e["score"] >= cut]
    c = boxes(Image.fromarray(rgb(gray, 0.5)), kept, run, width=3, pad=2, f=font(16))
    d = ImageDraw.Draw(c)
    for cx, cy, rr in MISSED_DOORS:
        cx, cy = cx - x0, cy - y0
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=RED, width=4)
    key = legend_row([(run["col"][n], n) for n in run["names"]] + [(RED, "door missed (ringed by hand)")], size=18)
    # why the doors are missed: the door example next to missed doors, at the same scale
    sheet, Z = run["sheet"], 3
    eb = [int(round(v_)) for v_ in v["classes"][[n for n, _ in v["classes"]].index("door")][1]]
    crops = [(sheet[eb[1] - 6:eb[3] + 6, eb[0] - 6:eb[2] + 6], "the door example", BLUE)]
    for n_, (cx, cy, rr) in enumerate(MISSED_DOORS[i_] for i_ in (0, 1, 6)):
        crops.append((sheet[cy - rr:cy + rr, cx - rr:cx + rr], ("a missed door", "a stall door", "a double door")[n_], RED))
    cells = []
    for arr, cap, colour in crops:
        im = Image.fromarray(rgb(arr)).resize((arr.shape[1] * Z, arr.shape[0] * Z), Image.LANCZOS)
        cell = Image.new("RGB", (im.width + 8, im.height + 40), "white")
        cell.paste(im, (4, 4))
        dd = ImageDraw.Draw(cell)
        dd.rectangle([3, 3, im.width + 4, im.height + 4], outline=colour, width=3)
        dd.text((4, im.height + 10), cap, fill=INK, font=font(20))
        cells.append(cell)
    why = titled(grid(cells, 2, gap=24), "Why the doors are missed", "one stamp has one width and one way of drawing the leaf; these doors differ",
                 size=22)
    top = grid([titled(a, f"No line tokens: {len(ent)} tokens placed", "walls, hatching and grates feed false matches", size=22),
                titled(b, f"With line tokens: {len(run['log'])} placed", "fewer, but still on hatching, grates and text", size=22)], 2)
    bottom = grid([titled(c, f"Kept at score ≥ {cut}: {len(kept)} detections",
                          "fixtures drawn as exact copies are found; doors of another width or swing are not", size=22),
                   why], 2)
    out = grid([top, bottom, key], 1)
    save(out, "floor_plan_failure.png")
    return {"no_lines_placed": len(ent), "placed": len(run["log"]), "kept": len(kept)}


def fig_chart():
    """F1 by drawing set, TEST half, each set at the cut-off chosen on the DEV half (results/final_test.json)."""
    arms = json.loads((ROOT / "results/final_test.json").read_text())["arms"]
    sets = [("planta", "Electrical, second drawing"), ("pid", "P&ID (synthetic)"), ("fnde", "Electrical, school project"),
            ("fpc", "Floor plans"), ("ALL", "All four sets, pooled")]
    f1 = {a: [arms[a]["at_by_set"][s]["f1"] for s, _ in sets] for a in arms}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    INKc, SOFTc, GRIDc, BASEc = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), dpi=150, sharey=True)
    y = np.arange(len(sets))[::-1]

    def panel(ax, series, title):
        n = len(series)
        h = 0.8 / n
        for j, (arm, label, colour) in enumerate(series):
            yy = y + 0.4 - h * (j + 0.5)
            ax.barh(yy, f1[arm], height=h - 0.04, color=colour, label=label)
            for v_, y_ in zip(f1[arm], yy):
                ax.text(v_ + 0.012, y_, f"{v_:.2f}", va="center", ha="left", fontsize=8.5, color=INKc)
        ax.set_xlim(0, 1)
        ax.set_xlabel("F1 (right place and right name), TEST half", color=SOFTc)
        ax.set_title(title, loc="left", fontsize=10.5, color=INKc, pad=10)
        ax.grid(axis="x", color=GRIDc, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(BASEc)
        ax.tick_params(colors=SOFTc)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.17), frameon=False, fontsize=9)

    panel(axes[0], [("mp_full_r1_s1_a0.5_p0.5_t0.6", "Sparse rebuild (this repo)", "#257de0"),
                    ("all3", "SAM 3, three examples", "#9c9c9c")],
          "Best where symbols are exact copies, worst on floor plans")
    panel(axes[1], [("mp_full_r1_s1_a0.5_p0.5_t0.6", "Sparse rebuild, full", "#257de0"),
                    ("mp_sym_r1_s1_a1.0_p0.7_t0.6", "Without line tokens", "#f47230"),
                    ("tm_r1_s1", "Without sparsity (every match kept)", "#00b894")],
          "Both parts of the idea are needed")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([n for _, n in sets], color=INKc)
    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "results_f1_by_set.png", dpi=150, facecolor="white")
    print("wrote", DOCS / "results_f1_by_set.png")
    return {a: dict(zip([s for s, _ in sets], [round(v, 4) for v in f1[a]])) for a in f1}


def main():
    el = run_region("usace_acp_e142_examples.json")
    fp = run_region("usace_sac_small_examples.json")
    data = {"electrical_region": {"settings": {"r": R_TOL, "alpha": ALPHA, "rho": RHO, "scales": [1.0]},
                                  "line_length_px": el["vocab"]["L"], "candidates": int(len(el["cand"][0])),
                                  "steps": el["log"]}}
    data["electrical_region"].update(fig_layers(el, 0.7))
    fig_vocab(el)
    data["electrical_region"]["step_frames"] = fig_steps(el)
    data["electrical_region"]["kept_at_0.7"] = fig_result(el, 0.7)
    data["electrical_region"]["every_match_boxes"] = fig_sparsity(el)
    data["floor_plan_region"] = {"line_length_px": fp["vocab"]["L"], "candidates": int(len(fp["cand"][0])),
                                 **fig_floor(fp, 0.85), "steps": fp["log"]}
    data["chart_f1_by_set"] = fig_chart()
    (DOCS / "figure_run.json").write_text(json.dumps(data, indent=1))
    print("wrote", DOCS / "figure_run.json")


if __name__ == "__main__":
    main()
