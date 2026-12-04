"""Final table: TEST half, each arm at its DEV choice (way, cut-off and, for families, the setting with the best DEV F1).

usage: python eval/report.py <dev json> [<dev json> ...] -- <test json> [<test json> ...]
       for example: python eval/report.py results/final_dev.json -- results/final_test.json
Families: SAM 3 one example (all1), SAM 3 three examples (all3), template matching with no sparsity (tm_*),
sparse pursuit with symbol tokens only (mp_sym_*), sparse pursuit with symbol + line tokens (mp_full_*).
Within a family the setting is the one with the best pooled F1 on DEV; the TEST numbers of that setting are shown.
Prints pooled and per-set numbers and the setting chosen. Reads only the eval files.
"""

import json
import sys

args = sys.argv[1:]
cut = args.index("--")
dev, test = {}, {}
for f in args[:cut]:
    dev.update(json.loads(open(f).read())["arms"])
for f in args[cut + 1:]:
    test.update(json.loads(open(f).read())["arms"])
FAM = [("SAM 3, 1 example", lambda a: a == "all1"), ("SAM 3, 3 examples", lambda a: a == "all3"),
       ("stamps, every match kept (no sparsity)", lambda a: a.startswith("tm_")),
       ("sparse rebuild, symbol stamps only", lambda a: a.startswith("mp_sym_")),
       ("sparse rebuild, symbols + line tokens", lambda a: a.startswith("mp_full_"))]
SETS = [("ALL", "all four sets"), ("fpc", "floor plans"), ("fnde", "school electrical"), ("planta", "second electrical"),
        ("pid", "P&ID")]
rows = []
for name, is_ in FAM:
    cand = [a for a in dev if is_(a) and a in test]
    if not cand:
        continue
    best = max(cand, key=lambda a: dev[a]["at"]["ALL"]["f1"])
    rows.append((name, best, dev[best], test[best]))
print("TEST half (settings and cut-offs chosen on the DEV half)\n")
print(f"{'method':42s} {'found':>13s} {'wrong':>7s} {'of which wrong name':>20s} {'precision':>9s} {'F1':>6s} {'type-avg F1':>11s}")
for name, best, d, t in rows:
    a = t["at"]["ALL"]
    print(f"{name:42s} {a['found']:5d}/{a['truth']:<5d}{a['recall']:3.0%} {a['wrong']:7d} {a['mislabel']:20d} {a['precision']:9.0%} "
          f"{a['f1']:6.3f} {a['type_f1']:11.3f}")
print("\nF1 by drawing set (TEST)")
print(f"{'method':42s} " + " ".join(f"{s[1]:>18s}" for s in SETS[1:]))
for name, best, d, t in rows:
    print(f"{name:42s} " + " ".join(f"{t['at'][k]['f1']:7.3f} ({t['at'][k]['recall']:3.0%}/{t['at'][k]['precision']:3.0%})"
                                     if k in t["at"] else f"{'-':>18s}" for k, _ in SETS[1:]))
print("\nchosen on DEV")
for name, best, d, t in rows:
    print(f"  {name:42s} {best:30s} way {d['way']:8s} cut {d['cut']:.2f}  (DEV F1 {d['at']['ALL']['f1']:.3f})")
print("\nEach drawing set at its own cut-off, chosen on DEV (TEST): pooled F1 / average F1 over types, then F1 by set")
print(f"{'method':42s} {'pooled':>7s} {'type-avg':>8s} " + " ".join(f"{s[1]:>18s}" for s in SETS[1:]))
for name, best, d, t in rows:
    b = t["at_by_set"]
    print(f"{name:42s} {b['ALL']['f1']:7.3f} {b['ALL']['type_f1']:8.3f} " +
          " ".join(f"{b[k]['f1']:7.3f} ({b[k]['recall']:3.0%}/{b[k]['precision']:3.0%})" if k in b else f"{'-':>18s}"
                   for k, _ in SETS[1:]))
