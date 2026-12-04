# Sparse drawing decomposition

Rebuild any part of a construction drawing from a small fixed set of pieces: the symbols of the legend, and a few kinds
of line. The symbol pieces it places are the detections: each one gives a symbol's name and its place.

**The idea comes from my professor, Hicham Janati, who suggested it to me as one way to think about the problem. I
implemented and tested it.**

![A region of an electrical diagram split into line tokens, symbol tokens and the ink that is left](docs/how_it_works_layers.png)
<sub>A region of a public US Army Corps of Engineers control diagram, rebuilt by this code. Blue: what the line tokens
explain (the wires and boxes). Colour: the 11 symbol tokens kept, one colour per type; these are the detections. Black:
the ink no token explains, mostly text. This picture does not show the tokens that were placed and then dropped at
the fit cut-off (see [How it works](#how-it-works)).</sub>

## The idea

Take any crop of a drawing a bit bigger than the smallest symbol. It can be written as

```
image  ≈  overlay( f_1(x_1), f_2(x_2), ..., f_n(x_n) )      with n small
```

- each **x_i** is a **token** from a fixed vocabulary: the legend's symbols, plus line types such as a straight line,
  a bold line and a double line;
- each **f_i** moves the token and may turn it, mirror it, resize it and change its contrast;
- "overlay" means the pieces are laid on top of each other like drawings on tracing paper;
- **n small** is a sparsity constraint: use as few tokens as possible.

If the rebuild is good, the symbol tokens it used *are* the answer to "which symbols are on this drawing, and where".
No model is trained.

Before testing, I predicted it would work only where symbols are drawn exactly like their legend (electrical plans,
P&IDs) and not on floor plans, where a door or a window changes from one copy to the next. That is what the results
showed.

## What it does

1. **Vocabulary.** One stamp per symbol type, cut from one example (a box you draw on a sheet, or a picture of the
   legend symbol). Each stamp is tried in 8 poses: 4 quarter turns, each mirrored or not. Line tokens are one rule:
   any straight run of ink at least 1.1 times the largest symbol long, at 0, 45, 90 or 135 degrees, and any solid fill.
2. **Ink only.** Each pixel becomes ink or not ink. That is how "contrast" is handled.
3. **Candidates.** Every place where at least 60% of a stamp's ink lands on drawing ink (within 1 pixel).
4. **Greedy sparse pursuit.** Line tokens explain their ink first. Then, again and again, the candidate that explains
   the most new ink is placed and its ink is erased. A token is placed only if at least half of its own ink is new: that
   price is the sparsity constraint. It stops when no candidate can pay.
5. **Detections.** The placed symbol tokens, each with a score from how well it fits. A cut-off on the score drops the
   ones that only half fit.

## Results

Measured on the same benchmark, answer key and scorer as SAM 3 in the sibling repository
[drawing-visual-search](https://github.com/pipo-x/drawing-visual-search) (17 November 2026). Four public drawing sets
(see [Data and licences](#data-and-licences)). All symbol types of a labelled sheet are searched at once on the
project's other sheets. A box counts only at the right place **with the right name**. Units were split by name
within each set before any result was read: even positions were the tuning half (DEV), odd positions the TEST half.
Every setting and cut-off was chosen on DEV. The TEST half was read once: 113 sheet reads, 1,946 symbols.

Each drawing set at its own cut-off, chosen on DEV:

| Method | Examples per type | Precision | Recall | F1 | Average F1 over types |
|---|---:|---:|---:|---:|---:|
| SAM 3 alone | 1 | 33% | 34% | 0.34 | 0.32 |
| SAM 3 alone | 3 | 41% | 39% | 0.40 | 0.35 |
| **Sparse rebuild (this repository)** | 1 | 20% | 46% | 0.28 | **0.41** |
| Sparse rebuild without line tokens | 1 | 10% | 50% | 0.16 | 0.40 |
| No sparsity: every match kept | 1 | 3% | 50% | 0.06 | 0.32 |

By drawing set:

| Drawing set | Symbols | Sparse rebuild F1 | its precision / recall | SAM 3, three examples F1 |
|---|---:|---:|---:|---:|
| Electrical, second drawing | 218 | **0.79** | 94% / 67% | 0.61 |
| P&ID (synthetic) | 212 | **0.54** | 64% / 48% | 0.23 |
| Electrical, school project | 187 | **0.60** | 62% / 59% | 0.30 |
| Floor plans | 1,329 | 0.20 | 13% / 41% | **0.41** |

![F1 by drawing set: the sparse rebuild against SAM 3, and the two ablations](docs/results_f1_by_set.png)
<sub>Left: the sparse rebuild wins on the three sets whose symbols are exact copies of their example and loses on
floor plans, which hold two thirds of the symbols, so SAM 3 wins the pooled score. Right: take away the line tokens
or the sparsity and F1 falls on every set. Each bar is one run on the TEST half; there are no error bars.</sub>

**Settings chosen on DEV:** matching tolerance 1 pixel; stamps at their own size only (80% and 125% made it worse);
missing-ink weight 0.5; sparsity price 0.5 (a token must explain half its own ink as new ink); no fit floor above the
0.6 that every candidate needs. The cut-off on the score was chosen per drawing set on DEV: 0.7 (second electrical
drawing), 0.65 (P&ID), 0.925 (school electrical) and 0.85 (floor plans). With one cut-off for all sets the sparse rebuild
scores F1 0.26 / average over types 0.39, against 0.34 / 0.31 for SAM 3 with three examples.

**Where it stands now.** A later method, SAM 3's boxes named by a small trained pair network (in
[drawing-visual-search](https://github.com/pipo-x/drawing-visual-search)), beat it on most sets: F1 0.68 / average
over types 0.58 on the same TEST half, with 0.74 on school electrical, 0.79 on P&ID and 0.66 on floor plans. The
sparse rebuild still wins on the second electrical drawing (0.79 against 0.61). It needs no training and no GPU; the
pair network needs both, and its best version saw other sheets of two of the benchmark's datasets during training.

### What this does not check

- **Real legends.** The benchmark sheets have no legend, so each stamp was cut from one labelled example on another
  sheet of the same project, not from a clean legend symbol as the idea intends.
- **Unlabelled copies.** The answer keys are the datasets' own labels. A token on a real copy the dataset did not
  label counts as wrong.
- **Your drawings.** Four public sources: one project each for the two electrical sets, crops of one drawing standing
  in for a project on the floor plans, and a synthetic P&ID set. All are clean CAD renders; no scans or photos.
- **Reruns and spread.** Each figure is one run. The TEST half was read once.
- **The pictures in this README** are illustrations on two regions of two public sheets with no answer key; they are
  not part of the measurement.

## Quick start

You need Python 3 (3.12 was used). No GPU, no model download.

```bash
git clone https://github.com/pipo-x/sparse-drawing-decomposition
cd sparse-drawing-decomposition
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python decompose.py examples/usace_acp_e142_control_diagram.png \
    --examples examples/usace_acp_e142_examples.json \
    --region 1300 2850 2100 3160 --out out/e142.json --draw out/e142.png
```

It prints `3 symbol tokens, 24 poses, 1452 candidate placements, 30 placed, 11 kept at score >= 0.7` and writes the
11 detections, each `{"cls": ..., "box": [x0, y0, x1, y1], "score": ...}` in pixels of the sheet, plus a picture with
the boxes. It takes about a second.

- `--examples` gives one box per symbol type on a labelled sheet (`--label`, default: the sheet itself).
- `--tokens DIR` instead takes a folder of pictures, one symbol per file, named after the symbol: for example symbols
  cut from the legend of your sheet set.
- `--min-score` sets the cut-off (default 0.7). `--rho`, `--alpha`, `--r` and `--scales` change the settings above.
- `--no-lines` and `--every-match` run the two ablations.
- Inputs are PNG or JPEG. For a PDF page, render it first, for example `pdftoppm -r 150 -gray -png sheet.pdf page`.

**Rebuild every picture in this README** (about 3 seconds):

```bash
python scripts/make_figures.py
```

**Reproduce the tables.** `python eval/report.py results/final_dev.json -- results/final_test.json` prints them from
the saved scores. Running the benchmark again needs the benchmark itself, which is not included (its drawings are
third-party). `eval/bench.py` describes its layout. With a benchmark in that layout: `eval/run_bench.py cand 1`,
then `eval/run_bench.py pursue eval/configs/final.json <out>`, then `eval/eval_halves.py dev` and `test`. The DEV
sweeps are `eval/configs/step1.json` and `step2.json`; the second one's scores are in `results/step2_dev.json`.

## How it works

**The vocabulary.** Three symbol types were boxed by hand on the first motor group of the sheet; the region searched
is the second group, which those boxes do not touch.

![The three symbol tokens, each as cut from the sheet and as a stamp, and the line-token rule](docs/how_it_works_vocab.png)
<sub>Left of each arrow: the example as cut. Right: the stamp made from it. Pale blue is ink a line token explains (a
wire through the box), taken out of the stamp. The motor stamp keeps a bit of the box above it: an example box that
catches a neighbour is one way stamps go wrong. Below: the three line types of the idea, and the one rule that stands
for all three here.</sub>

**The pursuit, step by step.** Line tokens go first. Then the candidate with the highest gain (new ink minus half
the missing ink) is placed, its ink is erased, and the others are recounted.

![Six moments of the greedy pursuit; the black ink still to explain shrinks](docs/how_it_works_steps.png)
<sub>Black: ink still to explain. Pale blue: explained by line tokens. Colour: explained by symbol tokens; the black
frame is the token just placed. The big symbols go first because they explain the most ink. The order is by gain,
not by fit: from step 7, big stamps that only half fit land on text ("UPS POWER", "CONTACTS") before the small note
bubbles are placed (steps 13 to 18). The fit cut-off removes them at the end. After 30 tokens nothing left can pay
the price. The step-by-step log is in `docs/figure_run.json`.</sub>

**Every token placed, then the detections.**

![All 30 placed tokens, then the 11 kept at the fit cut-off](docs/how_it_works_result.png)
<sub>Top: everything the pursuit placed. Bottom: the 11 kept at score 0.7, the cut-off chosen on DEV for the second
electrical drawing. All three boxed X, all three motors and all five note bubbles are kept; nothing else is. The note
bubble stamp carries a "1", yet it is also placed on bubbles with an 8, a 9 and a 6, because most of its ink is the
circle. Not checked: whether a stamp would also fire on a different symbol drawn as a circle.</sub>

**Why sparsity.** Without the price, every place where a stamp fits is a detection.

![Every match kept: 204 boxes; with the sparsity price: 30](docs/why_sparsity.png)
<sub>Same region. Top: every spot where a stamp's ink finds ink, one box per spot and type: 204 boxes, piled on text
and on each other. Bottom: with the price, 30 tokens, because ink explained once cannot pay for a second token.
On the benchmark, dropping the price took F1 from 0.28 to 0.06.</sub>

### Where it breaks: floor plans

![A floor plan region: tokens placed without and with line tokens, and the detections with the missed doors ringed](docs/floor_plan_failure.png)
<sub>A region of a public child-development-centre floor plan; toilet, basin and door examples boxed by hand in another
room. Top left: without line tokens, walls and hatching feed 137 placements. Top right: with them, 49, still on the
hatched shelves, the stove grate and text. Bottom left: kept at 0.85 (the floor-plan cut-off chosen on DEV): every
toilet and every washroom basin, which are exact copies, and three doors. Rings mark doors it missed (marked by hand; this sheet has
no answer key). Bottom right: why: one stamp has one width and one way of drawing the leaf, and these doors differ.</sub>

On the benchmark's floor plans this is the rule, not the exception. Doors, windows and furniture are categories whose
copies differ in size, angle and detail, so no single stamp fits them, while walls, hatching and text supply ink for
false placements. F1 there was 0.20, against 0.41 for SAM 3.

## Data and licences

**This repository: [Apache-2.0](LICENSE).** The code imports only NumPy, OpenCV, Pillow and Matplotlib (figures); none
of them constrains the licence. No model weights are used or included.

**The benchmark behind the numbers** is not redistributed here, and no picture from it is shown.

| Set in the tables | Source | Terms as stated by the source |
|---|---|---|
| Floor plans | [FloorPlanCAD](https://floorplancad.github.io/), test split: crops of one source drawing stand in for one project | CC BY-NC 4.0 (annotations); the authors do not own the drawings |
| P&ID (synthetic) | Dataset-P&ID from Digitize-PID (Paliwal et al., 2021), sheets 0 to 5 | no licence file with the original download; the [PID2Graph deposit](https://zenodo.org/records/14803338) that lists it as a source is CC BY-SA 4.0 |
| Electrical, school project | five electrical sheets of one public standard school project of Brazil's education fund (FNDE) | licence not recorded |
| Electrical, second drawing | one electrical plan from Autodesk's public AutoCAD sample files (`planta.dwg`), cut into a left and a right half | no reuse licence stated |

**The pictures in this README** are made from two sheets in `examples/`, rendered at 150 dpi from US Army Corps of
Engineers (USACE) Centers of Standardization standard designs, published openly at
<https://mrsi.erdc.dren.mil/content/cos/>. They are US federal government works (17 U.S.C. 105) and carry no copyright
or distribution notice.

- `examples/usace_acp_e142_control_diagram.png`: Access Control Point standard design, Omaha District, sheet E-142
  "Full containment control system diagram" (`nwo/acp/Library/Individual_2021_PDF_Sheets/ACP-STDE-142_FULL_CONTAINMENT_CONTROL_SYSTEM_DIAGRAM.pdf`).
- `examples/usace_sac_small_a103_floor_plan.png`: School Age Center 6-10, small, Huntsville Center, September 2022, sheet
  A-103 "Enlarged floor plan area A" (page 3 of `hnc/cdcsa/Library/Standard_Designs/Standard_Drawings_SAC_6-10_Small_SEP2022.pdf`).

## Limits and what is next

- **Recall is 48% to 67%** on the three sets where it works. Some types were never found: P&ID symbols whose tag text
  changes from copy to copy, and small pull boxes.
- **A symbol missing from the vocabulary is named as its look-alike.** On one school-electrical TEST sheet whose
  labelled sheet had no example of type T8, T8 symbols were named T1 26 times.
- **Quarter turns only.** A symbol drawn at another angle is missed.
- **One stamp per type** cannot cover a category drawn in many ways (doors, windows, furniture).
- **Look-alike contests are settled by ink, not fit.** The token that explains more ink wins a spot, even when a
  smaller one fits it perfectly.
- **Not built yet**, from the misses: stamps made from several copies of a symbol (keep only the ink they share),
  turns in finer steps than 90 degrees, tolerance and cut-off set per kind of drawing, and look-alike contests settled
  by fit.

## Credits

The idea, rebuilding a drawing as a sparse overlay of transformed tokens from a fixed vocabulary, comes from my
professor, Hicham Janati, who suggested it to me as one way to think about the problem. The implementation, the
benchmark runs and any mistakes in them are mine.

The benchmark, scorer and SAM 3 numbers are shared with
[drawing-visual-search](https://github.com/pipo-x/drawing-visual-search). Benchmark data: FloorPlanCAD (Fan, Zhu, Li,
Zhu and Tan, "FloorPlanCAD: A Large-Scale CAD Drawing Dataset for Panoptic Symbol Spotting", ICCV 2021) and Dataset-P&ID
(Paliwal, Jain, Sharma and Vig, "Digitize-PID: Automatic Digitization of Piping and Instrumentation Diagrams", 2021).
Example sheets: US Army Corps of Engineers Centers of Standardization.

To cite this repository:

```bibtex
@software{sparse_drawing_decomposition_2026,
  author = {{pipo-x}},
  title  = {Sparse drawing decomposition: detecting symbols on construction drawings by rebuilding them from a
            fixed vocabulary of tokens (idea by Hicham Janati)},
  year   = {2026},
  url    = {https://github.com/pipo-x/sparse-drawing-decomposition}
}
```

Code: [pipo-x](https://github.com/pipo-x).
