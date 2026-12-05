# Automated PCB Defect and Component Inspection

Digital Image Processing final project. Three inspection modules compare classical image processing (ORB registration, HSV thresholding, CLAHE, morphology) against deep learning (YOLOv8, ResNet, SAM). A shared integration layer merges their results into one PASS/FAIL verdict per board.

| Module | Checks | Main dataset |
|---|---|---|
| `copper_trace` | Copper defects on bare boards: short, open, spur, mouse bite, missing hole, spurious copper | Kaggle PCB Defect (PKU-Market-PCB) |
| `component_presence` | Components missing from assembled boards | PCB Component Detection (Kuo, WACV) |
| `resistor_value` | Through-hole resistor colour bands read as ohms and checked against the BOM | Roboflow resistor colour coding |

## Setup

```bash
uv sync                 # creates .venv and installs everything in src/ as importable packages
uv run pytest           # contract tests should pass
```

Need another library for your module? `uv add <package>` and commit both `pyproject.toml` and `uv.lock`.

## Repository layout

```
data/
  raw/<module>/                 downloaded datasets (git-ignored)
  gt/<module>.jsonl             ground truth in the contract format
  golden/<module>/              golden / template images
  splits/<module>.json          train / val / test (made once, never regenerated)
  testcard/                     test card images + bom.json
src/
  pcbqc/                        shared code: schema, evaluate, validate, compare, pipeline
  inspector_template.py         copy to src/<module>/inspector_<method>.py
  copper_trace/
  component_presence/
  resistor_value/
  integration/                  make_test_card.py, consistency.py, demo.py
results/
  <module>/<method>/            predictions.jsonl, metrics.json, failures.csv
  testcard/<module>/<method>/   results on the test cards
weights/<module>/               model weights (git-ignored, share via drive)
tests/
CONTRACT.md                     output format every module must follow
```

## Workflow for a module

1. Convert your dataset's labels to `data/gt/<module>.jsonl` (`pcbqc.convert` has YOLO and VOC helpers).
2. Copy `src/inspector_template.py` to `src/<module>/inspector_<method>.py` and fill in `predict()`.
3. Run it on the test split, then check and score the output:

```bash
uv run python -m copper_trace.inspector_classical --images data/raw/copper_trace/images \
    --split data/splits/copper_trace.json --golden-dir data/golden/copper_trace \
    --out results/copper_trace/classical/predictions.jsonl
uv run python -m pcbqc.validate results/copper_trace/classical/predictions.jsonl \
    --gt data/gt/copper_trace.jsonl --split data/splits/copper_trace.json
uv run python -m pcbqc.evaluate --gt data/gt/copper_trace.jsonl \
    --pred results/copper_trace/classical/predictions.jsonl --split data/splits/copper_trace.json
```

4. Fill in the `cause` column of `results/<module>/<method>/failures.csv`.
5. Compare every module and method: `uv run python -m pcbqc.compare results/`.

Read [CONTRACT.md](CONTRACT.md) before writing any output: label names, coordinate rules and the `Inspector` interface are fixed there.
