# ARRAN Archaeological Feature Detection

This repository documents a small-object detection study on the ARRAN archaeological LiDAR benchmark.

The goal is to detect three archaeological feature types in LiDAR-derived terrain tiles:
- `round_house`
- `small_cairn`
- `shieling_hut`

This bundle contains:
- the cleaned training code
- the converted YOLO dataset used in the final experiments
- the best checkpoint produced during the study
- a Gradio demo for visual comparison between predictions and ground truth
- detailed research notes, findings, and reproducibility commands

## Best Result

Best practical model:
- model: `YOLO26l`
- visualization: `Open Positive`
- image size: `1280`
- checkpoint: [`runs/best_yolo26l_open_positive/weights/best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)

Reference validation performance:
- `mAP50 = 0.6246`
- `mAP50-95 = 0.4473`

These are the best direct validation numbers obtained in the project.

## Why This Project Matters

Archaeological features in LiDAR terrain products are often:
- subtle
- partially degraded
- visually ambiguous
- very small relative to the tile

That makes ARRAN a useful benchmark for studying:
- small-object detection
- transfer learning on non-photographic imagery
- the tradeoff between model size and real gain on a small dataset

## Main Finding

The best model family for this project was not the most exotic one tested. The winning workflow was a well-tuned YOLO detector:
- `YOLO26n` established a workable baseline
- `YOLO26m` improved it
- `YOLO26l` improved it again and produced the best overall result

Alternative branches were investigated, including:
- higher-resolution reruns
- SAHI sliced inference
- RF-DETR
- D-FINE
- DINOv3 as a possible future direction

None of those paths beat the final `YOLO26l` setup on the current dataset.

## Repository Layout

- [`code/train.py`](/workspace/resume_bundle/code/train.py)
  - main training entrypoint
- [`code/convert.py`](/workspace/resume_bundle/code/convert.py)
  - converts ARRAN CSV annotations to YOLO format
- [`code/demo.py`](/workspace/resume_bundle/code/demo.py)
  - Gradio demo for comparing predictions vs ground truth
- [`data/arran_yolo_open_positive/arran.yaml`](/workspace/resume_bundle/data/arran_yolo_open_positive/arran.yaml)
  - cleaned training dataset
- [`runs/best_yolo26l_open_positive`](/workspace/resume_bundle/runs/best_yolo26l_open_positive)
  - canonical best run artifacts
- [`RESEARCH_REPORT.md`](/workspace/resume_bundle/RESEARCH_REPORT.md)
  - detailed study writeup
- [`REPRODUCIBILITY.md`](/workspace/resume_bundle/REPRODUCIBILITY.md)
  - environment, commands, and artifact references

## Quick Start

Create the environment:

```bash
uv venv .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python .venv/bin/python ultralytics pandas pyyaml scikit-learn pillow gradio
```

Train the mainline model:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --python .venv/bin/python code/train.py --preset full --data data/arran_yolo_open_positive/arran.yaml --cache ram --workers 12 --name arran_open_positive_l_1280_b8
```

Run the demo:

```bash
uv run --python .venv/bin/python code/demo.py
```

Then open:
- `http://127.0.0.1:7860`

## Dataset Summary

Current working split:
- train images: `364`
- validation images: `60`
- classes: `3`

Practical difficulty:
- the features are small
- the validation split is small
- `small_cairn` is the hardest class and the main bottleneck

## Recommended Interpretation

This repository should be read as a careful applied benchmark study rather than a claim of state-of-the-art archaeology detection.

The strongest evidence from the experiments is:
- good preprocessing and the right terrain visualization matter
- model scaling helped up to `YOLO26l`
- architecture switching alone did not unlock a dramatic improvement
- further gains are more likely to come from better labels, more examples, and better hard negatives than from endlessly trying newer detector families

## Read More

- detailed methodology and experiment ranking: [`RESEARCH_REPORT.md`](/workspace/resume_bundle/RESEARCH_REPORT.md)
- exact commands and artifact references: [`REPRODUCIBILITY.md`](/workspace/resume_bundle/REPRODUCIBILITY.md)
- compact handoff note: [`README_RESUME.md`](/workspace/resume_bundle/README_RESUME.md)
