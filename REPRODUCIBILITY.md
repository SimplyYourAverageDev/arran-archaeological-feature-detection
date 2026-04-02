# Reproducibility Notes

This file documents the exact practical workflow used in the cleaned ARRAN bundle.

## 1. Environment

Tested environment:
- Linux
- NVIDIA GPU
- `uv`
- Python via local virtual environment

Recommended setup:

```bash
uv venv .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python .venv/bin/python ultralytics pandas pyyaml scikit-learn pillow gradio
```

## 2. Main Files

Core files kept in the cleaned repository:
- [`code/convert.py`](/workspace/resume_bundle/code/convert.py)
- [`code/train.py`](/workspace/resume_bundle/code/train.py)
- [`code/demo.py`](/workspace/resume_bundle/code/demo.py)
- [`data/arran_yolo_open_positive/arran.yaml`](/workspace/resume_bundle/data/arran_yolo_open_positive/arran.yaml)
- [`runs/best_yolo26l_open_positive/weights/best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)

## 3. Dataset

Current working dataset:
- path: [`data/arran_yolo_open_positive/arran.yaml`](/workspace/resume_bundle/data/arran_yolo_open_positive/arran.yaml)

Classes:
- `round_house`
- `small_cairn`
- `shieling_hut`

Split sizes:
- train: `364`
- val: `60`

## 4. Supported Training Command

This is the supported serious benchmark run in the cleaned bundle:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --python .venv/bin/python code/train.py --preset full --data data/arran_yolo_open_positive/arran.yaml --cache ram --workers 12 --name arran_open_positive_l_1280_b8
```

This resolves to:
- model: `yolo26l.pt`
- epochs: `60`
- image size: `1280`
- batch: `8`
- fraction: `1.0`
- freeze: `10`
- patience: `20`
- optimizer: `AdamW`

If RAM caching is unstable:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --python .venv/bin/python code/train.py --preset full --data data/arran_yolo_open_positive/arran.yaml --cache disk --workers 12 --name arran_open_positive_l_1280_b8_disk
```

## 5. Best Checkpoint

Canonical best checkpoint:
- [`runs/best_yolo26l_open_positive/weights/best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)

Associated run directory:
- [`runs/best_yolo26l_open_positive`](/workspace/resume_bundle/runs/best_yolo26l_open_positive)

## 6. Best Metrics

Reference project result from direct validation of the saved checkpoint:
- `mAP50 = 0.6246`
- `mAP50-95 = 0.4473`

Best row in the training `results.csv`:
- epoch: `51`
- `mAP50 = 0.62117`
- `mAP50-95 = 0.44296`

This difference is small but real, so the direct validation numbers are the preferred public reference.

## 7. Re-validating the Best Model

```bash
uv run --python .venv/bin/python -c "from ultralytics import YOLO; m=YOLO('runs/best_yolo26l_open_positive/weights/best.pt'); metrics=m.val(data='data/arran_yolo_open_positive/arran.yaml', imgsz=1280, device=0); print({'map50': metrics.box.map50, 'map': metrics.box.map})"
```

## 8. Running the Demo

```bash
uv run --python .venv/bin/python code/demo.py
```

Default URL:
- `http://127.0.0.1:7860`

Alternative:

```bash
uv run --python .venv/bin/python code/demo.py --host 0.0.0.0 --port 7861
```

## 9. Converting the Dataset Again

If the original ARRAN benchmark data is available separately, it can be re-converted using:

```bash
uv run --python .venv/bin/python code/convert.py --arran-root /path/to/Arran_benchmark --visualization open_positive --force
```

By default, this writes:
- `data/arran_yolo_open_positive`

## 10. Historical Experiment Reference Table

These values summarize the important experiments from the study.

| Experiment | Approx. mAP50 | Approx. mAP50-95 | Outcome |
| --- | ---: | ---: | --- |
| `YOLO26n`, `Open Positive`, `1280` | `0.523` | `0.387` | best early baseline |
| `YOLO26n`, `1536` | `0.511` | `0.368` | did not beat baseline |
| `YOLO26m`, `1280` | `0.562` | `0.403` | meaningful improvement |
| `YOLO26l`, `1280` | `0.625` | `0.447` | best overall |
| later `YOLO26l` rerun | `0.542` | `0.388` | regression |
| `RF-DETR-M` | `0.587` | `0.415` | respectable but behind YOLO |
| `RF-DETR-L` | approximately `0.616` | `0.424` | best alternate detector, still behind YOLO |
| SAHI tested config | `0.403` | `0.283` | poor under tested settings |
| D-FINE-M | not competitive | not competitive | removed from cleaned workflow |

## 11. Public Reporting Advice

If you cite this repository in a portfolio, presentation, or report:
- use the direct validation result for the best YOLO26l checkpoint
- clearly note that the validation split contains only `60` images
- frame the project as a careful applied benchmark study rather than a universal archaeology-detection solution
