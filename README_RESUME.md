# ARRAN Detection Bundle

This file is the short handoff note for the cleaned repository.

For the public-facing documentation, read:
- [`README.md`](/workspace/resume_bundle/README.md)
- [`RESEARCH_REPORT.md`](/workspace/resume_bundle/RESEARCH_REPORT.md)
- [`REPRODUCIBILITY.md`](/workspace/resume_bundle/REPRODUCIBILITY.md)

## Best Kept Artifact

- checkpoint: [`runs/best_yolo26l_open_positive/weights/best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)
- reference validation:
  - `mAP50 = 0.6246`
  - `mAP50-95 = 0.4473`

## Mainline Command

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --python .venv/bin/python code/train.py --preset full --data data/arran_yolo_open_positive/arran.yaml --cache ram --workers 12 --name arran_open_positive_l_1280_b8
```

## Kept Files

- [`code/train.py`](/workspace/resume_bundle/code/train.py)
- [`code/convert.py`](/workspace/resume_bundle/code/convert.py)
- [`code/demo.py`](/workspace/resume_bundle/code/demo.py)
- [`data/arran_yolo_open_positive/arran.yaml`](/workspace/resume_bundle/data/arran_yolo_open_positive/arran.yaml)
- [`runs/best_yolo26l_open_positive`](/workspace/resume_bundle/runs/best_yolo26l_open_positive)

## Why The Bundle Was Cleaned

The repository originally contained:
- duplicate YOLO runs
- repeated validation folders
- RF-DETR experiments
- D-FINE experiments
- SAHI experiments
- planning notes created during exploration

Those were useful while searching, but they were not part of the strongest final workflow. The cleaned repository keeps the winning path and documents the rest in markdown instead of keeping every dead branch alive forever.
