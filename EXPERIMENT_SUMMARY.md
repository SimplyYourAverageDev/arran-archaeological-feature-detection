# ARRAN Experiment Summary

Date cleaned: 2026-04-02

## Executive Summary

The best overall model in this project is still `YOLO26l` on the `Open Positive` visualization.

Best reference result:
- checkpoint: [`runs/best_yolo26l_open_positive/weights/best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)
- `mAP50 = 0.6246`
- `mAP50-95 = 0.4473`

The main limitation is not lack of trying enough model families. The main limitation is the dataset:
- only `364` train images
- only `60` val images
- very small objects
- `small_cairn` is the weakest class by far

## What Worked Well

### 1. Open Positive was the right visualization

It consistently beat older baselines like the original `Hillshade` direction.

Why:
- it preserves subtle terrain cues better
- the detector learned stronger features from it than from the simpler visualizations

### 2. Moving from YOLO26n to YOLO26m helped

Earlier bundle baseline:
- model: `YOLO26n`
- result: about `0.523 / 0.387`

`YOLO26m` run:
- result: about `0.562 / 0.403`

Conclusion:
- model capacity was a real bottleneck at the small end

### 3. Moving from YOLO26m to YOLO26l helped again

Best `YOLO26l` result:
- result: `0.6246 / 0.4473`

Conclusion:
- `YOLO26l` was worth it on this dataset
- that was the last architecture jump that clearly paid off

### 4. Keeping image size at 1280 was the right default

`1280` was the best overall operating point for this project.

Why:
- small objects needed extra pixel footprint
- but larger size alone was not enough to win when the detector or training setup was weaker

## What Did Not Pay Off

### 1. Blindly rerunning the same YOLO26l recipe

Later reruns of the same `YOLO26l` setup did not improve and in one case regressed badly.

Example failed rerun:
- `mAP50 = 0.5417`
- `mAP50-95 = 0.3881`

Conclusion:
- the project is near the limit of model-only gains on the present data

### 2. Higher resolution as the first lever

The `1536` experiment helped some tiny-object behavior in earlier testing, but did not beat the best `1280` setup overall.

Conclusion:
- more pixels alone were not the answer
- the cost in speed and stability was not justified as a default path

### 3. SAHI sliced inference

The SAHI experiment under the tested settings was a clear miss.

Observed result:
- much worse than plain YOLO validation

Conclusion:
- SAHI is not kept as a supported workflow in this bundle
- inference slicing was not an easy win here

### 4. RF-DETR branch

`RF-DETR-M` learned sensible detections and `RF-DETR-L` improved on it slightly, but both still lost to `YOLO26l`.

Best RF-DETR direction:
- `RF-DETR-L` reached about `mAP50-95 = 0.4237`

Comparison:
- `YOLO26l`: `0.4473`
- `RF-DETR-L`: `0.4237`

Conclusion:
- respectable research branch
- not good enough to displace YOLO in this project

### 5. D-FINE branch

D-FINE consumed time but never became a credible contender on ARRAN.

Observed behavior:
- training losses moved
- validation stayed at zero for far too long
- even after tuning and cleanup, it did not become a practical path

Conclusion:
- D-FINE was removed from the cleaned bundle

### 6. DINOv3 as the next default experiment

This was assessed and rejected as the next practical move.

Why:
- high setup complexity
- not a simple drop-in detector replacement
- lower chance of near-term payoff than the YOLO path

Conclusion:
- DINOv3 remains a research idea only
- it is not part of the cleaned practical workflow

## Final Ranking

From best practical to worst practical:

1. `YOLO26l` on `Open Positive`
2. `YOLO26m` on `Open Positive`
3. `RF-DETR-L`
4. `RF-DETR-M`
5. older `YOLO26n` baselines
6. D-FINE branch
7. SAHI tested configuration

## Why The Score Is Probably Not The Absolute Ceiling

It would be a mistake to assume the dataset tops out exactly at `~0.45 mAP50-95`.

Reasons:
- the validation set is small
- tiny-object metrics are unstable
- label quality matters a lot at this scale
- `small_cairn` still looks data-limited

But it would also be a mistake to expect a huge jump from a fancier detector alone.

The evidence from this project says:
- architecture swaps gave diminishing returns after `YOLO26l`
- data quality and class coverage are the more likely remaining levers

## Best Next Steps If The Project Continues

### Highest-value work

1. Audit `small_cairn` labels carefully.
2. Add more `small_cairn` examples.
3. Add hard negatives that look confusing but are not targets.
4. Keep `YOLO26l` as the training baseline.

### Lowest-value work

1. More D-FINE tuning.
2. More RF-DETR tuning.
3. More blind reruns of the same `YOLO26l` recipe.
4. Jumping to DINOv3 without a very specific research plan.

## Cleaned Project Layout

Supported files:
- [`code/convert.py`](/workspace/resume_bundle/code/convert.py)
- [`code/train.py`](/workspace/resume_bundle/code/train.py)
- [`data/arran_yolo_open_positive/arran.yaml`](/workspace/resume_bundle/data/arran_yolo_open_positive/arran.yaml)
- [`runs/best_yolo26l_open_positive`](/workspace/resume_bundle/runs/best_yolo26l_open_positive)

Removed:
- RF-DETR helper scripts and outputs
- D-FINE helper scripts, configs, and outputs
- SAHI helper script and outputs
- duplicate YOLO runs and repeated val folders
- stale notes created during exploration

## Recommended Command

If you want one supported serious training run from this cleaned bundle:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --python .venv/bin/python code/train.py --preset full --data data/arran_yolo_open_positive/arran.yaml --cache ram --workers 12 --name arran_open_positive_l_1280_b8
```

If you want the best checkpoint directly:
- [`runs/best_yolo26l_open_positive/weights/best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)
