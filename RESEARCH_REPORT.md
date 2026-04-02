# ARRAN Detection Research Report

Date: 2026-04-02

## 1. Project Goal

The aim of this project was to train an object detector to identify archaeological features in LiDAR-derived terrain imagery from the ARRAN benchmark.

Target classes:
- `round_house`
- `small_cairn`
- `shieling_hut`

The practical objective was not just to make the code run. The objective was to determine which model family and training setup actually worked best on this dataset.

## 2. Problem Characteristics

This is a difficult object-detection task for several reasons:

### 2.1 Small dataset

The working split used in the cleaned bundle contains:
- `364` training images
- `60` validation images

That is enough to fine-tune pretrained detectors, but small enough that:
- validation variance matters
- overfitting is a real risk
- architecture changes can easily look better or worse than they really are on a single split

### 2.2 Small objects

The targets are small relative to the image tiles.

In practice this means:
- tiny boxes are harder to localize precisely
- weak annotations hurt more
- image size becomes important
- the hardest class can dominate the project outcome

### 2.3 Non-photographic imagery

The images are LiDAR-derived terrain visualizations, not ordinary RGB photos.

That matters because:
- common image augmentations are not always beneficial
- pretrained models still help, but the domain gap is real
- visually subtle terrain cues can matter more than color or texture

## 3. Working Dataset and Visualization Choice

The final study focused on the `Open Positive` visualization.

Why:
- it performed better than the older `Hillshade` direction
- it preserved subtle terrain structure more effectively for detection
- it consistently supported stronger results than the simpler alternatives tested earlier

The cleaned dataset is located at:
- [`data/arran_yolo_open_positive/arran.yaml`](/workspace/resume_bundle/data/arran_yolo_open_positive/arran.yaml)

## 4. Methodology

## 4.1 Base training framework

The mainline workflow used Ultralytics YOLO26 through:
- [`code/train.py`](/workspace/resume_bundle/code/train.py)

The project deliberately used pretrained weights and a restrained fine-tuning strategy suited to a small dataset:
- pretrained checkpoint initialization
- moderate augmentation
- low initial learning rate
- fixed image size
- frozen early layers
- early stopping or bounded training length

## 4.2 Mainline detector settings

The winning setup used:
- model: `YOLO26l`
- image size: `1280`
- batch size: `8`
- optimizer: `AdamW`
- freeze: `10`
- reduced augmentation relative to large-scale generic recipes

The design logic was:
- keep the detector strong enough to model subtle terrain patterns
- avoid excessive augmentation that could distort small archaeological targets
- use enough resolution that tiny objects occupy meaningful pixel area

## 4.3 Alternative branches tested

The study also explored:
- `YOLO26n`
- `YOLO26m`
- larger-image reruns
- SAHI sliced inference
- RF-DETR
- D-FINE
- DINOv3 as a possible future research path

These were investigated to answer a practical question:

Was the project primarily limited by model family, or was the tuned YOLO path already the strongest practical option?

## 5. Experiment Results

## 5.1 Main results table

The key experiments are summarized below.

| Experiment | Purpose | Result |
| --- | --- | --- |
| `YOLO26n`, `Open Positive`, `1280` | best earlier baseline | `mAP50 ≈ 0.523`, `mAP50-95 ≈ 0.387` |
| `YOLO26n`, `1536` | test whether more pixels alone solve small-object difficulty | `mAP50 ≈ 0.511`, `mAP50-95 ≈ 0.368` |
| `YOLO26m`, `1280` | test medium-capacity detector | `mAP50 ≈ 0.562`, `mAP50-95 ≈ 0.403` |
| `YOLO26l`, `1280` | test large-capacity detector | `mAP50 = 0.6246`, `mAP50-95 = 0.4473` |
| later `YOLO26l` rerun | check whether more of the same setup improves further | `mAP50 ≈ 0.542`, `mAP50-95 ≈ 0.388` |
| `RF-DETR-M` | transformer branch baseline | `mAP50 ≈ 0.587`, `mAP50-95 ≈ 0.415` |
| `RF-DETR-L` | larger transformer branch | best total checkpoint `mAP50-95 ≈ 0.424` |
| SAHI sliced inference | inference-time small-object recovery test | clearly worse than plain validation under tested settings |
| D-FINE-M | alternate detector family | did not become competitive; validation stayed effectively unusable |

## 5.2 Best YOLO26l run

Canonical best run:
- [`runs/best_yolo26l_open_positive`](/workspace/resume_bundle/runs/best_yolo26l_open_positive)

Reference checkpoint:
- [`best.pt`](/workspace/resume_bundle/runs/best_yolo26l_open_positive/weights/best.pt)

Reference direct validation:
- `mAP50 = 0.6246`
- `mAP50-95 = 0.4473`

Best training-curve row inside `results.csv`:
- epoch `51`
- `mAP50 = 0.62117`
- `mAP50-95 = 0.44296`

Important note:
- the direct validation of the saved best checkpoint was slightly better than the peak row recorded in the training CSV
- for public reporting, the direct validation numbers are the most useful project reference

## 5.3 Class-level interpretation

The project showed a consistent class pattern:

### `round_house`
- strongest class
- robust across multiple model families
- benefited clearly from the larger YOLO models

### `shieling_hut`
- generally moderate performance
- not trivial, but more stable than `small_cairn`

### `small_cairn`
- consistently the hardest class
- main driver of overall weakness
- likely most sensitive to label quality, tiny-object scale, and class imbalance

This is important because the final score is not evenly limited across all classes. The bottleneck is concentrated.

## 6. What Worked

## 6.1 Open Positive was the correct visualization to keep

This was one of the clearest early decisions in the project.

It worked better because:
- it preserved terrain shape cues more effectively
- it seemed to support better feature learning than simpler terrain renderings
- it gave a cleaner path to reproducible training

## 6.2 Scaling YOLO up to `l` was worth it

Moving from:
- `YOLO26n` to `YOLO26m`
- and then `YOLO26m` to `YOLO26l`

produced real gains.

This tells us the project was not initially limited only by data preprocessing. Model capacity did matter.

## 6.3 1280 was the best practical image size

The experiments showed that larger image size can help tiny objects, but resolution alone was not enough to beat the strongest 1280 workflow.

So the project conclusion was not:
- "higher resolution is useless"

The conclusion was:
- "1280 is the best overall operating point for this dataset and training setup"

## 7. What Did Not Work

## 7.1 Repeating the same YOLO26l recipe did not keep improving

Once the best `YOLO26l` run was found, later reruns did not outperform it.

This suggests:
- the project likely approached the limit of model-only gains on the current split
- more training of the same configuration is not a reliable path upward

## 7.2 1536 was not a free improvement

Higher resolution did not solve the problem by itself.

Likely reasons:
- slower training
- reduced stability
- no guarantee that extra pixels help all classes equally
- small datasets often do not reward every increase in model or image size

## 7.3 SAHI was not beneficial under the tested setup

SAHI was tested because small-object problems often benefit from slicing.

However, under the configuration tested here it did not help and instead degraded performance enough that it was removed from the cleaned workflow.

Important caveat:
- the SAHI evaluation used a separate COCO-style comparison path, so it was not perfectly identical to Ultralytics validation
- even with that caveat, the result was poor enough that it did not justify staying in the mainline bundle

## 7.4 RF-DETR was respectable but still behind YOLO26l

This matters because it shows the project did not simply assume YOLO would win.

The transformer branch was tested seriously enough to conclude:
- it can learn the task
- it can produce sensible detections
- but it did not beat the best tuned YOLO run

## 7.5 D-FINE was not a good use of time on ARRAN

D-FINE consumed effort in setup and cleanup, but it never converted into a competitive validation result.

The practical lesson is important:
- newer or more research-heavy detector families are not automatically better on a small, domain-shifted dataset

## 7.6 DINOv3 was not the right next default experiment

DINOv3 was considered as a possible future direction but rejected as the next practical move.

Why:
- it is primarily a backbone, not a simple drop-in detector replacement
- it would have required more engineering and detector-side integration
- there was no strong evidence it would beat the existing YOLO result quickly

## 8. Main Interpretation

The strongest conclusion from the full project is this:

The limiting factor is now more likely the dataset than the model family.

Evidence:
- scaling YOLO helped until `YOLO26l`
- switching to alternative detector families did not produce a breakthrough
- the hardest class remained `small_cairn`
- later reruns of the winning architecture did not move the ceiling upward

This means the next substantial gains are more likely to come from:
- cleaner labels
- more examples
- better hard negatives
- better validation design

not from endlessly replacing the detector.

## 9. Limitations

This project has several limitations that should be stated clearly in a public portfolio.

### 9.1 Small validation split

Only `60` validation images were used.

That means:
- metric swings can look larger than they would on a bigger benchmark
- one split can overstate or understate the true ranking

### 9.2 Tiny objects are annotation-sensitive

For very small boxes, slight annotation differences can have a disproportionate effect on strict IoU-based metrics.

### 9.3 No full cross-validation

This study used a fixed split rather than k-fold cross-validation.

That is acceptable for a focused benchmark bundle, but it limits the strength of general claims.

### 9.4 The study optimized for a practical portfolio-quality outcome

This repository is strongest as:
- a careful applied machine learning project
- a reproducible benchmark comparison
- an honest account of what did and did not work

It should not be framed as a final scientific answer to archaeological LiDAR detection in general.

## 10. Recommended Next Steps

If the project continues, the most valuable next steps are:

1. Re-audit `small_cairn` labels.
2. Add more `small_cairn` examples.
3. Add hard negatives that look visually similar to targets.
4. Consider a stronger evaluation protocol, such as alternate held-out splits or cross-validation.
5. Keep `YOLO26l` as the baseline unless new data changes the tradeoffs.

## 11. Final Ranking

From best practical result to weakest practical result:

1. `YOLO26l` on `Open Positive`
2. `YOLO26m` on `Open Positive`
3. `RF-DETR-L`
4. `RF-DETR-M`
5. stronger `YOLO26n` baselines
6. D-FINE branch
7. SAHI tested configuration

## 12. Public Presentation Guidance

For a portfolio or GitHub presentation, the most honest and strongest message is:

- the project investigated multiple model families rather than assuming one would win
- the best result came from a tuned large YOLO detector
- the work identified the actual bottleneck as data difficulty, especially tiny-object detection
- the repository was cleaned to preserve the reproducible winning path instead of keeping every failed branch forever

That is a strong research story because it shows:
- experimental discipline
- willingness to test alternatives
- technical judgment about when to stop chasing architecture novelty
- attention to reproducibility and cleanup
