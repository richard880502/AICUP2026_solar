# Hotspot scale diagnostics and the next controlled experiment

The official best remains hotspot0.46318, reported by the user for
`best/manual_local15_text8287.json`. None of the models below has a new
official score. All reported F1/AP below are panel classification diagnostics,
not platform TIoU. Historical212 is reused development with positives in only
two scene groups; classifier OOF does not remove detector background ancestry.

## Fixed-threshold paired views

`scripts/analysis/evaluate_panel_views.py` uses the same212 images at full/half
content size on a fixed canvas and gray/INFERNO appearance. Image content and
all annotated polygons transform together. Each frozen native judge keeps
its original training-OOF threshold. All detector calls use batch1; no fitting
or test-count calibration occurs. Detector, judge, source and sample identities
are pinned in each protocol. Panel IDs/labels, empty evidence and unchanged
source polygons passed a runtime fixture check.

| Frozen model | Gray full F1 | Gray half F1 | INFERNO full F1 | INFERNO half F1 |
|---|---:|---:|---:|---:|
| Scored parent | .59524 | .08421 | .65833 | .10778 |
| Diverse morphology | .65574 | .09231 | .66939 | .10938 |
| Diverse + content scales | .66667 | .09150 | .71366 | .11940 |
| Diverse high-resolution | .52459 | .32407 | .55150 | .52137 |

The original official IR images are operationally gray-like:834 training and
212 historical images have95th-percentile RGB channel range<=5. This census
does not describe EO images or prove that every actual test colour style is
represented by INFERNO. On this paired diagnostic, scale degradation is
larger than the single synthetic appearance shift.

Half-gray errors,86 positive panels per model:

| Model | Selected true panels | No center-mapped box | Has box, rejected | FP |
|---|---:|---:|---:|---:|
| Parent | 8 | 45 | 33 | 96 |
| Diverse | 6 | 37 | 43 | 38 |
| Content scales | 7 | 16 | 63 | 60 |
| High-resolution | 35 | 2 | 49 | 95 |

"Has box" means any detector center inside the annotated panel. It does not
prove that the box hits the real hot region. On the separate synthetic local
IoU0.5 diagnostic at confidence0.1, high-resolution half-gray recall is.25
versus.38194 for content scales. Grid-point TP is4/24 versus3/24, and
near-anchor TP6/24 versus3/24. High-resolution reduces raw normal-view boxes
to59 versus280, but has not solved tiny point localization.

The48 native training point targets have approximate short-side quartiles
2.63/10.28/13.13/19.47/36.75pixels at the448 detector transform; only6/48
are<=8pixels. The half-size diagnostic has19/48<=8pixels. Thus location
diversity does not establish adequate coverage of very small targets.

## Negative follow-ups

The high-resolution model completed15epochs,96updates/epoch, fixed last.pt,
encoder unchanged. Its native OOF AP/F1 is.64234/.64942 at threshold.94837001;
historical AP/F1 is.62061/.52459. It selects1325 test panels, not a new best.

High-resolution scale-augmented9 fitting also completed: all scales remain
in the same scene fold, total sample weight1/original panel, threshold from
pooled training OOF. Native/half historical F1 is.52000/.23116, so this
classifier is not promoted. Exact same-cache native/augmented comparison is
saved privately as `scale_augmented_judge/held_threshold_transfer.json`.

Additional CPU exploratory fits were not exported:

- Native rank3-only judges lose OOF precision: F1.27994 for content scales,
  .33177 for high-resolution. Every scene having a best-ranked panel is
  insufficient evidence of an anomaly.
- Rank3 plus within-image standardized score/sum/mass contrast gives OOF
  F1.41945/.50042 respectively. Some historical AP improves, but frozen
  threshold precision remains insufficient; no test threshold was tuned.
- Paired content-scale9 + high-resolution9, C.05, equal-weight scale training,
  gives native/half historical F1.61765/.16923. This does not justify a new
  paired submission. Whole-panel detector evidence alone is not enough.

Actual polygons for five models are shown in red at
`http://192.168.1.77:8765/resolution_compare/index.html`. It includes the
scored parent, content scales, foreground, tiled and high-resolution outputs.
It does not add missed targets, change geometry, or label ground truth.

## Controlled network-resolution training

The next experiment changes training network resize, rather than merely
shrinking scene content inside a fixed canvas. Two arms share dataset,
scored-parent checkpoint, optimizer reset, seed20261022, batch8,15epochs and
96updates/epoch. Both use max_size1280 to avoid an aspect-ratio cap confound.

- `control`: train/eval short side448.
- `mixed`: train short sides448/672/896 uniformly, eval short side448.

Both use the diverse768-view dataset with native content scale1.0 and a
frozen AnyThermal encoder. Image exposure and update budgets match; compute
budgets differ. This tests whether training across token-grid resolutions
stabilizes the learned detector evidence. No improvement is claimed yet.

Torchvision samples training min_size entries but uses the last for eval.
`configure_geometry` places the native eval size last and stores both native
reload geometry and the actual training list. A real torchvision-transform
check observed all three training sizes and fixed448 evaluation, and rejected
duplicate, missing-native, negative and oversized lists.

Remote GPU0 on192.168.1.78 runs
`pv-resolution-training-20261023.service` through
`scripts/tools/run_resolution_training_20261023.sh`; both smoke checks
passed before training. Local `pv-resolution-training-sync-20261023.service`
uses `scripts/tools/sync_resolution_training_20261023.sh` to copy metadata
and only immutable completed checkpoints, with SHA256 verification.
Original user GPU services and GPU1 are untouched.

### Separating per-image resize from batch padding

Inspection of the installed torchvision source on both hosts confirms that
`forward` calls `resize` for each image, each training `resize` samples a
min_size, then `batch_images` pads to the largest dimensions in that batch.
Consequently the existing `mixed` arm samples **per image**. A small image
can be padded to the token grid needed by a larger peer, whereas batch1
inference does not have that peer. This is a possible confound, not proof of
the cause of any result. Existing control/mixed runs remain unchanged.

An additional `batch_mixed` arm uses the same sizes448/672/896 but chooses
one min_size for the entire batch. `pvdefect/models/batch_resolution.py`
temporarily fixes that size for the supervised forward and restores the
original tuple in a finally block. A dedicated CPU generator seeded with
training seed+1 isolates the resolution draw from augmentation RNG. Native
behavior is preserved when no generator is passed. This still allows the
ordinary padding caused by differing image aspect ratios.

`--batch-resolution` enables this path. Each training epoch records its
actual size histogram, and evaluation remains fixed448. Runtime checks with
real torchvision transforms verified uniform sizes within batches, all
three sizes across repeated draws, RNG isolation, exception restoration and
default passthrough. The GPU smoke passed three updates, unchanged encoder
and updated neck, with sizes896once/672twice and peak allocated2,060,752,896
bytes. Full epoch histograms will audit exposure beyond this short smoke.

It runs on78 GPU0 as `pv-batch-resolution-training-20261023.service` via
`scripts/tools/run_batch_resolution_20261023.sh`. The independent local
`pv-batch-resolution-sync-20261023.service` uses the backward-compatible
optional arm/unit/held arguments of `sync_highres_position_20261023.sh`,
waiting for the final held-view report before hashing/copying last.pt.
All three training arms have the same dataset, parent, update budget and
fixed native evaluation recipe. This extra arm tests the padding confound;
it is not yet evidence of improvement.

### Completed fixed versus per-image-mixed comparison

Both original arms completed15epochs and their fixed native judges and
paired-view evaluations. Batch1 historical F1:

| Arm | Gray native | Gray half | INFERNO native | INFERNO half |
|---|---:|---:|---:|---:|
| Matched fixed448/max1280 | .58909 | .10448 | .63566 | .10853 |
| Per-image mixed | .69333 | .11940 | .76555 | .13913 |

OOF F1 is.69516/.69730 respectively. Native historical AP, however, falls
from.70063 to.58146. The mixed model selects1178 test panels and still misses
the user-identified left pair in test_255/262/432: selected object IDs are
19/none/none respectively. These qualitative checks are not test labels for
fitting or threshold selection. The mixed model is not promoted merely for
its higher historical F1, and no new VLM package was generated for it.

Both frozen checkpoints are also running the independent calibration-scene
local shape/scale diagnostic through units
`pv-resolution-control-scale-20261023.service` and
`pv-resolution-mixed-scale-20261023.service`. This provides local target
matching and normal-source counts alongside panel classification, rather
than treating any box inside an abnormal panel as a correct heat detection.
The batch-synchronized arm subsequently completed all15epochs, with actual
per-epoch resolution counts saved; epoch4 used896/672/448 for31/38/27batches.
Its OOF F1 is.68344 and historical AP/F1 is.38551/.51389. Batch1 paired-view
F1 is.51389/.15385 for native/half gray, and.58519/.18987 for INFERNO.
Synchronization did not produce a better general model and was not promoted.

The next frozen-detector investigation, including exact heat-mask panel
ownership, scene-excluded stress tests, fresh synthetic judge-training views
and source-weight controls, is recorded in
[SYNTHETIC_PANEL_JUDGE_20261022.md](SYNTHETIC_PANEL_JUDGE_20261022.md).

## Candidate text, replay and implementation checks

High-resolution research control is separately available as
`history/candidates/pos_highres_text8287.json`, SHA256
`63d62b2e63170dd6018024cf59e40a859213dc3b4ef2af888bddd0247f5c9904`.
It has1325 hotspots,56cracks, preserved scored EO content and unchanged model
IR decisions.385 fresh cause answers ran on8287; all other answers were reused.
No fallback was used. Official format check and exact frozen cache replay
passed. It is not promoted to the priority ready candidates.

`pvdefect/models/vlm/thermal_reason.py` preserves the scored hotspot prompt,
option order, grayscale input,256px context/panel tile and JPEG quality92.
Six comparisons across three real polygons and both paired-crack flags
produced identical prompt/JPEG content to the historical implementation.
Unparseable responses raise an error. The VLM never selects hotspot panels.
Private frozen base/cache/sentence bank/replay manifest live under
`position_hotspots_20261023/text8287/highres_native/`.

Nine-feature extraction now groups image indices in one pass rather than
scanning all rows for each image. Its full26701-row official matrix is
bit-identical to the previous implementation, including a separate interleaved
tie fixture. This changes runtime only, not feature definitions or decisions.
Changed Python files pass pylint and mypy; shell runners pass bash syntax
checks. Source and research records are backed up without publishing images,
raw per-panel predictions, submissions or model weights.
