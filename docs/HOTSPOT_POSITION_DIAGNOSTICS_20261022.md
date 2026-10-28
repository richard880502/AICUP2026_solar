# Hotspot position and morphology diagnostics

The official best remains hotspot **0.46318**, 1,881 selected panels from
`manual_local15_text8287.json`. No new official improvement is established.

User inspection found HGB7 visibly worse. Keep that classifier as a research
comparison; do not promote its improved local F1 to the official best.

## Evidence driving the next experiment

- Old point centers were restricted to the central 20–80% of a panel.
- Old strips varied horizontally and started within the upper 26%, then
  continued to the bottom. Independent 50% image flips existed on both axes.
  This covers opposite edges, but not all partial strips or horizontal bars.
- User-identified unlabelled test cases: small bottom hotspot in test_063;
  block-like regions in test_114, 130, 155, 137; strip in test_225. These are
  visual diagnostics, not authoritative test ground truth or threshold targets.
- Two selected positive **training** images had no native detector evidence.
  128-pixel tiling restored evidence in both, but the existing classifier
  selected only one and introduced seven false positives in each image.
  This is insufficient evidence to enable tiling in submissions.
- Seven submitted IR hotspot contours are invalid. Four contain removable
  dangling lines; three repair to multiple components and require review.
  test_194 and test_202 are in the latter group. The scored file is unchanged.

## Matched augmentation comparison

Source: `scripts/pipeline/prepare_position_hotspots.py`.

Each arm has 768 training views: the same 384 real Solar/CSD sampled views,
plus 384 synthetic views. The latter comprise 48 point, 48 strip, 48 area,
48 normal geometries, each rendered in grayscale and INFERNO. The 48 normal
contexts exactly match point-positive backgrounds within and between arms.

Control uses the original heat shapes. Diverse uses 24 grid-stratified
points and 24 points near existing local brightness peaks; 48 strip examples
become equal groups of vertical partial strips, horizontal partial strips,
and local blocks. Five edge modes cover interior, left, right, top, bottom.
Area shapes remain unchanged. A brightness peak is not assumed to be a diode.

This is a combined morphology experiment, not an isolated causal test of
point location. Both arms change normal pairing compared with the scored
recipe; a matched control is necessary. Do not compare only the diverse arm
against the old score and attribute any change solely to new morphology.

Masks derive from actual added heat after clipping, warping and rounding.
All saved boxes must match saved masks. Invisible positives reject the shared
context for both arms. Eligible training backgrounds are fit-only normals.

## Validation aligned with the intended failure modes

Keep the original external110 plus synthetic120 baseline validation unchanged.
Add a separate diagnostic set generated on **calibration-only backgrounds**
with independent random seeds. Eligible fit scenes and calibration scenes
have no overlap (35 vs 8 scenes before sampling).

Report detection recall and normal-image false positives separately by gray /
colour, point placement, strip orientation, block, and target pixel size.
Stratify results by scene so many variants of one background cannot dominate.
Synthetic morphology coverage does not prove real-world accuracy. Preserve
real external holdouts and official held-scene evaluation; do not choose
thresholds from visual test feedback or tune repeatedly on historical final212.

Commands:

```bash
.venv/bin/python -m scripts.pipeline.prepare_position_hotspots \
  --output data/processed/yolo/position_hotspots_20261023
.venv/bin/python -m scripts.pipeline.prepare_position_hotspots \
  --partition calibration \
  --output data/processed/yolo/position_hotspots_calibration_20261023
```

The dataset names carry 20261023 as an experiment identifier; construction
started on 2026-10-22 UTC. Data generation is not detector training.

Python checks: pylint 10/10 and mypy passed for both generator modules.
Twelve original render cases retained identical image and mask hashes after
adding the optional custom pattern argument. All 96 paired normal views in
the generated fit comparison have identical pixel hashes between arms.

## Execution state

Both datasets were generated and audited: 384 synthetic fit views per arm,
384 diagnostic calibration views per arm, eight sampled calibration scenes,
no train/calibration background or scene overlap. All mask boxes pass.
The 230 original validation views retain identical source image/label paths.

`scripts/tools/run_position_hotspots_20261023.sh` is launched as user service
`pv-position-hotspots-20261023.service`. It waits for at least 3,500 MiB free
on either GPU; it does not stop existing GPU jobs. Each arm first runs a
two-step smoke, then 15 epochs with batch8 and frozen encoder, followed by
the existing classifier evaluation. Arms run sequentially. Both start from
the **scored manual-local last.pt**, not the older Solar/CSD checkpoint.
This is a matched continuation experiment. A running queue is not evidence
that optimization has started; inspect `stage.txt` and training metrics.

## Independent deduplication candidate

`outputs/submissions/ready/local15_dedup085.json` preserves all surviving
objects, coordinates and reasons from the scored file. At IoU0.85 it removes
exactly three hotspot duplicates: test_228, test_432 and test_496. Count is
1,881 → 1,878. EO and normal IR objects are unchanged. It does not repair
self-intersecting contours or change model selection. Official format check
passed with all 1,392 images; no new official performance score is available.

SHA256: `4b1bb86d7d2fd40c5c8d4885323a87631d7cce4246208ec674df83235490bdde`.
Private before/after previews and exact removals are stored under
`outputs/experiments/hotspot_training_failures_20261022/dedup085/`.

## Raw-mask geometry diagnosis and repair

Original panel geometry traces to YOLO11s-seg v6a. Re-inference on CPU with
its original checkpoint shows a dominant component plus disconnected small
islands in test_194 and test_202. Their exported `masks.xy` connects the
islands; simplification preserves crossing connector lines. Extracting the
largest external contour directly from `masks.data` avoids those connections.
Do not fit an unrestricted rectangle on clipped image-edge panels: it can
extend outside the image (observed in test_194).

`scripts/analysis/repair_submission_from_masks.py` uses single-polygon
make_valid results to remove dangling lines, or raw-mask matches with raster
IoU>=0.8 and main-component area fraction>=0.95. Otherwise it leaves the
original unchanged. It repairs six of seven invalid hotspot contours:
test_172,193,194,202,396,630. test_072 fails the conservative match gate and
its main mask appears to span adjacent panels; it remains unresolved.

`outputs/submissions/ready/local15_geom6.json` changes exactly those six point
lists. All image keys, object counts, selections, labels, reasons, EO objects,
and other contours remain unchanged (1,881 hotspots). It is a separate
unscored geometry-only candidate, without the deduplication change. Official
format check passes; that check does not prove semantic polygon correctness.
Both the repair source and scale-evaluation source pass pylint10/10 and mypy.

## Scale benchmark runtime

`scripts/analysis/evaluate_position_scales.py` measures the scored detector at
1.0,0.75,0.5 content scales on fixed-size black canvases. The 384 calibration
views produce 1,152 predictions, batch1, fixed confidence reporting at
0.01,0.1,0.3,0.5, with exact rounded resize and box-offset transforms.
Identity pixels/boxes, half-scale offsets and input immutability were checked;
a six-inference smoke completed. The full baseline is running on CPU as
`pv-position-scale-baseline-20261023.service`, with resumable per-image raw
predictions and morphology/domain/scene summaries. Partial summaries are
incomplete and cannot support final performance claims. These are local-box
metrics, not whole-panel classifier or official scores.

## Remote execution (user-authorized 192.168.1.78 GPU0)

The user provided `/tmp2/richard/pv_detect` on wingene-78. The waiting local
training service was stopped before optimization; no training was discarded.
Both new-morphology arms now run on the remote RTX4090 GPU0, followed by the
matched control. GPU1 and pre-existing workloads are untouched.

The remote Python3.11.11 venv uses torch2.8.0+cu128, torchvision0.23.0+cu128,
transformers5.18.0, numpy2.4.6 and pillow12.3.0, matching the source environment.
9,174 source/data/model files passed SHA256 verification. Copied dataset
manifests point to the remote physical files and preserve original ancestry
paths in separate metadata fields. Image/label bytes are unchanged.

Scripts:

- `scripts/tools/run_position_hotspots_remote_20261023.sh`: background service
  `pv-position-hotspots-20261023.service` on remote host. It pins physical GPU0,
  requires 7GB free before the first two parallel arms, and checks each with
  a two-step smoke. Then15epochs/batch8 and unchanged encoder per arm.
- `scripts/tools/sync_position_hotspots_remote_20261023.sh`: local service
  `pv-position-hotspots-sync-20261023.service` pulls logs/results every minute;
  fixed last.pt is transferred only after completion and SHA256 checked.

Arms are `control` (legacy shapes, paired normals, native scale), `diverse`
(new shapes, native scale), `multiscale` (same diverse data with uniformly
sampled 1.0/0.75/0.5 scene content). Every arm uses the same scored parent,
seed,768views/epoch,15epochs and frozen encoder. The native-only loader
retains pixel/box/RNG parity with the previous loader. Half-scale target
mapping, empty targets and input immutability checks passed. New loader and
trainer pass pylint10/10 and mypy; both Bash scripts pass bash -n.

Both remote smoke runs passed: encoder unchanged, neck updated. Live process
and GPU0 utilization were verified during formal training. Primary official
panel classifier evaluation is scripted after all three arms complete;
exported model candidates still need final text handling and official scoring.

The original-detector synthetic scale benchmark finished all1,152 predictions.
At fixed confidence0.1, gray local-box recall falls0.4375→0.3056→0.2431 at
scales1.0/0.75/0.5; colour falls0.4028→0.2847→0.2292. Each domain/scale has
192views,144positives. These IoU0.5 local-box metrics establish sensitivity
on this synthetic diagnostic set; they do not establish official improvement.

The additional 1,922 calibration diagnostic files passed SHA256 verification
on the remote host. `pv-position-scale-arms-20261023.service` waits for primary
training/evaluation completion, then benchmarks the scored parent and each
fixed epoch15 arm on GPU0 with identical batch1 inference. The local sync
service waits for these summaries too. This separates morphology, scale and
normal-source detection counts without changing confidence thresholds.

## Completed detector and native-judge results

All three15-epoch arms, native judges, native test predictions and four
GPU-matched diagnostic runs completed and synced. No official score exists.

| Arm | Native grouped OOF F1 | Historical212 F1 | Test hotspots (gray/colour) |
|---|---:|---:|---:|
| Scored parent | .55702 | .59524 | 1881 (444/1437) |
| Matched continuation control | .48485 | .36923 | 2490 (628/1862) |
| Diverse morphology | .69388 | .65574 | 1369 (292/1077) |
| Diverse + content scales | .68786 | .66667 | 936 (209/727) |

The native OOF thresholds are .78469758(control), .97186607(diverse), and
.96339637(multiscale). Counts are diagnostics, not calibration targets.
The multiscale model selects the two user-identified left-top panels in
test_262; it still misses one corresponding left-top panel in test_255.
Thus the observed scale improvement is incomplete, and fewer selected panels
must not be presented as better official accuracy.

On half-scale synthetic gray diagnostics, local-box recall at conf0.1 is
.2431(parent), .1806(control), .2222(diverse), .3819(multiscale). Normal-source
raw detections are164,84,120,280 respectively across48normal views. The
aggregate multiscale gain includes extended-area targets: tiny grid/anchor
points remain weak, so the aggregate is not evidence of solving small spots.
These scene groups derive from average-linkage image correlations; disjoint
group IDs are not proof that all physical-scene duplicates have been found.

Two separate candidates have complete vLLM text and exact cache replay:

- `ready/pos_diverse_text8287.json`: SHA256
  `0df0df2f8f87516b83f94603559e108dbfc53248f47b50eec24b6d3d1016484c`.
- `ready/pos_multiscale_text8287.json`: SHA256
  `26f409f8beccb9a279bd3bdf12555c21baf93a87b2d31405502a4569df23a1b9`.

Both preserve the scored EO objects/text and the model's exact IR decisions.
232new union VLM answers were obtained on8287, with known answers reused;
no fallback was used. Official format checks passed for all1392images.
Model comparison page: `http://192.168.1.77:8765/position_compare/index.html`.
The original scored review page is unchanged. Neither candidate is promoted.

## Scale-augmented classifier experiment

`scripts/analysis/fit_scale_augmented_judge.py` fixes the multiscale detector
and adds official-panel statistics at0.75/0.5 to the native training views.
Each original panel has total weight1 across variants; original scene-fold
assignments are fixed before augmentation. All versions of an image stay in
the same fold. Classifier family and C remain unchanged. A single threshold
comes from pooled scale OOF; each scale is reported separately. Historical212
remains development, and the detector ancestry limitation still applies.

The native control reproduced OOF F1/AP/threshold within1e-6 before remote
launch. Pylint10/10 and mypy passed. This experiment is running as
`pv-scale-augmented-judge-20261023.service` on remote GPU0. No detector weights
are updated, and no test count or test feedback is used for fitting.

That classifier experiment finished without a convincing improvement.
Historical native F1 is .65560 versus .66667; at0.75 it is .51142 versus
.48069, and at0.5 it is .09790 versus .09150. Half-scale recall stays7/86
for both classifiers, despite70/86 positives having center-mapped detections.
The new test selection is also936panels. It remains a research candidate,
not a new ready submission or promoted best.

The next pilot fixes all model weights and the native classifier, comparing
full-canvas versus uniformly cropped foreground at1/.75/.5 on historical212.
Rules are RGBmax>4/255, connected-component area>=64, and1%extent margin
(minimum2pixels); empty masks retain the full canvas. It preserves actual
pixels and restores detector box offsets before panel pooling. Both branches
use batch1. No individual test IDs, test counts or fitting enter this pilot.
Source: `pvdefect/inference/thermal_foreground.py` and
`scripts/analysis/evaluate_foreground_scales.py`. Noise exclusion, component
retention, pixel preservation, coordinate restoration, no-mutation and empty
fallback checks passed; pylint10/10 and mypy passed. It runs on remote GPU0
as `pv-foreground-scale-pilot-20261023.service`.

## Foreground results and paired evidence

The fixed-classifier foreground pilot completed. Historical212 panel F1 at
native/.75/.5 is .66667/.48069/.09150 for full canvas and
.60938/.56827/.56827 for cropped foreground. Half-scale recall rises from
7/86 to77/86. All258 positive panel variants retain their annotated area
within floating-point tolerance; none loses more than5% to the crop.
This shows a scale sensitivity, not an unconditional improvement.

Refitting the same nine-feature classifier with foreground normalization
for both official features and test inference completed on78 GPU0 as
`pv-foreground-judge-20261023.service`. The wrapper uses single-image
detector calls even when its caller batches samples, avoiding crop-aspect
padding differences between classifier fit and test prediction.
Detector weights remain the exact multiscale epoch15 checkpoint.

| Input / judge | Training scene OOF F1 | Historical212 AP / F1 | Test count |
|---|---:|---:|---:|
| Full canvas, native9 | .68786 | .74430 / .66667 | 936 |
| Foreground, refitted9 | .66667 | .58009 / .55973 | 1295 |
| Paired full+foreground18 | .67643 | .65834 / .57951 | Not exported |

The paired classifier keeps C0.1, balanced logistic and the same five scene
folds, zeroing probability only if both views have no center-mapped box.
It verifies panel IDs, labels and checkpoint identity before joining views.
Neither foreground classifier improved historical precision/F1, so neither
is promoted or packaged with VLM text. The ready diverse/multiscale files
and scored best remain unchanged. These development comparisons do not
establish an official score.

Reproduction from the experiment parent root:

```bash
.venv/bin/python -m scripts.analysis.evaluate_manual_local_hotspots \
  --root outputs/experiments/position_hotspots_20261023/multiscale_foreground \
  --device cuda:0 --foreground
.venv/bin/python -m scripts.analysis.fit_foreground_evidence \
  --root outputs/experiments/position_hotspots_20261023
```

Create each new variant root with a relative `detector -> ../multiscale/detector`
symlink first. Evaluation and paired-output destinations must not already
exist. Actual remote root is `/tmp2/richard/pv_detect`, local mirror is
`/tmp2/richard/pv_defect`. Artifacts and raw feature rows remain private.

## Fixed overlapping-tile experiment

The next frozen-detector experiment runs as
`pv-tiled-judge-20261023.service` on78 GPU0. Every image uses full canvas
plus four corner crops, each60% width/height. Crops run individually,
boxes return to original coordinates, and class-aware NMS IoU0.5 suppresses
cross-view duplicates. Rules are identical for all official and test images;
no per-test-ID rule or test-count calibration is used. The same official834
training split refits native9, with threshold selected by scene OOF.

```bash
.venv/bin/python -m scripts.analysis.evaluate_manual_local_hotspots \
  --root outputs/experiments/position_hotspots_20261023/multiscale_tiles \
  --device cuda:0 --tiles
```

`pvdefect/inference/thermal_tiles.py` implements these fixed views. Runtime
checks cover single-image calls, restored corner coordinates, cross-view
NMS, tiny-image fallback and batch ordering. Foreground checks also cover
coordinate restoration, no pixel mutation and empty-mask fallback.
All eight changed Python modules passed pylint10/10 and mypy. The local
git hook remains configured through `.githooks` as previously authorized.

## Completed tiling diagnostics and high-resolution training

The tiled multiscale classifier completed with OOF AP/F1 .56289/.56608,
historical212 AP/F1 .55513/.55670, and threshold .93631474. It selects930
test panel groups. This is worse than native multiscale historical F1
.66667; it is not packaged as a ready submission.

Matched synthetic scale diagnostics completed for both scored parent and
multiscale detectors, with identical tiled rules and confidence0.1:

| Detector/input | Gray native recall | Gray half recall | Half normal boxes |
|---|---:|---:|---:|
| Scored parent/native | .43750 | .24306 | 164 |
| Scored parent/tiled | .56250 | .46528 | 566 |
| Multiscale/native | .63194 | .38194 | 280 |
| Multiscale/tiled | .70833 | .63194 | 794 |

Each recall denominator is144 positive targets; normal boxes are raw detector
outputs across48 normal views, not unique panels or submission hotspots.
At half scale, scored-parent grid-point TP increases4/24→13/24 and
near-anchor-point TP2/24→6/24. Multiscale tiled counts are11/24 and8/24.
Thus magnification can recover local signals while amplifying false boxes.

Actual submitted research polygons, in red with one-based object numbers:
`http://192.168.1.77:8765/zoom_compare/index.html`. The renderer pins each
source JSON SHA256 and makes no prediction changes. On test_255, the tiled
candidate selects the user-identified left-top pair; on test_262 it also
selects the pair. On test_114 it selects a lower panel, **not** the upper
square anomaly. On test_063 it selects the bottom target-like region and
another panel. These qualitative checks do not supply ground truth scores.

A CPU exploratory concatenation of scored-parent9 + multiscale9 gave
training OOF AP/F1 .61974/.64212 and historical AP/F1 .75415/.68085 at
threshold .96984910. Despite the small historical gain, OOF F1 fell versus
native multiscale; this exploratory fit was not exported as a candidate.

The next controlled training arm is `diverse_highres`: identical diverse
768-view dataset, scored-parent initialization, seed20261022, batch8,
learning-rate multiplier.25 and15epochs, changing only min/max resize from
448/640 to896/1280. Content scales remain1.0. Encoder parameters are frozen;
only the existing detector trainable parameters update. This differs from
inference-only tiling because the head learns positive and normal evidence
at the new resolution. It does not guarantee a higher official score.

The high-resolution smoke passed two updates, unchanged encoder and updated
neck, with peak allocated CUDA memory2,184,842,240bytes. It ran concurrently
with the final diagnostic task without exceeding available GPU0 memory.
First full epoch completed96updates in80.13seconds, with encoder unchanged.
Actual resize and ROI alignment are saved in args.json and restored by the
existing detector loader. Inheritance, explicit overrides and invalid-size
rejection were checked before launch; pylint10/10 and mypy passed.

Remote background runner `pv-highres-position-20261023.service` executes
`scripts/tools/run_highres_position_20261023.sh`, then refits the same9-feature
judge and exports the research candidate. Local
`pv-highres-position-sync-20261023.service` runs
`scripts/tools/sync_highres_position_20261023.sh`; it syncs metadata during
training and verifies final last.pt SHA256 after evaluation. Observation
connection failures retry, without restarting training. The diagnostic
runner is `scripts/tools/evaluate_tiled_scale_diagnostics_20261023.sh`.
All work uses physical GPU0 on78, with no local GPU training.

The high-resolution run and follow-up diagnostics have completed. Final
paired-view metrics, rejected classifier probes, replayable research candidate
and the next matched fixed/mixed-resolution experiment are recorded in
`docs/HOTSPOT_SCALE_RESULTS_20261022.md`. The official best is unchanged.
