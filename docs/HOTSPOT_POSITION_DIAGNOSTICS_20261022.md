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
