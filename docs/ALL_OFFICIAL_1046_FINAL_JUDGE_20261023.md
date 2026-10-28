# Final judge trained on all official labels

The labeled official training data contains 1,046 images. The 834/212 split
was an internal development split used to measure earlier candidates; it was
not the official train-set size. This final candidate fits the best-scoring
manual-local detector's nine-feature Logistic Regression on all 1,046 images.

The local hotspot detector remains frozen at SHA256
`526adb72201550e893dd487d30fc8d0f2090a00d4dfe2d1439574cd699d7a663`.
The full-set judge threshold is `0.9211976976262859`, selected from five-fold
scene-group OOF predictions over all 1,046 images. OOF F1 is `.54545`; this
does not estimate the hidden test score. There is no held-out labeled set left
after fitting this final judge, so official evaluation is needed to establish
whether using all labels helps.

The candidate is
`outputs/submissions/candidates/final_official_all1046_localmethod_20261023_text_vlm_8287.json`.
It contains 1,962 IR hotspot polygons, preserves all EO objects and their 56
crack labels, and passes the supplied official format checker for 1,392 images
and 64,361 objects. Its SHA256 is
`a23d0e9fa5808a14890ec341ecbcc2d01e5c51243a7c621d81058b93efaeeede`.
The frozen VLM reason bank reused 1,889 hotspot answers and made 73 new calls.
The file has no official score yet and does not replace the `.46318` best.

## Reproduction

The feature cache holds all 26,701 labeled panels, matched to the frozen
detector. Fit the all-label OOF judge and export test decisions with:

```bash
.venv/bin/python -m scripts.analysis.fit_all_official_panel_judge \
  --features outputs/experiments/manual_local_hotspots_20261022/augmented/evaluation/official_features.json \
  --output outputs/experiments/position_hotspots_20261023/all_official_1046/judge
.venv/bin/python -m scripts.analysis.export_synthetic_panel_judge \
  --root outputs/experiments/manual_local_hotspots_20261022/augmented \
  --judge outputs/experiments/position_hotspots_20261023/all_official_1046/judge \
  --geometry outputs/experiments/india_full_20261020/original_geometry_best_known_text.json \
  --scored outputs/submissions/best/manual_local15_text8287.json \
  --output outputs/experiments/position_hotspots_20261023/all_official_1046/export
```

The export retains scored EO/crack objects, applies only the new panel judge
to IR, and checks format. The VLM packaging inputs, exact output digest,
threshold, fold report and cache manifest are in the private
`outputs/experiments/position_hotspots_20261023/all_official_1046/` directory.
