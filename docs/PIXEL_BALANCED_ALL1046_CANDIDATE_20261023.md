# Pixel-balanced detector with all official labels

The current official best remains `manual_local15_text8287.json` with hotspot
TIoU `.46318`. I trained two all-label classifier candidates while keeping
its nine-feature Logistic Regression selection process and frozen VLM reason
pass. Neither new file has an official score yet.

## Candidate using the original best detector

`final_official_all1046_localmethod_20261023_text_vlm_8287.json` keeps the
scored detector at SHA256
`526adb72201550e893dd487d30fc8d0f2090a00d4dfe2d1439574cd699d7a663` and fits
the nine-feature judge on all 1,046 official labeled images. Five-fold
scene-group OOF selected threshold `.9211976976`; OOF F1 is `.54545`. It
selects 1,962 IR panels. Its format check passed. It remains unscored.

## Candidate using the pixel-balanced detector

The detector starts from the manual-local detector, keeps the AnyThermal
encoder frozen, and is fine-tuned for 15 epochs on the diverse hand-annotated
local-hotspot dataset with content scales `1.0`, `.75` and `.5`. The detector
checkpoint SHA256 is
`4fdfa5fd111fa33e4be2d291170ca4b443f18ee964e8c65dea420e2502d21ab7`.
The 1,046 official labels are used to fit the same nine-feature panel judge,
not to train this detector.

On the predeclared historical 212-image holdout, the pixel-balanced judge
had F1 `.75897` at threshold `.97851`, compared with `.59524` for the scored
manual-local parent in the same historical evaluation protocol. The holdout
was not used as synthetic backgrounds; however, this is still an internal
validation result and does not establish hidden-test accuracy. Fitting the
judge on all 1,046 images with five-fold scene-group OOF chose threshold
`.9648293` (AP `.64975`, F1 `.67937`, 444 positive panels among 26,701
labeled panels).

The packaged candidate is
`outputs/submissions/candidates/final_official_all1046_pixelbalanced_20261023_text_vlm_8287.json`.
It contains 924 IR hotspot polygons, preserves EO and crack decisions, and
passes the supplied official format checker. Its SHA256 is
`41e83766ab0c84fda277ddac05785652f131f6b36c9bdc64cdf17b39525991df`.
The reason pass reused 848 matching cached answers and made 76 fresh vLLM
calls. Official score is pending; the lower test polygon count alone does not
show whether it is better.

A separate context-14 ROI pooling run completed 15 epochs, but its historical
212-image validation F1 was `.55924`, below the pixel-balanced run. Do not
promote that variant based on its detector AP50 alone.

## Reproduction

All artifacts are under
`outputs/experiments/position_hotspots_20261023/pixel_balanced/all_official_1046/`.
Fit, export, and package commands are recorded in the experiment logs and
text workspace manifests. The raw detector evaluation and judge report are
under `outputs/experiments/position_hotspots_20261023/pixel_balanced/evaluation/`.

## Comparison with the scored parent

Exact polygon comparison found 839 shared selections, 1,042 parent-only
selections, and 85 candidate-only selections. The parent-only set contains
783 false-colour and 259 gray panels; candidate-only contains 33 false-colour
and 52 gray panels. Net count falls by 957, with the modality mix staying
similar (parent 1,437 colour / 444 gray; candidate 687 / 237). Counts alone
cannot identify which removed panels are false positives or missed true
hotspots. A red-polygon sample gallery, including the previously flagged gray
cases, is available at
`outputs/experiments/manual_local_hotspots_20261022/submission_review/all_test/pixelbalanced1046_compare/index.html`.
