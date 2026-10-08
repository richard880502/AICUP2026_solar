# 已移除的方法（成績不佳，程式碼已刪）

2026-10-07 整理。程式碼都還在 git 歷史裡：`git show 1c32e4f:<路徑>`（`main` 的初版 commit）還原，例如
`git show 1c32e4f:archive/scripts/hotspot_cnn.py > hotspot_cnn.py`。

| 方法 | 原路徑（commit 1c32e4f） | 結果（證據） |
|---|---|---|
| 熱度分類器（面板相對同圖熱度，梯度提升）判斷 hotspot | `archive/scripts/hotspot_panel_clf.py`、`hotspot_clf_apply.py`、`hotspot_thr_sweep.py`、`hotspot_emit.py`、`archive/pvdefect/inference/hotspot_clf.py` | 離線 AUC 0.885；上傳（第 5 份）hotspot 0.0135，比基線 0.0354 差。原因後來查出：test 有 28.7% 偽彩色影像，模型沒看過 |
| ResNet18 面板裁切分類 | `archive/scripts/hotspot_cnn.py` | 離線 AUC 0.999 但疑似記住場景，未採用 |
| 合成熱區 + 學習曲線 | `archive/scripts/hotspot_curve_synth.py` | 合成熱區使離線 F1 0.663 → 0.504（有害） |
| 影像切片（tiling） | `archive/pvdefect/preprocessing/tile_images.py`、`archive/tests/test_tiling.py` | 提高解析度沒有幫助 |
| 其餘封存的診斷與未使用模組 | `archive/` 其餘檔案（`test_agreement`、`match_panels_feasibility`、`splits`、`thermal`、`merge`、`align_rgb_thermal`、`official_metric` 及其測試） | 結論已寫進報告；`panel_match.py` 保留了有用的部分 |
| VLM 自由作文產生根因 | `scripts/text/make_text_submission.py`、`scripts/text/vlm_text_eval.py`、`pvdefect/models/vlm/rootcause.py` 的 prompt 與 `ask` | 離線 BERTScore proxy 低於固定句（crack −0.18、hotspot −0.05）；上傳（第 8 份）F1_TEXT 0.6656，固定句版本（第 7 份）0.6931 |

## 仍保留但需注意

- `scripts/pipeline/dino_seg.py`：DINOv3 像素分割在 test 上畫出碎片、嚴格分組下不如 YOLO，**方法本身已放棄**；但 `dino_panel_probe.py` 還 import 它的 `Dino`／`render`，且 DINOv3 面板分類器在灰階還原影像上的結果尚未上傳驗證，所以暫時保留。
- `scripts/pipeline/hotspot_from_crack.py`（EO crack 映射到 IR hotspot）：候選已做好但尚未上傳，沒有分數。
- `scripts/text/make_text_choice.py` 的 `--method vlm`（VLM 看圖選句）：離線 0.739 低於固定句 0.774，同樣不建議使用；`--method knn`（CLIP 近鄰選句）仍保留，尚未上傳驗證。

## 2026-10-08 追加：已刪除的產物（權重、資料集、預測檔、候選檔都已刪，結論見 `docs/EXPERIMENT_LOG.md`）

YOLO26s、YOLO11m、hotspot 過取樣、全資料／偽彩色複製增強、EO 強增強、面板移植（v1/v2）、面板 ROI、DINOv3 面板分類器與像素分割頭、各縮放／解析度版本的 YOLO 權重；
`data/processed` 的衍生資料集（strict、dense35、transplant、hsx2、colour 複製版）、`data/cache`、舊預測檔與失敗的候選提交；
sd15-inpainting、DINOv3 S/L/ConvNeXt、`hf_ext`（HF 熱像資料集，只有影像層級標籤）。
保留：A 設定 IR 模型與種子重複版、EO 模型（#7 用的）、`IRd35_base`（壓力測試對照）、DINOv3-B、`test_ir_gray`，以及明天可能上傳的候選。
