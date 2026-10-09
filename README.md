# AICUP 2026 太陽能板瑕疵偵測（EO + IR）

比賽：結合少樣本學習、資料生成與多模態 VLM 之太陽能板瑕疵檢測與根因分析（AIdea）。
任務：EO（可見光 1920×1080）與 IR（熱像 640×512）**各自獨立預測**多邊形（`solar_panel` / `crack`[EO] / `hotspot`[IR]），異常另附一句中文根因。
計分：70% 定位（以 TIoU 為基礎的 F1，三類平均）＋ 30% 根因文字（BERTScore-F1，只計已配對的異常）。官方評分程式（evaluation kit）至今未取得。

**本 repo 不含**競賽資料、模型權重、提交檔（皆在 `.gitignore`）。資料請自行放到 `data/raw/`。

## 目前進度（2026-10-07）

| 提交 | F1_TIoU | crack | hotspot | panel | F1_TEXT | 內容 |
|---|---|---|---|---|---|---|
| #1 | 0.5296 | 0.9036 | 0.0351 | 0.6501 | 0.0 | YOLO11s-seg（EO 960、IR 640），無 NMS |
| #4 | 0.5338 | 0.9036 | 0.0354 | 0.6624 | 0.0 | + 多邊形 NMS |
| #5 | 0.5263 | 0.9036 | 0.0135 | 0.6618 | 0.0 | hotspot 改用熱度分類器（變差） |
| #6 | 0.5412 | 0.9036 | 0.0067 | 0.7133 | 0.0 | IR 面板用尺度增強 YOLO A；hotspot 用 DINOv3 面板分類器（變差） |
| #7 | 0.6618 | 0.9036 | 0.1903 | 0.8914 | 0.6931 | **test 的偽彩色 IR（28.7%）先還原成灰階**再用 YOLO A 推論 |
| #8 | 0.6618 | 0.9036 | 0.1903 | 0.8914 | 0.6656 | 同 #7，hotspot 文字改用 VLM 自由作文（F1_TEXT 變差） |
| #9 | 0.6032 | 0.8441 | 0.0772 | 0.8882 | 0.6931 | EO 強增強重訓（71 crack）+ hotspot 用面板 ROI 分類器（267 個）：兩項都變差 |
| #10 | 0.6417 | 0.8441 | 0.1903 | 0.8907 | 0.6931 | 只換 EO 強增強、IR 同 #7：crack 變差（−0.06），hotspot 與 #7 完全相同（評分可重現） |
| **#11（最佳）** | **0.6695** | 0.9036 | **0.2135** | 0.8914 | 0.6931 | **同 #7，hotspot 信心門檻 0.5 → 0.25（568 → 856 個）**：只改門檻，hotspot +0.023 |
| #12 | 0.6652 | 0.9036 | 0.2013 | 0.8908 | **0.0**（原因不明） | 全彩色 IR 模型（238 個 hotspot，預測數僅 #11 的 28%）：hotspot 與 #11 相當 |
| #13 | 0.6270 | 0.9036 | 0.0901 | 0.8872 | 0.6931 | EfficientNet 逐片分類器 118 個 + 補 A 的 236 個（異常 410，**文字回到 0.6931**）：hotspot 差，分類器的挑選幾乎沒命中 |

**最重要的發現**：test 的 IR 影像有 200 / 696（28.7%）是 INFERNO 偽彩色，訓練集 0%，模型從沒見過；灰階還原後 panel +0.178、hotspot 從 0.007–0.035 升到 0.19。細節見 [`docs/DINO_REPORT.md`](docs/DINO_REPORT.md)（含 DINOv3 實驗與偽彩色發現），已移除的失敗方法見 [`docs/REMOVED_METHODS.md`](docs/REMOVED_METHODS.md)。

**最佳版本（#11）= #7 + hotspot 門檻 0.25：[`docs/METHOD_REPORT_v11.md`](docs/METHOD_REPORT_v11.md)；完整流程見 [`docs/METHOD_REPORT_v7.md`](docs/METHOD_REPORT_v7.md)**；完整歷程與實驗見 [`outputs/experiments/`](outputs/experiments)、[`docs/METHOD_REPORT.md`](docs/METHOD_REPORT.md)、[`docs/progress_log.html`](docs/progress_log.html)。

主要發現（細節與證據見報告）：
- 驗證集不能代表 test：驗證 F1≈1.00，test 的 hotspot 只有 0.035。test 的 IR 面板約小一半（√面積中位數 21 px，訓練集 39 px）。
- 訓練中：把偽彩色當資料增強（`to_yolo.py --colourize`，每張訓練圖多一份 INFERNO 版），尚無結果。
- 把驗證影像縮小（`scripts/pipeline/eval_scaled.py`）能在本地重現這個失敗：基準模型 hotspot recall ×0.5 → 0.48、×0.35 → 0.04；加尺度增強（`--scale 0.65`）後 ×0.5 → 0.99、×0.35 → 0.11。
- 訓練集的缺陷位置高度集中（90% 的 EO crack 在陣列最右 20%），位置捷徑會讓驗證分數灌水。
- EO crack 與 IR hotspot 常在同一片實體面板（用面板排列配對，70% 對應成功，隨機 12%）；`scripts/pipeline/hotspot_from_crack.py` 用 EO crack 推 IR hotspot，**尚未上傳驗證**。
- 文字：Qwen3-VL 自由作文比單一固定句差（離線 proxy 與排行榜都是：#8 0.6656 對 #7 0.6931）；`F1_TEXT` 前 6 份都是 0.0，第 7 份起才有分數，原因未知（文字內容沒變）。

## 結構

```
pvdefect/                 套件：datasets（labelme, near_dup）、inference（polygon, postprocess, submission,
                          yolo_predict, panel_match）、evaluation（proxy_metric）、preprocessing（build_rois）、
                          models/vlm（client, rootcause=CLIP 檢索）
scripts/pipeline/         主流程：make_splits(_strict) → to_yolo → train_yolo → eval_yolo / eval_scaled →
                          predict_test → hotspot_from_crack → finalize_submission；偽彩色：ir_false_colour_to_gray；DINOv3：dino_seg, dino_panel_probe, dino_panel_test
scripts/analysis/         eda, collect_results（實驗登錄表）, crack_to_hotspot_val
scripts/text/             根因文字：text_baseline（固定句）, text_taxonomy, text_knn_choice, make_text_choice
scripts/tools/            memwatch.sh（訓練時保護主機記憶體）, hf_download.py
configs/ deploy/          vllm 的 docker-compose（Qwen3-VL，雙卡）
tests/                    單元測試（27 個）
outputs/experiments/      實驗登錄表（results.csv / .md）與提交分數（submissions.json）
docs/                     方法報告、進度頁
```

## 重現

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
# torch / ultralytics 見 requirements-train.txt（ultralytics 會裝到非 headless 的 opencv，需改回 headless）
python scripts/pipeline/make_splits.py                                    # 分組 5-fold（近重複叢集）
python scripts/pipeline/to_yolo.py --modality IR --fold 1                 # YOLO-seg 資料集（--all-train 用全部資料）
OMP_NUM_THREADS=3 python scripts/pipeline/train_yolo.py --modality IR --fold 1 --scale 0.65 --epochs 40 --device 0
python scripts/pipeline/eval_scaled.py --weights <best.pt> --modality IR --out-json outputs/experiments/scaled/<run>.json
python scripts/analysis/collect_results.py                                # 比較表
python scripts/pipeline/predict_test.py --eo-weights <..> --ir-weights <..> --out <detections.json>
python scripts/pipeline/finalize_submission.py --src <detections.json> --out <final.json>   # 官方格式 + 官方 --check
```

## 注意事項

- 共用機器：CPU 超載時 sklearn 預設執行緒會慢 15 倍以上，請設 `OMP_NUM_THREADS=3`；訓練前看 `nvidia-smi`，並用 `scripts/tools/memwatch.sh` 保護記憶體。
- 每天最多上傳 3 次；**最終名次看最後一次有效提交**，最後務必重新上傳最好的版本。
- 離線指標會被「記住場景」的模型灌水（YOLO 驗證 1.00、CNN AUC 0.999 都是例子）；請以尺度偏移驗證與排行榜為準。
- 用「與 EO crack 的共現率」估 hotspot precision 是錯的（預估 0.3、實際 0.0135），不要再用。
