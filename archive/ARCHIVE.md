# archive/ — 不再使用的程式碼（保留以便還原與重現結論）

2026-10-06 整理時搬進來。專案沒有 git，所以程式碼只搬不刪；確定不需要時可整個資料夾刪除。
搬進來的原因有兩種：**沒有任何程式匯入**，或**實驗已完成、結論已記錄**（腳本留著是為了能重現那個結論）。
要還原：把檔案搬回原路徑（`scripts/` 底下請放進對應子資料夾）。注意 `pvdefect/inference/hotspot_clf.py` 是下面熱度分類器腳本共同的依賴。

## scripts/（已完成的實驗）

| 腳本 | 做了什麼 | 記錄下來的結論 |
|---|---|---|
| `hotspot_panel_clf.py` | 用「面板相對同圖其他面板的熱度」特徵（梯度提升）判斷 hotspot，嚴格場景分組評估 | 離線 AUC 0.885、F1 約 0.59–0.63；加位置特徵 AUC 升到 0.951（位置捷徑） |
| `hotspot_clf_apply.py`、`hotspot_thr_sweep.py`、`hotspot_emit.py` | 把上面的分類器套到 test，用「與 EO crack 場景共現率」掃閾值，產生第 5 份提交 | **失敗**：上傳後 TIoU_hotspot 0.0135（第 4 份 0.0354）。共現率不能當 precision 估計 |
| `hotspot_curve_synth.py` | 學習曲線＋簡單合成熱區（整片加熱） | 場景 50% 起持平；合成熱區使 F1 0.663→0.504（有害） |
| `hotspot_cnn.py` | ResNet18 吃面板裁切圖（GPU） | 離線 AUC 0.999、F1 0.907，但疑似記住同地點的面板，不採信 |
| `test_agreement.py` | 無標籤診斷：test 上 EO crack 與 IR hotspot 是否同場景 | 兩者互不相關（≤ 隨機），與信心門檻無關 |
| `match_panels_feasibility.py` | EO↔IR 面板配對可行性（用標註多邊形） | crack→hotspot 面板對應 83/119 = 70%（隨機 12%）；邏輯已併入 `pvdefect/inference/panel_match.py` |

## pvdefect/（沒有任何腳本匯入的模組）

| 檔案 | 原因 |
|---|---|
| `datasets/splits.py`、`datasets/thermal.py` | 被 `make_splits*.py`、`near_dup.py` 取代；只剩測試引用 |
| `inference/merge.py` | 被 `postprocess.polygon_nms` 取代 |
| `preprocessing/tile_images.py`、`preprocessing/align_rgb_thermal.py` | tiling 與對齊診斷從未用在流程中（實驗顯示提高解析度沒有幫助；EO/IR 不對齊） |
| `evaluation/official_metric.py` | 官方評分程式（evaluation kit）始終沒有取得，這只是一個 `NotImplementedError` 佔位 |
| `inference/hotspot_clf.py` | 只有上面的熱度分類器腳本使用 |

## tests/ 與 artifacts/

- `tests/`：上述被封存模組的測試（`test_merge`、`test_thermal_splits_align`、`test_tiling`）。
- `artifacts/`：`hotspot_clf.joblib`（訓練好的分類器）、`hotspot_oof.npz`、`hotspot_test_scores.json`（掃閾值用的 test 分數）。
