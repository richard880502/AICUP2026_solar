# 方法報告：第 20 份提交（目前最佳，F1_TIoU 0.67244）

提交檔：`outputs/submissions/uploaded/final_official_IR_f1_640_shuffle_flipud_c0.1.json`。EO、crack、文字與 #19 完全相同；**IR 換成新訓練的模型 `IR_f1_640_shuffle_flipud`**。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #19（A，conf 0.10） | **#20（交換＋翻轉，conf 0.10）** |
|---|---|---|
| F1_TIoU | 0.67134 | **0.67244** |
| crack | 0.90360 | 0.90360 |
| hotspot | 0.21904 | **0.22145** |
| panel | 0.89136 | **0.89226** |
| F1_TEXT | 0.69311 | 0.69311 |
| IR hotspot 數 | 949 | 1124（與 #19 重疊僅 332 個） |

## 為什麼這樣做（10-11 目視診斷，見 `docs/EXPERIMENT_LOG.md`）

- 訓練集 181 張密集場景的 hotspot 全是**同一片實體面板**，固定在陣列最下排（垂直位置 0.97–1.00）；近拍圖也多是同幾片面板重複。訓練裡不同的 hotspot 只有個位數到十幾片。
- A 學到「最下排 = hotspot」：test 密集場景常一張標 7–16 片底排面板；把 test 圖上下翻轉後，A 原本的 hotspot 只有 28% 仍被標出。
- A 訓練時 `flipud: 0.0`，從沒看過 hotspot 出現在上方。

## 方法

1. **面板自由交換**（`scripts/pipeline/make_panel_shuffle.py`）：面板框很準，所以把面板當積木。對 fold-1 訓練集中面板數 ≥ 8 的圖，在**同一張圖內**把所有面板的內容依長寬比分組隨機互換（透視變換貼上，不改亮度），標註跟著內容走。
   - 318 張有 hotspot 的圖各做 3 份、318 張無 hotspot 的圖各做 1 份，共 1272 張；JPEG 92 重新壓縮。
   - 每片面板都被貼過，接縫不帶標籤資訊。
   - 交換後 hotspot 垂直位置 p10/50/90 = 0.01／0.31／0.98（原本全在底部）。
2. **訓練**（`scripts/pipeline/train_yolo.py --dataset IR_fold1_shuffle --flipud 0.5`）：其餘完全同 A——YOLO11s-seg、640、scale 0.65、translate 0.1、40 epochs、AdamW（auto）、batch 8；訓練集 = 原本 813 張 + 1272 張交換圖。
3. **推論**：灰階還原後的 test IR，panel conf 0.5、hotspot conf 0.1、多邊形 NMS、simplify 0.02（同 #19）。

## test 端無標註檢查【量測】（`scripts/analysis/flip_model_check.py`）

| 模型 | hotspot | 偽彩色／灰階 | 密集場景垂直位置 p25/50/75 | 翻轉保留率 |
|---|---|---|---|---|
| A（#19） | 949 | 628／321 | 0.51／0.83／0.99 | 28% |
| **交換＋翻轉（#20）** | 1124 | 990／134 | 0.19／0.50／0.72 | **62%** |

- 位置捷徑基本消失【量測】。
- 新偏差：偽彩色圖每張約 5 個、灰階圖每張 0.27 個（A 為 3.1／0.65）。排行榜仍進步，代表偽彩色圖上的新預測至少不比 A 的底排猜測差【推測】。
- 與 #19 只重疊 30%：兩個模型抓的是大致不同的面板，聯集可能還有空間【推測】。

## 同輪沒有贏的（未上傳或待上傳）

只翻轉（450 個，保留率 44%）、跨圖移植 v2＋翻轉（1483 個，偽彩色爆量）、yolo11x（662 個，仍偏底排，保留率 37%）。

## 重現

```bash
python scripts/pipeline/make_panel_shuffle.py --fold 1 --copies 3
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --dataset IR_fold1_shuffle --imgsz 640 --epochs 40 --batch 8 --scale 0.65 --translate 0.1 --flipud 0.5 --cache ram --name IR_f1_640_shuffle_flipud
python scripts/analysis/flip_model_check.py --models IR_f1_640_shuffle_flipud   # 產生候選並跑官方檢查
```
模型權重、資料與提交檔不在 repo。
