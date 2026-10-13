# 方法報告：第 25 份提交（目前最佳，F1_TIoU 0.71485，hotspot 0.34915）

提交檔：`outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json`。EO、crack、文字句子與 #19–#24 完全相同；IR 為 `IR_f1_640_transplantv6a_flipud`。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #22（v3big） | #24（v5） | **#25（v6a）** |
|---|---|---|---|
| F1_TIoU | 0.70742 | 0.70909 | **0.71485** |
| hotspot | 0.32461 | 0.33177 | **0.34915** |
| panel | 0.89406 | 0.89189 | 0.89178 |
| crack | 0.90360 | 0.90360 | 0.90360 |
| F1_TEXT | 0.69311 | 0.69311 | 0.69311 |
| 總分（0.7×TIoU + 0.3×TEXT，我們的換算） | 0.7031 | 0.7043 | **0.7083** |
| IR hotspot 數 | 1433 | 1550（偽彩色 1477／灰階 73） | 1702（偽彩色 1581／灰階 121） |

- 相對 #24：hotspot +0.0174、F1_TIoU +0.0058；panel −0.0001（持平）【量測】。
- 與 #24 的唯一差別是**合成圖數量加倍**（750 → 1500，其餘配方與種子相同），所以這是「合成量有用」的最乾淨證據【量測】；但是單次訓練、單一種子，未量測種子間的變異，且 hotspot 預測數同時由 1550 增為 1702，同一模型預測越多分數本來就會上升【推測】，增益有多少來自後者未拆開。

## 方法

v6a = v5（v4 概念 + Area-preserving）的合成量加倍（`scripts/pipeline/make_transplant.py`）：

- 合成資料：插入 **1000**、移除 **500**、每張誘餌 3、JPEG 92、`--seed 2`；`--all-train --balanced --mix 0.4 0.3 0.3 --gain-jitter 0.15 --area-preserve --area-max-delta 40 --area-gain-jitter 0.1 --min-panels 8`。訓練集 = 1046 + 1500 = 2546 張。
- 1000 個 insert 的來源類型：point 401、spread 309、**area 290（全部已位移，無回退）**；位移 p10/50/90/max = 4.5/9.8/37.2/43.9 灰階；位移後飽和（≥250）像素比例平均 0.118、最大 0.614。
- 訓練：`train_yolo.py --dataset IR_fold1_transplant_v6a --flipud 0.5`，其餘同 A（YOLO11s-seg、640、scale 0.65、translate 0.1、40 epochs、AdamW auto、batch 8、seed 0）。
- 推論：panel conf 0.5、hotspot conf 0.1、多邊形 NMS（同 #22）。

## 合成量與 hotspot 分數【量測】

| 提交 | 合成圖數 | 其他差異 | hotspot |
|---|---|---|---|
| #21 v2 | 600 | fold 1、無平衡 | 0.3066 |
| #22 v3big | 1300 | fold 1、無平衡 | 0.3246 |
| #24 v5 | 750 | 全部資料、平衡、area-preserve | 0.3318 |
| **#25 v6a** | **1500** | 同 v5 | **0.3492** |

在同一配方內（v5 → v6a）合成量加倍、分數 +0.017；趨勢與 v2 → v3big（+0.018）一致。尚未飽和；v6b（3000 張）驗證是否持續。

## test 端無標註檢查【量測】

| 模型 | hotspot | 偽彩色／灰階 | 有 hotspot 的圖 | 垂直位置 p25/50/75 | 翻轉保留率 |
|---|---|---|---|---|---|
| v5（#24） | 1550 | 1477／73 | 253 | 0.15／0.42／0.73 | 64.5% |
| **v6a（#25）** | 1702 | 1581／121 | 283 | 0.32／0.65／0.84 | 62.6% |

目視（10 張固定 test 圖，`compare_v6a_*.jpg`）：偽彩色圖上 v6a 的框明顯變多（test_293 15 個，v22 8、v5 6），其中有整欄連框與偏冷面板被標，看起來像誤報；灰階圖幾乎不變。**這些目視印象與實際分數方向相反（分數上升），可見目視判斷不可靠**，仍以排行榜為準。

## 重現

```bash
python scripts/pipeline/make_transplant.py --fold 1 --all-train --n-insert 1000 --n-remove 500 --decoys 3 --jpeg 92 --min-panels 8 --seed 2 --balanced --mix 0.4 0.3 0.3 --gain-jitter 0.15 --area-preserve --area-max-delta 40 --area-gain-jitter 0.1 --suffix _v6a
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --dataset IR_fold1_transplant_v6a --imgsz 640 --epochs 40 --batch 8 --scale 0.65 --translate 0.1 --flipud 0.5 --cache ram --seed 0 --name IR_f1_640_transplantv6a_flipud
python scripts/analysis/flip_model_check.py --models IR_f1_640_transplantv6a_flipud
```
模型權重、資料與提交檔不在 repo。
