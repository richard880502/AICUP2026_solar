# 方法報告：第 21 份提交（定位最佳，F1_TIoU 0.70140；F1_TEXT 0）

提交檔：`outputs/submissions/uploaded/final_official_IR_f1_640_transplantv2_flipud_c0.1.json`。EO、crack、文字句子與 #19／#20 相同；IR 換成 `IR_f1_640_transplantv2_flipud`。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #20（同圖交換） | **#21（跨圖移植 v2）** |
|---|---|---|
| F1_TIoU | 0.67244 | **0.70140** |
| hotspot | 0.22145 | **0.30663**（+0.085） |
| panel | 0.89226 | **0.89398** |
| crack | 0.90360 | 0.90360 |
| F1_TEXT | 0.69311 | **0.0** |
| 總分（0.7×TIoU + 0.3×TEXT，我們的換算） | 0.6786 | 0.4910 |
| IR hotspot 數 | 1124 | 1483（偽彩色 1389／灰階 94） |

- 定位是全部提交中最好的；若文字分數恢復成 0.69311，總分約 0.699【推測】。
- 文字歸零原因不明：reason 句子與 #19／#20 完全相同，產生方式（`flip_model_check.py`）也與 #20 相同。歷來 F1_TEXT 為 0 的有 #1–#6、#12、#15、#21，與異常數無關（#9 為 338 有分、#15 為 342 無分、#21 為 1539 無分）。

## 方法

1. **跨圖移植 v2**（`scripts/pipeline/make_transplant.py --fold 1 --n-insert 400 --n-remove 200 --decoys 3 --jpeg 92 --min-panels 8 --suffix _v2 --seed 1`）
   - insert：從 fold-1 訓練集的 330 個 hotspot 面板中隨機取一片，透視變換貼到另一張（無 hotspot、面板數 ≥ 8）圖的隨機正常面板上，亮度中位數對齊目標位置，只保留相對明暗；標註改為 hotspot。
   - remove：把有 hotspot 的圖中那片 hotspot 換成別張圖的正常面板，標註改為 solar_panel。
   - decoys：每張合成圖另做 3 次「正常面板貼到正常面板」，讓貼上接縫不帶標籤資訊。
   - JPEG 92 重新壓縮；訓練集 = 813 張原圖 + 600 張合成圖。
2. **訓練**：`train_yolo.py --dataset IR_fold1_transplant_v2 --flipud 0.5`，其餘同 A（YOLO11s-seg、640、scale 0.65、translate 0.1、40 epochs）。
3. **推論**：同 #20（panel conf 0.5、hotspot conf 0.1）。

## test 端無標註檢查【量測】

| 模型 | hotspot | 偽彩色／灰階 | 垂直位置 p25/50/75 | 翻轉保留率 |
|---|---|---|---|---|
| A（#19） | 949 | 628／321 | 0.51／0.83／0.99 | 28% |
| 同圖交換（#20） | 1124 | 990／134 | 0.19／0.50／0.72 | 62% |
| **跨圖移植 v2（#21）** | 1483 | 1389／94 | 0.17／0.50／0.74 | 64% |

- 事前我判斷「偽彩色爆量」不可信，排行榜推翻了這點：偽彩色圖上的大量新預測大多是對的【量測推論】。
- 和同圖交換相比，跨圖移植帶入**其他場景的 hotspot 外觀**，讓每張圖看到的 hotspot 種類更多；這可能是 hotspot +0.085 的主因【推測】。

## 重現

```bash
python scripts/pipeline/make_transplant.py --fold 1 --n-insert 400 --n-remove 200 --decoys 3 --jpeg 92 --min-panels 8 --suffix _v2 --seed 1
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --dataset IR_fold1_transplant_v2 --imgsz 640 --epochs 40 --batch 8 --scale 0.65 --translate 0.1 --flipud 0.5 --cache ram --name IR_f1_640_transplantv2_flipud
python scripts/analysis/flip_model_check.py --models IR_f1_640_transplantv2_flipud
```
