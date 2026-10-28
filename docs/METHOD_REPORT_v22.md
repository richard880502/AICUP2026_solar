# 方法報告：第 22 份提交（目前最佳，F1_TIoU 0.70742，F1_TEXT 0.69311）

提交檔：`outputs/submissions/uploaded/final_official_IR_f1_640_transplantv3big_flipud_c0.1.json`。EO、crack、文字句子與 #19–#21 相同；IR 為 `IR_f1_640_transplantv3big_flipud`。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #20（同圖交換） | #21（移植 v2） | **#22（移植 v3big）** |
|---|---|---|---|
| F1_TIoU | 0.67244 | 0.70140 | **0.70742** |
| hotspot | 0.22145 | 0.30663 | **0.32461** |
| panel | 0.89226 | 0.89398 | **0.89406** |
| crack | 0.90360 | 0.90360 | 0.90360 |
| F1_TEXT | 0.69311 | 0.0 | 0.69311 |
| 總分（0.7×TIoU + 0.3×TEXT，我們的換算） | 0.6786 | 0.4910 | **0.7031** |
| IR hotspot 數 | 1124 | 1483 | 1433（偽彩色 1355／灰階 78） |

- #22 與 #21 同設定，只差合成量（與種子）：hotspot **+0.018**、定位 +0.006【量測】。
- #21 當時 F1_TEXT 為 0；其後 #22 的文字句子與之相同卻拿到 0.69311，文字歸零很可能是評分系統暫時的問題（使用者的判斷），原因未確認【推測】。

## 方法

1. **跨圖移植 v3big**（`scripts/pipeline/make_transplant.py --fold 1 --n-insert 1000 --n-remove 300 --decoys 3 --jpeg 92 --min-panels 8 --suffix _v3big --seed 3`）：從 fold-1 訓練集（813 張）的 330 個 hotspot 面板中取一片，透視變換貼到別張圖的隨機正常面板上（亮度中位數對齊目標，只保留相對明暗），並把原 hotspot 換成正常面板（移除）；每張合成圖另加 3 個「正常貼到正常」誘餌；JPEG 92。合成共 1300 張，訓練集 = 813 + 1300 = 2113 張。
2. **訓練**：`train_yolo.py --dataset IR_fold1_transplant_v3big --flipud 0.5`，其餘同 A（YOLO11s-seg、640、scale 0.65、translate 0.1、40 epochs、AdamW auto、batch 8）。
3. **推論**：灰階還原後 test IR，panel conf 0.5、hotspot conf 0.1、多邊形 NMS。

## test 端無標註檢查【量測】

| 模型 | hotspot | 偽彩色／灰階 | 垂直位置 p25/50/75 | 翻轉保留率 |
|---|---|---|---|---|
| A（#19） | 949 | 628／321 | 0.51／0.83／0.99 | 28% |
| #21 | 1483 | 1389／94 | 0.17／0.50／0.74 | 64% |
| **#22（v3big）** | 1433 | 1355／78 | 0.17／0.50／0.83 | 61% |
| v3all（全部資料，未上傳） | 599 | 546／53 | 0.23／0.50／0.82 | 53% |

- 兩者整體行為相近；差異在少數面板：#22 抓到 test_595、test_432 左上角的白色亮帶面板（0.90、0.80），為先前所有模型漏掉的那片【量測，目視】。
- 灰階圖仍是弱點（78 個）；#22 在 595/432/667 三張同場景圖的下方陣列最右端也各標了一片，是否為新位置偏誤未知【推測】。

## 重現

```bash
python scripts/pipeline/make_transplant.py --fold 1 --n-insert 1000 --n-remove 300 --decoys 3 --jpeg 92 --min-panels 8 --suffix _v3big --seed 3
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --dataset IR_fold1_transplant_v3big --imgsz 640 --epochs 40 --batch 8 --scale 0.65 --translate 0.1 --flipud 0.5 --cache ram --name IR_f1_640_transplantv3big_flipud
python scripts/analysis/flip_model_check.py --models IR_f1_640_transplantv3big_flipud
```
模型權重、資料與提交檔不在 repo。
