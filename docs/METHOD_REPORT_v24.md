# 方法報告：第 24 份提交（目前最佳，F1_TIoU 0.70909，hotspot 0.33177）

提交檔：`outputs/submissions/uploaded/final_official_IR_f1_640_transplantv5area_flipud_c0.1.json`。EO、crack、文字句子與 #19–#23 完全相同；IR 為 `IR_f1_640_transplantv5area_flipud`。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #22（v3big） | #23（v4 完整） | **#24（v5）** |
|---|---|---|---|
| F1_TIoU | 0.70742 | 0.69019 | **0.70909** |
| hotspot | 0.32461 | 0.27628 | **0.33177** |
| panel | 0.89406 | 0.89067 | 0.89189 |
| crack | 0.90360 | 0.90360 | 0.90360 |
| F1_TEXT | 0.69311 | 0.69311 | 0.69311 |
| 總分（0.7×TIoU + 0.3×TEXT，我們的換算） | 0.7031 | — | **0.7043** |
| IR hotspot 數 | 1433 | 3301 | 1550（偽彩色 1477／灰階 73） |

- 相對 #22：hotspot +0.0072、panel −0.0022、F1_TIoU +0.0017【量測】。
- 相對 v4（#23）：同樣的資料概念加上 Area-preserving 後，預測數 3301 → 1550，hotspot +0.0555【量測】；翻轉保留率仍高（65%）。

## 方法

v5 = v4 的概念 + Issue #1 的 Area-preserving Transplant（`scripts/pipeline/make_transplant.py`）。與 #22 同時改了 4 件事，**無法把增益歸給單一因素**【推測】：

1. **全部 1046 張訓練圖**（含先前留作驗證的 fold 1，其中有 114 個 hotspot、92 個整片偏熱型）。
2. **平衡素材**：`--balanced --mix 0.4 0.3 0.3`（point／spread／area；桶 = 場景分組，密集場景整體算一個桶；先抽類型、再抽桶、再抽素材）。
3. **亮度抖動**：`--gain-jitter 0.15`。
4. **Area-preserving**：`--area-preserve --area-max-delta 40 --area-gain-jitter 0.1`。Area 型來源 hotspot 不再與目標面板中位亮度對齊，而是保留它高出「來源影像最近 8 片正常面板」的穩健中位亮度（clip 到 [0, 40]，不重現負偏移；鄰居不足時回退）。500 個 insert 中 point 201、spread 154、**area 145（全部已位移，無回退）**；位移 p10/50/90/max = 4.4/9.1/35.1/42.3 灰階；位移後飽和（≥250）像素比例平均 0.099、最大 0.571。
- 合成資料：插入 500、移除 250、每張誘餌 3、JPEG 92、`--seed 2`；訓練集 = 1046 + 750 = 1796 張。
- 訓練：`train_yolo.py --dataset IR_fold1_transplant_v5area --flipud 0.5`，其餘同 A（YOLO11s-seg、640、scale 0.65、translate 0.1、40 epochs、AdamW auto、batch 8、seed 0）。
- 推論：panel conf 0.5、hotspot conf 0.1、多邊形 NMS（同 #22）。
- 程式驗證：關閉 `--area-preserve` 時重現 v22 的 1300 張合成圖位元組完全相同；`tests/test_make_transplant_area.py` 6 項通過。

## test 端無標註檢查【量測】

| 模型 | hotspot | 偽彩色／灰階 | 垂直位置 p25/50/75 | 翻轉保留率 |
|---|---|---|---|---|
| #22（v3big） | 1433 | 1355／78 | 0.17／0.50／0.83 | 61% |
| v4（#23） | 3301 | 3102／199 | 0.17／0.49／0.74 | 76% |
| A1（只加 area-preserve，fold 1，未上傳） | 1095 | 1023／72 | 0.26／0.56／0.83 | 53% |
| **v5（#24）** | 1550 | 1477／73 | 0.15／0.42／0.73 | 65% |

目視（10 張固定 test 圖）：v5 在灰階亮帶面板（test_595/432/667）給 0.88–0.97 高信心，且不再標 #22 在下方陣列最右端的可疑面板；偽彩色圖不再像 v4 爆量。

## 重現

```bash
python scripts/pipeline/make_transplant.py --fold 1 --all-train --n-insert 500 --n-remove 250 --decoys 3 --jpeg 92 --min-panels 8 --seed 2 --balanced --mix 0.4 0.3 0.3 --gain-jitter 0.15 --area-preserve --area-max-delta 40 --area-gain-jitter 0.1 --suffix _v5area
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --dataset IR_fold1_transplant_v5area --imgsz 640 --epochs 40 --batch 8 --scale 0.65 --translate 0.1 --flipud 0.5 --cache ram --seed 0 --name IR_f1_640_transplantv5area_flipud
python scripts/analysis/flip_model_check.py --models IR_f1_640_transplantv5area_flipud
```
模型權重、資料與提交檔不在 repo。
