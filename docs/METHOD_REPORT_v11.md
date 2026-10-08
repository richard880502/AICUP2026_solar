# 方法報告：第 11 份提交（目前最佳，F1_TIoU 0.66948）

與第 7 份（`docs/METHOD_REPORT_v7.md`，流程、偽彩色還原、模型設定全部沿用）**只差一個設定：IR hotspot 的信心門檻 0.5 → 0.25**。
提交檔：`outputs/submissions/uploaded/final_official_A_gray_c0.25.json`。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #7（門檻 0.5） | **#11（門檻 0.25）** |
|---|---|---|
| F1_TIoU | 0.66176 | **0.66948** |
| crack | 0.90360 | 0.90360 |
| hotspot | 0.19031 | **0.21348** |
| panel | 0.89136 | 0.89136 |
| F1_TEXT | 0.69311 | 0.69311 |
| IR hotspot 數 | 568（259 張） | 856（303 張） |

其他三項完全相同，所以進步 100% 來自 hotspot 門檻【量測】。

## hotspot 預測數量與排行榜分數（所有已上傳版本）

| 提交 | hotspot 數 | hotspot 分數 | 說明 |
|---|---|---|---|
| #1 / #4 | 95 / 92 | 0.0351 / 0.0354 | 偽彩色影像沒有還原，該 200 張一個 hotspot 都沒有 |
| #5 | 80 | 0.0135 | 熱度分類器（偽彩色未還原） |
| #6 | 94 | 0.0067 | DINOv3 面板分類器（偽彩色未還原） |
| #9 | 267 | 0.0772 | 面板 ROI 分類器（來源不同，不能只比數量） |
| #7 | 568 | 0.1903 | A 模型，門檻 0.5，灰階還原 |
| **#11** | **856** | **0.2135** | A 模型，門檻 0.25 |

- 同一個模型、同樣的影像，只降門檻就讓分數升 0.023【量測】：目前 recall 仍是主要限制，多抓 288 個帶來的對的比錯的多。
- 還不知道轉折點在哪（門檻 0.15、0.1 可能繼續進步，也可能開始因 precision 下降而退步）【推測】。

## 本輪也確認的負面結果【量測】

| 嘗試（提交） | 結果 |
|---|---|
| EO 強增強重訓：全資料、`scale=0.65`、`translate=0.3`、`copy_paste=0.3`（#9、#10） | crack 0.9036 → 0.8441，**不要用**；EO 沿用第 7 份模型 |
| 面板 ROI 分類器（DINOv3-B + 校正裁切 + 相對熱度通道）作 hotspot（#9） | 離線嚴格分組 AUC 0.999，上傳 hotspot 僅 0.0772；離線再次高估 |
| YOLO26s 同 A 設定（尚未上傳）| 離線預測 hotspot 只有 119–227 個、crack 23 個，預期較差 |

## F1_TEXT 的觀察【推測】

#7、#9、#10、#11 的 F1_TEXT 都是 0.69311（小數第 5 位相同），但 crack 數量（56／71）與 hotspot 數量（568／267／856）差異很大。**文字分數看起來不隨定位預測變動，只取決於每類使用的句子**（改用 VLM 自由作文的 #8 為 0.6656）。若成立，文字可以獨立於定位優化。

## 重現

```bash
python scripts/pipeline/ir_false_colour_to_gray.py --out-root data/processed/test_ir_gray
python scripts/pipeline/predict_test.py --test-root data/processed/test_ir_gray --ir-weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt --hotspot-conf 0.25 --out <det_ir.json>
# EO 部分與 #7 相同（yolo11s_EO_f1_960，conf 0.5）；合併後
python scripts/pipeline/finalize_submission.py --src <merged.json> --out <final.json>
```
