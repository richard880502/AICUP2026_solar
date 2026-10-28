# 方法報告：第 18 份提交（目前最佳，F1_TIoU 0.67097）

與第 11 份（`docs/METHOD_REPORT_v11.md`；完整流程見 `docs/METHOD_REPORT_v7.md`）**只差一個設定：IR hotspot 的信心門檻 0.25 → 0.15**。
提交檔：`outputs/submissions/uploaded/final_official_A_gray_c0.15.json`。標記：**【量測】** = 排行榜或實測；**【推測】** = 未驗證。

## 成績【量測】

| | #11（門檻 0.25） | **#18（門檻 0.15）** |
|---|---|---|
| F1_TIoU | 0.66948 | **0.67097** |
| crack | 0.90360 | 0.90360 |
| hotspot | 0.21348 | **0.21794** |
| panel | 0.89136 | 0.89136 |
| F1_TEXT | 0.69311 | 0.69311 |
| IR hotspot 數 | 856 | 917（#11 的 856 個全保留，多 61 個） |

其他三項完全相同，進步 100% 來自 hotspot 門檻【量測】。

## 流程（與 #11 相同）

1. EO：YOLO11s-seg（imgsz 960，`yolo11s_EO_f1_960`），panel + crack，conf 0.5，多邊形 NMS。
2. IR：test 的 200 張 INFERNO 偽彩色圖先以最近鄰色盤反查還原成灰階（`scripts/pipeline/ir_false_colour_to_gray.py`，輸出 `data/processed/test_ir_gray`）；IR 模型 A（YOLO11s-seg 640，scale 0.65，fold-1 train 813 張，40 epochs，`IR_f1_640_scale065`）；panel conf 0.5、**hotspot conf 0.15**，多邊形 NMS。
3. 文字：每類一句固定句（`data/processed/reason_baseline.json`）。
4. `scripts/pipeline/finalize_submission.py` 轉成官方格式並以官方 `make_submission.py --check` 驗證。

## 同一個 A 模型：hotspot 數量與排行榜分數【量測】

| 門檻 | hotspot 數 | 排行榜 hotspot |
|---|---|---|
| 0.5（#7） | 568 | 0.1903 |
| 0.25（#11） | 856 | 0.2135 |
| **0.15（#18）** | **917** | **0.2179** |
| 0.10 | 949 | 未上傳（候選 `final_official_A_gray_c0.1.json`） |
| 0.05 | 1017 | 未上傳（候選 `final_official_A_gray_c0.05.json`） |

- 每多一批低信心偵測，分數仍在上升，但增幅變小：0.5→0.25 多 288 個 +0.023；0.25→0.15 多 61 個 +0.0045【量測】。
- 0.1（多 32 個）可能還有小幅進步，也可能開始退步【推測】。
- 這個規律代表 recall 仍是 hotspot 的主要限制；10-10 刪減預測的嘗試（#16、#17）都退步，與此一致【量測】。

## 這一輪沒有贏的方法（見 `docs/EXPERIMENT_LOG.md`）

#12–#17：全彩色模型、EfficientNet、改良反推、set-wise DINOv3（0.034）、比率對齊（0.131）、EO crack 跨模態（0.124）。

## 重現

```bash
python scripts/pipeline/ir_false_colour_to_gray.py --out-root data/processed/test_ir_gray
python scripts/pipeline/predict_test.py --test-root data/processed/test_ir_gray --ir-weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt --hotspot-conf 0.15 --out <det_ir.json>
# EO 部分與 #7 相同（yolo11s_EO_f1_960，conf 0.5）；合併後
python scripts/pipeline/finalize_submission.py --src <merged.json> --out <final.json>
```
模型權重與提交檔不在 repo（比賽規定與 .gitignore）。
