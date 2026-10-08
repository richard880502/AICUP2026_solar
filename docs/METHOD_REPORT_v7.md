# 方法報告：第 7 份提交（F1_TIoU 0.6618、F1_TEXT 0.6931）

撰寫對象：隊內成員與日後的比賽報告（比賽要求外部資料、預訓練模型、軟體套件須完整說明）。
標記：**【量測】** = 有數據或排行榜結果支持；**【推測】** = 沒有驗證的判斷。
提交檔：`outputs/submissions/uploaded/final_official_IR_A_gray.json`（第 8 份只是把 hotspot 文字換成 VLM 自由作文，分數較差，不採用）。

## 1. 成績

| 提交 | F1_TIoU | crack | hotspot | panel | F1_TEXT |
|---|---|---|---|---|---|
| #4（前一個最佳） | 0.5338 | 0.9036 | 0.0354 | 0.6624 | 0.0 |
| #6 | 0.5412 | 0.9036 | 0.0067 | 0.7133 | 0.0 |
| **#7** | **0.6618** | 0.9036 | **0.1903** | **0.8914** | **0.6931** |

F1_TIoU 為三類分數的簡單平均（(0.9036 + 0.1903 + 0.8914) / 3 = 0.6618，已核對）【量測】。

## 2. 流程

```
EO 1920×1080 ─────────────────────────► YOLO11s-seg（EO，輸入 960）→ solar_panel、crack
IR 640×512 ─ 偽彩色？─ 是 → 灰階還原 ─► YOLO11s-seg（IR，輸入 640）→ solar_panel、hotspot
                  └─ 否 ───────────────┘
                            │
              信心門檻 0.5 → 同類別多邊形 NMS → 輪廓簡化（approxPolyDP 2%，≤100 頂點）
                            │
              根因文字：每類一句固定句 → 官方格式（缺陷多邊形取代面板多邊形）→ 官方 --check
```

EO 與 IR 只有場景層級配對、沒有像素對齊，所以兩個模型各自獨立預測【量測】。

## 3. 關鍵：偽彩色還原（panel +0.178、hotspot 0.007–0.035 → 0.19）

- **發現**：test 的 IR 有 200 / 696（28.7%）是 INFERNO 偽彩色，訓練集 0 / 1046【量測】。偵測方法：影像中三個通道差異大的像素比例 > 10%。
- **影響**：YOLO 在這 200 張上沒有出任何 hotspot，面板畫成約 40 個細長碎片（實際約 110 片）；這 200 張含 IR 全部面板的約 59%【量測】。
- **做法**（`scripts/pipeline/ir_false_colour_to_gray.py`）：把每個像素對到最接近的 INFERNO 色（`cv2.COLORMAP_INFERNO` 的 256 色查表，KD-tree 最近鄰），取該色的索引作為灰階值；黑底維持 0。色盤是在 12 張樣本上比對 OpenCV 全部色盤，INFERNO 平均距離 24.7，第二名 HOT 46.8【量測】。
- **效果歸因**：第 6 → 7 份只差這一步，panel 0.7133 → 0.8914【量測】。hotspot 0.0354 → 0.1903 同時還換了模型（見 4），所以 hotspot 的提升**不能單獨歸因於還原**【推測：大部分來自還原，因為 568 個 hotspot 中 400 個在偽彩色影像上，而還原前這些圖一個都沒有】。
- **還原後的 IR 預測平均**：偽彩色影像每張 81 片面板、灰階影像每張 23 片。

## 4. 模型與訓練

| | EO | IR |
|---|---|---|
| 模型 | YOLO11s-seg（Ultralytics 8.4.172），COCO 預訓練 `yolo11s-seg.pt` 初始化 | 同左 |
| 輸入 | 960 | 640 |
| epochs | 30（`best.pt` 取第 29 個） | 40（`best.pt` 取第 36 個） |
| 尺度增強 `scale` | 0.5（預設） | **0.65**（尺度範圍 0.35–1.65 倍） |
| 訓練資料 | fold 1 以外 813 張（近重複分組 5-fold） | 同左 |
| 其他增強 | `fliplr=0.5`、`degrees=5`、`mosaic=1.0`、`flipud=0` | 同左 |
| 備註 | 第 1 份起沒有重訓，所以 crack 一直是 0.9036 | 尺度增強原本針對「test 面板約為訓練的 0.54 倍」；**此說法已更正：灰階還原後 test 面板與訓練大小相當（45 對 39 px），見 `docs/TRAINING_DIAGNOSIS.md`** |

- **尺度增強的依據**：縮小驗證（驗證影像縮小 ×0.7/0.5/0.35 貼在黑底）能重現 hotspot 失敗；基線 ×0.5 recall 0.48，`scale=0.65` 升到 0.99（`scale=0.85` 反而 0.54）【量測，離線】。
- 驗證 F1 約 1.00 不能代表 test（近重複場景與位置偏差），模型選擇不能靠它【量測】。

## 5. 後處理與文字

- **多邊形 NMS**：同類別 IoU ≥ 0.5 視為重複；被保留多邊形涵蓋 ≥ 80% 的碎片去除。第 4 份起使用，panel +0.012。
- **輪廓**：`masks.xy` 以 `approxPolyDP`（周長 2%）簡化，中位數 4 頂點。
- **文字**：每類一句固定句，從訓練標註的所有根因中以 BERTScore（`bert-base-chinese`，未 rescale）挑「與其他句平均相似度最高」的語意中心句。crack =「該模組板破損，裂縫波及內部導電結構。」、hotspot =「研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。」
- **F1_TEXT 前 6 份都是 0.0、第 7 份起 0.6931，文字內容沒變，原因未知**；【推測】評分程式在這期間啟用或配對條件改變。
- 把 hotspot 文字換成 Qwen3-VL 自由作文（第 8 份）：F1_TEXT 0.6656，**較差**【量測】；離線 proxy 也預測較差。

## 6. 使用的外部資源

| 資源 | 用途 |
|---|---|
| Ultralytics YOLO11s-seg 預訓練權重（COCO） | 偵測／分割初始化 |
| OpenCV `COLORMAP_INFERNO`、scipy `cKDTree` | 偽彩色還原 |
| shapely | 多邊形 NMS、IoU |
| `bert-base-chinese`、`bert-score` | 挑固定句 |
| 軟體：PyTorch 2.8、Ultralytics 8.4.172、OpenCV、scikit-learn | — |

第 7 份沒有用 VLM、DINOv3 或任何外部資料集。

## 7. 重現

```bash
python scripts/pipeline/make_splits.py && python scripts/pipeline/to_yolo.py --modality IR --fold 1 && python scripts/pipeline/to_yolo.py --modality EO --fold 1
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --epochs 40 --batch 8 --imgsz 640 --scale 0.65 --name IR_f1_640_scale065
python scripts/pipeline/train_yolo.py --modality EO --fold 1 --epochs 30 --batch 4 --imgsz 960 --name yolo11s_EO_f1_960
python scripts/pipeline/ir_false_colour_to_gray.py --out-root data/processed/test_ir_gray
python scripts/pipeline/predict_test.py --test-root data/processed/test_ir_gray --ir-weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt --out <det_ir.json>
# EO 部分：predict_test.py --eo-weights ...（原始 test 根目錄）；兩者合併後
python scripts/pipeline/finalize_submission.py --src <merged.json> --out <final.json>   # 官方格式 + 官方 --check
```

## 8. 限制

- hotspot 0.19 的有多少來自「還原」、多少來自「尺度增強 A 模型」無法拆開（沒有上傳過「A 模型、不還原」）。
- A 模型與用全資料訓練的 `A_all` 在同一門檻下 hotspot 數量差 7 倍（568 對 79），表示 hotspot 對訓練細節很敏感；0.19 是否可重現未知（種子重複實驗進行中）。
- 官方評分程式未取得；TIoU 的門檻、panel 是否 EO 與 IR 合併計算都不知道。
