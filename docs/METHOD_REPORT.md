# 方法報告：目前已送出的版本（F1_TIoU 0.5296）

撰寫對象：隊內成員與日後的比賽報告（比賽規定外部資料、預訓練模型、軟體套件須完整說明）。
範圍：只描述**已上傳並取得分數**的提交 `outputs/submissions/uploaded/full_f1_conf0.5_simp.json` 及其文字變體；之後的改動見最後一節「尚未計分的工作」。
標記：**【量測】** = 有數據或排行榜結果支持；**【推測】** = 沒有驗證的判斷。

## 1. 任務與已知的計分

- 每組場景有 EO（可見光，1920×1080）與 IR（熱像，640×512）；兩者**只有場景層級關聯，沒有像素對齊**，各自標註、各自提交（提交檔裡 EO、IR 是不同的 key）。
- 類別：EO 有 `solar_panel` + `crack`；IR 有 `solar_panel` + `hotspot`。缺陷多邊形**取代**面板多邊形（缺陷與面板多邊形 IoU=0 的比例：crack 95%、hotspot 87%）。【量測】
- 最終分數 = 70% 定位 + 30% 根因文字（來自比賽說明）。定位為以 TIoU 為基礎的 F1，文字為 BERTScore-F1，**只計已配對的異常區域**。官方評分程式（evaluation kit）至今未取得，所以配對規則、BERTScore 模型與正規化方式未知。
- 排行榜回報的 `F1_TIoU` **等於 solar_panel、crack、hotspot 三類分數的簡單平均**（(0.9036+0.0351+0.6501)/3 = 0.52962，已核對）。【量測】

## 2. 資料

| | 訓練 | 測試 |
|---|---|---|
| 場景對數 | 1046 | 696 |
| 面板 / 影像 | EO 28.3、IR 25.1（平均） | 預測值 EO 約 52、IR 約 35（偏多） |
| 缺陷 | EO crack 352 個（258 張）；IR hotspot 444 個（428 張） | 無標註 |

- 標註為 LabelMe 多邊形，幾乎都是 4 頂點。異常附一句中文根因：crack 49 種、hotspot 80 種獨特句子（高度模板化）。
- **近重複影格很多**：訓練集內約 45% 的影像有相關係數 >0.98 的鄰居；**test 與 train 幾乎沒有近重複**（最近鄰相關中位數 0.68，train 內部 0.97）→ test 是新場景。【量測】
- **訓練集有強烈的位置偏差**：90% 的 EO crack 落在面板陣列最右側 20%；hotspot 為 52%。test 預測的對應比例只有 29% / 16%。【量測】

## 3. 方法（已計分版本）

**偵測／分割**：EO、IR 各訓練一個模型。
- 模型：Ultralytics YOLO11s-seg（8.4.172），初始化自官方預訓練 `yolo11s-seg.pt`（COCO）。torch 2.8.0+cu128。
- IR：輸入 640，60 epochs，batch 8；EO：輸入 960，30 epochs，batch 4（EO 影像大、CPU 解碼是瓶頸）。
- 增強：Ultralytics 預設加 `fliplr=0.5`、`degrees=5`、`mosaic=1.0`、`flipud=0`；seed 0；`patience=30`。
- 資料切分：近重複叢集（縮圖相關係數 ≥0.95，EO 或 IR 任一相似即同組）後做 5-fold 分組交叉驗證；**只用 fold 1 當驗證**（813 張訓練、233 張驗證），沒有用到全部資料訓練。
- 權重：Ultralytics 以驗證 fitness 選出 `best.pt`（IR 第 59 epoch、EO 第 29 epoch）。

**推論與後處理**：整張影像直接推論（無 tiling）；信心門檻 **0.5**（EO、IR 都是）；`masks.xy` 輪廓以 `approxPolyDP`（ε = 輪廓周長的 2%）簡化成多邊形（中位數 4 頂點、最多 12，遠低於官方上限 100）。**這一版沒有任何 NMS / 去重。**

**根因文字**（三個版本，定位完全相同）：
1. 第一份：每個類別一句固定句。選法：在所有訓練根因中，用 BERTScore（`bert-base-chinese`，未重新縮放）挑與其他句子平均相似度最高的「語意中心句」。crack =「該模組板破損，裂縫波及內部導電結構。」、hotspot =「研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。」
2. 第二份：同上，另外加 `root_cause` 欄位（依上傳說明）。
3. 第三份：Qwen3-VL-30B-A3B-Instruct-FP8（vLLM 0.29，雙 RTX 3090 張量並行）逐框看 3 張圖（全圖、面板裁切、疊上標示的裁切），並參考 CLIP ViT-B/32 檢索到的 5 句最相似訓練根因（僅取措辭風格）後寫一句。

## 4. 結果

| 提交 | F1_TIoU | TIoU_crack | TIoU_hotspot | TIoU_solar_panel | F1_TEXT |
|---|---|---|---|---|---|
| 第一份（固定句，只有 `reason`） | **0.52962** | **0.90360** | **0.03513** | **0.65014** | 0.0 |
| 第二份（+`root_cause`） | 未記錄 | 未記錄 | 未記錄 | 未記錄 | 0.0 |
| 第三份（Qwen3-VL 文字） | 未記錄 | 未記錄 | 未記錄 | 未記錄 | 0.0 |

- 若 70/30 權重直接適用，第一份總分約 0.7×0.5296 + 0.3×0 ≈ 0.371（**推算，未見排行榜總分**）。
- 官方 baseline 為 0.65（使用者告知，指標未註明）。
- `F1_TEXT` 三種文字內容、兩種欄位寫法全是 0.0：文字內容與欄位名稱都不是變數。最可能的原因是文字評分尚未啟用（evaluation kit 未發布）【推測】；需對照其他隊伍的 `F1_TEXT` 才能確認。

## 5. 關鍵發現與限制

1. **驗證分數無法代表 test**【量測】：IR、EO 在驗證 fold 的 proxy F1 都約 1.00（IoU 0.5 與 0.75 皆是），但 test 上 hotspot 只有 0.035、panel 0.65。驗證集比 test 更接近訓練集（最近鄰相關 0.81 對 0.66）；模型很可能利用了場景與位置線索。因此本地驗證無法用來調參或挑模型，只能靠排行榜（每天 3 次）。
2. **EO crack 有效（0.90），IR hotspot 幾乎失效（0.035）**【量測】。【推測】hotspot 標註與 EO 上有裂痕的面板相關（有 EO crack 的圖 83% 也有 IR hotspot），單看熱像學不到可泛化的規則。
3. **EO、IR 的缺陷預測在 test 上互不相關**【量測】：同編號場景（面板數相關 0.89，確認配對沒錯）中，EO crack 與 IR hotspot 的共現率不高於隨機，不隨信心門檻改變；訓練集 GT 裡則是 83%。
4. **面板預測有重複與碎片**【量測】：與 GT 相比，test 預測中 IR 面板約 7.2% 為重複對（IoU>0.5）、6.5% 為部分重疊，有重複框的圖片 35%（GT 為 2%）；EO 為 0.8% / 0.7% / 21%。官方指標會懲罰重複與多餘偵測，這是 solar_panel 只有 0.65 的候選原因之一，但**尚未證實貢獻多少**。
5. 嘗試過但**放棄**的方向：用 EO crack 的相對位置推 IR hotspot 位置（結果與「一律猜平均位置」無差別，因為訓練集的缺陷位置幾乎固定）。

## 6. 使用的外部資源（供比賽報告）

| 資源 | 用途 |
|---|---|
| Ultralytics YOLO11s-seg 預訓練權重（COCO） | 偵測／分割初始化 |
| `bert-base-chinese`、`bert-score` | 選固定句的 BERTScore proxy、文字離線比較 |
| CLIP ViT-B/32（`openai/clip-vit-base-patch32`） | 檢索相似訓練面板 |
| Qwen3-VL-30B-A3B-Instruct-FP8、vLLM 0.29 | 第三份提交的根因文字（零微調） |
| 軟體：PyTorch、Ultralytics、OpenCV、shapely、scikit-learn、transformers | — |

## 7. 重現

```bash
python scripts/pipeline/make_splits.py && python scripts/pipeline/to_yolo.py --modality IR --fold 1 && python scripts/pipeline/to_yolo.py --modality EO --fold 1
python scripts/pipeline/train_yolo.py --modality IR --fold 1 --epochs 60 --batch 8 --device 1 --workers 6
python scripts/pipeline/train_yolo.py --modality EO --fold 1 --epochs 30 --batch 4 --imgsz 960 --device 1 --workers 6
python scripts/text/text_baseline.py --val-fold 1          # 挑固定句 -> data/processed/reason_baseline.json
# 提交檔（當時版本，無 NMS）：predict_test.py 的 --shape simp0.02 --eo/ir 信心 0.5
python scripts/pipeline/finalize_submission.py --src <submission.json> --out <official_format.json>   # 官方格式 + 官方 --check
```

## 8. 尚未計分的工作（目前進行中，結果未知）

- 多邊形 NMS 與各類別獨立的信心門檻（針對第 5 節第 4 點）。
- 以「面板相對於同圖其他面板的熱度」特徵判斷 hotspot，並在嚴格場景分組下評估（CPU 實驗）。
- 離線文字比較（固定句、Qwen 零樣本、Qwen＋檢索）：已完成零樣本 257 / 312，其餘未跑；vLLM 目前已停止。
