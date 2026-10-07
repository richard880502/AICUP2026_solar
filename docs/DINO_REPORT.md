# DINOv3 實驗報告（2026-10-06；排行榜結果 2026-10-07 補）

> **排行榜結果（第 6 份 `final_official_dino_panel.json`）：F1_TIoU 0.54120、hotspot 0.00674（第 4 份 0.0354）、panel 0.71325（第 4 份 0.6624）、crack 0.9036、F1_TEXT 0.0。**
> DINOv3 面板分類器的 hotspot **比 YOLO 基線更差**：離線 AUC 0.994 沒有轉成排行榜分數（與熱度 GBM 離線 0.885 → 0.0135 同型）。panel +0.051 來自 YOLO A 的尺度增強面板，與分類器無關。
> **2026-10-07 重要發現（比 DINOv3 本身更重要）：test IR 有 28.7%（200 / 696）是 INFERNO 偽彩色，訓練集是 0%。** YOLO A 在這 200 張上 hotspot 為 0、面板只畫出約 40 個細長碎片（實際約 110 個）；DINOv3 面板分類器的 94 個 hotspot 有 56 個落在這些圖上。灰階還原（`scripts/pipeline/ir_false_colour_to_gray.py`）後同一個 YOLO A 找出完整面板、hotspot 568 個（偽彩色 400）。**第 7 份 `final_official_IR_A_gray.json` 已上傳：F1_TIoU 0.66176、hotspot 0.19031、panel 0.89136、crack 0.9036、F1_TEXT 0.69311**（第 6 份為 0.5412 / 0.0067 / 0.7133 / 0.9036 / 0.0）。F1_TEXT 首次非 0，但文字內容與前幾份相同（固定句），原因未知。
> 下文「結論」的離線描述保留作紀錄；其中面板分類器「最有希望」的判斷已被排行榜否定。

目的：判斷凍結的 DINOv3 能不能取代或補強 YOLO 作為 IR hotspot 的主力。
標記：**【離線】** = 本地驗證結果，**不是排行榜分數**；**【量測】** = 有數據支持的事實；**【推測】** = 未驗證。
**本頁所有 DINOv3 數字都還沒有排行榜驗證**；候選提交檔已做好但尚未上傳。

## 結論（先講）

1. **像素分割（凍結 DINOv3 + 卷積頭）在縮小驗證上很強，但在 test 上行為不同，不能當作預期分數。**
   縮小驗證的 hotspot F1 約 0.8，但同一個模型在 test 預測出來的是小而不規則的碎片（中位數 √面積 19 px，訓練 hotspot 126 px、test 面板約 21 px），多半在影像邊緣，與 YOLO A 的 172 個預測只有 0 個 IoU≥0.5 重疊（疊圖見 `dino_test_compare.json`）。
2. **嚴格場景分組下，DINOv3 像素分割沒有勝過 YOLO A**：×1.0 / ×0.5 時 YOLO A 的 F1 為 0.93 / 0.89，DINOv3-B 為 0.69 / 0.77；只有 ×0.35 時 DINOv3 較好（0.77 對 0.17）。test 面板約是訓練的 0.54 倍，落在 ×0.5 附近。
3. **模型大小：B 最好，L 沒有更好，S 較差**（fold 1，閾值 0.7）：F1@×0.5 為 S 0.77（閾值 0.5）、B 0.86、L 0.77。凍結特徵下 L 沒有帶來增益。
   **輸入解析度（ViT-B，fold 1，閾值 0.7）：放大越多越差**：輸入 ×1 / ×2 / ×3 的 F1@×0.5 為 0.90 / 0.86 / 0.77（×3 的 precision 在原尺寸掉到 0.34，碎片變多）。與「hotspot 是整片面板大小」一致；之前 test 碎片預測用的是 ×2，**未重跑 ×1 的 test 預測**。
4. **面板層級分類才是 DINOv3 較合理的用法**：訓練標註裡 hotspot 是整片面板大小的多邊形，所以問題是「這片面板是不是 hotspot」。凍結 DINOv3-B 在面板多邊形內池化特徵、加上「相對同圖其他面板」特徵，用邏輯回歸，在**嚴格場景分組**下 AUC 0.994–0.997（原尺寸）／0.990–0.994（×0.5），對照上次熱度 GBM 的 0.885。
   - 檢查過的捷徑：只用多邊形大小 AUC 僅 0.68；把面板依大小分五層後層內 AUC 仍 0.96–1.00 → **不是大小捷徑**。
   - 仍未排除的風險：嚴格分組只是「訓練↔驗證最近鄰相關 0.73」，不是完全無相似場景；CNN（離線 AUC 0.999）與 YOLO（驗證 1.00）過去都因此高估。
5. **panel（solar_panel）不能靠 DINOv3 像素分割**：以語意遮罩的連通區當面板，F1 只有 0.01–0.04（相鄰面板合併）。panel 的 0.66 仍沒有解。

## 實驗與數字（hotspot，proxy F1 @ IoU 0.5；縮小驗證 = 影像縮小後貼在黑底）

| 實驗 | 分割 | 設定 | R / P / F1 @×1.0 | @×0.5 | @×0.35 |
|---|---|---|---|---|---|
| DINOv3-S/16 | fold 1 | thr 0.5 | .88 / .57 / .69 | .85 / .70 / .77 | .68 / .57 / .62 |
| DINOv3-B/16 | fold 1 | thr 0.5 | .89 / .74 / .81 | .89 / .77 / .82 | .84 / .80 / .82 |
| DINOv3-B/16 | fold 1 | thr 0.7 | .91 / .86 / .89 | .89 / .82 / .86 | .87 / .82 / .85 |
| DINOv3-B/16，輸入 ×1 | fold 1 | thr 0.7 | .93 / .89 / .91 | .89 / .91 / .90 | .84 / .92 / .88 |
| DINOv3-B/16，輸入 ×3 | fold 1 | thr 0.7 | .93 / .34 / .49 | .90 / .66 / .77 | .83 / .74 / .79 |
| DINOv3-L/16（bf16） | fold 1 | thr 0.7 | .88 / .71 / .79 | .89 / .68 / .77 | .83 / .79 / .81 |
| DINOv3-B/16 | 嚴格 fold 0 | thr 0.5 | .80 / .60 / .69 | .77 / .78 / .77 | .74 / .80 / .77 |
| YOLO A 配方（對照） | 嚴格 fold 0 | conf 0.5 | .89 / .98 / .93 | .80 / 1.00 / .89 | .09 / 1.00 / .17 |

- 全部以 12 epochs、輸入放大 ×2（標明者除外）、凍結編碼器（只訓練卷積頭）、訓練時隨機縮小 0.35–1.0。
- ViT-L 以 fp16 推論會產生 NaN，改用 bf16 才正常。
- fold 1 的 YOLO 對照見 `outputs/experiments/results.md`（A：×0.5 recall 0.99、×0.35 0.11；fold 1 驗證集與訓練集過於相似，所以那一列偏樂觀）。

### test 上的 hotspot 來源（無標籤；只描述，不是分數）

| 來源 | 多邊形 | 有 hotspot 的圖 | √面積中位數 |
|---|---|---|---|
| DINOv3 像素分割（全資料訓練） | 229 | 145 / 696 | 18.8 px |
| YOLO A（`IR_A`） | 172 | 94 | 44.2 px |
| EO crack → IR 映射（`crackmap_only`） | 51 | 51 | 88.5 px |
| **DINOv3 面板分類器**（`dino_panel`） | 94 | 69 | 26.2 px |

兩兩 IoU≥0.5 重疊：DINOv3 像素分割對 YOLO、crack 映射全是 0；面板分類器對 YOLO A 6 個、對 crack 映射 0。
面板分類器在 test 標出的比例是 0.54%（訓練 1.66%），分數分布往低端偏，可能是尺度／色盤差異（test 有偽彩色影像），也可能 test 的 hotspot 本來就較少，**無法由離線資料分辨**。

## 候選提交（官方格式、通過 `--check`，尚未上傳）

| 檔案 | 內容 | IR hotspot 數 |
|---|---|---|
| `final_official_dino_panel.json` | YOLO A 的面板多邊形 + DINOv3 面板分類器挑出的 hotspot（每張最多 2、門檻為嚴格 CV 的最佳 F1 點） | 94 |
| `final_official_dino_panel_union.json` | 同上，再保留 YOLO A 自己的 hotspot | 260 |
| `final_official_IR_A.json` | YOLO A（尺度增強）的 hotspot | 172 |
| `final_official_crackmap_only.json` / `_union.json` | EO crack 映射到 IR（只有映射／加 YOLO） | 51 / 143 |

建議上傳順序（每天 3 次；**最後一次必須是目前最好的版本，現在是第 4 份 0.5338**）：先傳彼此差異最大、資訊量最大的兩份（`IR_A`、`dino_panel`），第三份依結果決定是 union 還是重傳第 4 份。**這個順序是我的建議，不是預測；排行榜才有答案。**

## 重現

```bash
python scripts/pipeline/dino_seg.py --model dinov3-vitb16-pretrain-lvd1689m --device 0 --tag vitb_f1 --panel --thr 0.5 0.7 --out-json outputs/experiments/scaled/dinov3_vitb16_f1_panel.json
python scripts/pipeline/dino_seg.py ... --splits data/processed/splits_strict.json --fold 0 --tag vitb_strict0      # 嚴格分組
python scripts/pipeline/dino_seg.py ... --train-all --tag vitb_all --predict-test data/raw/9_30_test_set          # test 像素預測
python scripts/pipeline/dino_panel_probe.py --device 0 --out-json outputs/experiments/scaled/dino_panel_probe_vitb.json   # 面板層級探測
python scripts/pipeline/dino_panel_test.py --base outputs/submissions/candidates/final_official_IR_A.json --out outputs/predictions/det_dino_panel.json
python scripts/pipeline/finalize_submission.py --src outputs/predictions/det_dino_panel.json --out outputs/submissions/candidates/final_official_dino_panel.json
python scripts/analysis/dino_test_compare.py --tag vitb_all --out outputs/experiments/dino_test_compare.json
python scripts/analysis/collect_results.py
```

DINOv3 權重來自 ModelScope（Meta 的 gated 倉庫；SHA-256 已核對），位於 `/tmp2/richard/models/dinov3/`，不在 repo 內。

## 還沒解決的事

- 所有 DINOv3 路線都沒有排行榜分數；離線強不等於 test 強（YOLO 驗證 1.00 → test 0.035 就是前例）。
- 凍結編碼器；沒有試微調（LoRA／解凍最後幾層）、沒有試 7B（未下載）、沒有把 DINOv3 當 YOLO 以外的實例分割骨幹。
- 面板層級分類目前只對 YOLO 偵測到的面板打分；YOLO 沒偵測到的面板救不回來。
- hotspot 的 test GT 形狀未知（整片面板或小亮點）。
