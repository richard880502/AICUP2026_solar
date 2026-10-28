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

## #25 之後的發現（2026-10-13～14，最佳仍是 #25）

**1. 預測數取決於挑哪一輪快照【量測】**。推論讀 `best.pt`，它由驗證分數挑出，但全資料訓練時驗證集就在訓練資料內，分數差異只是雜訊：

| 模型 | `best.pt` | 第 40 輪（`last.pt`） |
|---|---|---|
| v6a（#25） | 第 35 輪，1702 個 | 1094 個 |
| v6b | 第 20 輪，1527 個 | 1095 個 |
| v7p | 第 21 輪，3874 個（#26） | 778 個 |
| v7q | 第 30 輪，659 個 | 505 個 |

最後 10 輪（馬賽克關閉、學習率最低）低信心預測消失，降門檻救不回來（v6b 第 40 輪：c0.1 1095、c0.05 1115、c0.03 1125）。所以 #25 的 0.7149 對應的是第 35 輪這個快照；模型之間只能在**相同預測數**（按信心取前 N 個，`scripts/analysis/topn_candidate.py`）下比較。

**2. #26：v7p（v6b 的 3000 張移植 + 1500 張程式化熱點）`best.pt` 第 21 輪，3874 個**：F1_TIoU 0.69087、hotspot 0.28276、panel 0.88625，與 v4（#23，3301 個）同屬過衝區。其信心整體偏高（≥0.5 就有 2371 個），取前 1600 個需信心 ≥0.648；候選 `final_official_IR_f1_640_transplantv7p_flipud_top1600.json` 未上傳。v7 所有版本對 test_075 的軟邊亮斑仍為 0 個。

**3. 熱點在資料集中的分布不是高斯【量測】**：train 444 個熱點分布在 428 張圖（412 張 1 個、16 張 2 個）；面板大小呈雙峰（近拍 vs 大場景）；垂直位置集中在陣列最下排；亮度（比面板中位數高多少，中位數 42 灰階）最接近對數常態，但常態檢定仍拒絕。熱點本身多為邊緣銳利的方塊／條狀（邊緣銳利度中位數 0.28，與合成方塊 0.26 相近、軟邊亮斑 0.46）。

**4. PV-HSD-2025 外部資料（`data/external`，不在 repo）**：檔案是大疆 R-JPEG，APP3 段落內含完整 640×512 16-bit 原始熱像，可無損取出轉灰階（`scripts/pipeline/pvhsd_extract.py`）。但它的標註是約 10×8 像素的熱點格，與比賽「整片面板」的定義不同：當外部驗證集時，模型排名與排行榜反向（Spearman 約 −0.49，n=6，`scripts/analysis/pvhsd_eval.py`）；把 990 張轉成面板標籤加入訓練（v8pv）後訓練損失明顯偏高，test 偽彩色圖只剩 0–2 個預測、翻轉保留率最低（0.43–0.47）——不採用。

**5. 面板層級特徵空間（`scripts/analysis/panel_feature_space.py`，DINOv3 + 手工特徵 + UMAP；train 11898 片、test 灰階 6234 片、test 偽彩色 5581 片）【量測】**：
- 偽彩色 test 面板自成一島：train vs test 偽彩色的域分類 AUC 為 1.000（DINOv3 與手工特徵皆是），train vs test 灰階為 0.964（DINOv3）／0.690（手工）。80% 的偽彩色面板比 95% 的 train 面板更遠離最近的 train 面板；#25 在偽彩色圖上預測的 1581 個熱點中這個比例是 90%——**#25 的 93% 熱點預測落在模型沒見過的區域**。
- 差異來源是轉灰階後的對比度：整張圖亮度範圍（p5–p95）train 89、test 灰階 86、test 偽彩色 **155**；面板內峰值比中位數高 15／15／**28**；面板內標準差 9.6／9.1／**14.5**。test 灰階與 train 幾乎一致。偽彩色反轉用滿 0–255，在模型眼中每片面板都「亮點更亮」。
- 面板方向也不同：寬高比中位數 train 1.36（橫放）、test 約 0.6（直放）；目前增強只有 ±5° 旋轉。（canonical crop 一律拉成直的 64×96，灰階 AUC 0.964 有一部分來自這個變形。）
- 離 train 最遠的 test 面板多半是切割問題（被斜線切到、圖邊緣半片、斜放陣列）。
- 圖：![UMAP DINOv3](figures/panel_space_umap_dino.png)
  ![UMAP 手工特徵](figures/panel_space_umap_hand.png)
  （左：域；中：train 標籤；右：#25 預測的熱點。縮圖地圖與「離 train 最遠的 test 面板」含比賽影像裁切，只留在本地 `outputs/experiments/panel_space/`。）
- 下一步候選【推測】：(A) 推論時把偽彩色轉出的灰階拉到 train 的亮度範圍（中位數約 180、範圍約 89），並固定預測數；(B) 訓練時加對比度縮放（0.8–2 倍）與 90° 旋轉增強。注意 #16 直接砍偽彩色熱點數會大跌，所以 A 必須保持預測數。
