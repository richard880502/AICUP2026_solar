# AICUP 2026 太陽能板瑕疵偵測（EO + IR）

比賽：結合少樣本學習、資料生成與多模態 VLM 之太陽能板瑕疵檢測與根因分析（AIdea）。
任務：EO（可見光 1920×1080）與 IR（熱像 640×512）**各自獨立預測**多邊形（`solar_panel` / `crack`[EO] / `hotspot`[IR]），異常另附一句中文根因。
計分：**總分 = 0.7 × F1_TIoU ＋ 0.3 × F1_TEXT**，排名看總分；最後一次有效上傳決定名次。官方評分說明（evaluation kit）已取得，重點整理在 [`docs/EXPERIMENT_SUMMARY.md`](docs/EXPERIMENT_SUMMARY.md)。

**本 repo 不含**競賽資料、模型權重、提交檔（皆在 `.gitignore`）。資料請自行放到 `data/raw/`。

## 最終成績（比賽已結束；2026-12-08 整理）

**重現最佳結果：[`docs/REPRODUCE.md`](docs/REPRODUCE.md)**（一行指令 `scripts/tools/reproduce_best.sh`）。

**目前最佳：總分 0.855870（hotspot 0.53150、panel 0.91898、crack 0.93183、F1_TIoU 0.79410、F1_TEXT 1.0）。**

11/25 K1：A1g（A1 的 EO／IR 多邊形貼齊影像非黑輪廓，11/17，0.855282）再把 6 個 EO 面板改標為 crack。
方法見 [`docs/METHOD_REPORT_K1_20261125.md`](docs/METHOD_REPORT_K1_20261125.md)、[`docs/METHOD_REPORT_A1G_20261117.md`](docs/METHOD_REPORT_A1G_20261117.md)。以下為 A1 的說明：
`opus_A1_colourAdd147_inherit_20261115.json` 共 1795 片熱點（灰 211、彩 1584）：
前最佳 hybrid3（EO／IR 輪廓細化）不刪任何框，在偽彩圖加 147 片微調 OneJev p≥0.877 的面板，
新框成因句沿用同圖多數句。[方法與重現](docs/METHOD_REPORT_A1_20261115.md)。
本機提交入口：outputs/submissions/best/current.json。

**總覽（最佳、有效與無效方法、待上傳候選、評分規則）：[`docs/EXPERIMENT_SUMMARY.md`](docs/EXPERIMENT_SUMMARY.md)。**

| 依總分排序 | 總分 | F1_TIoU | hotspot | F1_TEXT | 說明 |
|---|---|---|---|---|---|
| **最佳** | **0.855870** | **0.79410** | **0.53150** | **1.0** | 11/25 K1：A1g＋6 個新 crack（EO 960 模型 @1280、信心 ≥0.8） |
| 11/17 | 0.855282 | 0.79326 | 0.53150 | 1.0 | A1g：A1 全部多邊形貼齊影像非黑輪廓 |
| 11/15 | 0.848695 | 0.78385 | 0.52437 | 1.0 | 11/15 A1：hybrid3＋147 片偽彩框（微調 OneJev），成因句沿用同圖多數句 |
| 前最佳 | 0.845475 | 0.77925 | 0.51055 | 1.0 | 10/25 hybrid3＋EO／IR 輪廓細化 |
| 10/20 | 0.78406 | 0.74316 | 0.43886 | 0.87950 | AnyThermal 純模型＋殘差 RBF 補 25 片，**根因改由 8287 視覺語言模型逐個異常選句**（文字 +0.186） |
| 2 | 0.73139 | **0.74779** | **0.44627** | 0.69311 | #29（Claude 逐片判斷）＋同類去重；F1_TIoU 最高 |
| 3 | 0.72842 | 0.74356 | 0.43993 | 0.69311 | AnyThermal 局部偵測＋9 特徵邏輯迴歸（純模型） |

下表為全部官方回報（依時間），最後一欄原為以 F1_TIoU 判斷最佳；總分見 `outputs/experiments/submissions.json` 的 `score` 欄。

| 提交 | F1_TIoU | crack | hotspot | panel | F1_TEXT | 內容 |
|---|---|---|---|---|---|---|
| #1 | 0.5296 | 0.9036 | 0.0351 | 0.6501 | 0.0 | YOLO11s-seg（EO 960、IR 640），無 NMS |
| #4 | 0.5338 | 0.9036 | 0.0354 | 0.6624 | 0.0 | + 多邊形 NMS |
| #5 | 0.5263 | 0.9036 | 0.0135 | 0.6618 | 0.0 | hotspot 改用熱度分類器（變差） |
| #6 | 0.5412 | 0.9036 | 0.0067 | 0.7133 | 0.0 | IR 面板用尺度增強 YOLO A；hotspot 用 DINOv3 面板分類器（變差） |
| #7 | 0.6618 | 0.9036 | 0.1903 | 0.8914 | 0.6931 | **test 的偽彩色 IR（28.7%）先還原成灰階**再用 YOLO A 推論 |
| #8 | 0.6618 | 0.9036 | 0.1903 | 0.8914 | 0.6656 | 同 #7，hotspot 文字改用 VLM 自由作文（F1_TEXT 變差） |
| #9 | 0.6032 | 0.8441 | 0.0772 | 0.8882 | 0.6931 | EO 強增強重訓（71 crack）+ hotspot 用面板 ROI 分類器（267 個）：兩項都變差 |
| #10 | 0.6417 | 0.8441 | 0.1903 | 0.8907 | 0.6931 | 只換 EO 強增強、IR 同 #7：crack 變差（−0.06），hotspot 與 #7 完全相同（評分可重現） |
| #11 | 0.6695 | 0.9036 | 0.2135 | 0.8914 | 0.6931 | **同 #7，hotspot 信心門檻 0.5 → 0.25（568 → 856 個）**：只改門檻，hotspot +0.023 |
| #12 | 0.6652 | 0.9036 | 0.2013 | 0.8908 | **0.0**（原因不明） | 全彩色 IR 模型（238 個 hotspot，預測數僅 #11 的 28%）：hotspot 與 #11 相當 |
| #13 | 0.6270 | 0.9036 | 0.0901 | 0.8872 | 0.6931 | EfficientNet 逐片分類器 118 個 + 補 A 的 236 個（異常 410，**文字回到 0.6931**）：hotspot 差，分類器的挑選幾乎沒命中 |
| #14 | 0.6605 | 0.9036 | 0.1881 | 0.8899 | 0.6931 | 同 #7 的 A 模型（0.5），偽彩色改良還原（中值 + 亮度對回）：比 #7 略差 |
| #15 | 0.6079 | 0.9036 | 0.0340 | 0.8860 | **0.0**（原因不明，異常 342） | set-wise DINOv3 面板排序（cosine_center，strict CV F1 0.964）取前 286 張圖各 1 個：hotspot 幾乎全錯，離線分數再次無法預測 test |
| #16 | 0.6407 | 0.9036 | 0.1306 | 0.8879 | 0.6931 | 比率對齊：灰階圖同 #11，偽彩色圖 581 → 111 個（依擾動一致性票數）：hotspot 變差，被砍掉的偽彩色 hotspot 並非大多是誤報 |
| #17 | 0.6384 | 0.9036 | 0.1242 | 0.8875 | 0.6931 | #16 的 54 個最低分 IR hotspot 換成 EO crack 映射到的 54 片 IR 面板：比 #16 再低，EO crack 映射面板不比 IR 尾端準 |
| #18 | 0.6710 | 0.9036 | 0.2179 | 0.8914 | 0.6931 | 同 #11，hotspot 門檻 0.25 → 0.15（856 → 917 個）：hotspot +0.0045，見 [`docs/METHOD_REPORT_v18.md`](docs/METHOD_REPORT_v18.md) |
| #19 | 0.6713 | 0.9036 | 0.2190 | 0.8914 | 0.6931 | 同 #18，hotspot 門檻 0.15 → 0.10（917 → 949 個）：hotspot +0.0011，見 [`docs/METHOD_REPORT_v19.md`](docs/METHOD_REPORT_v19.md) |
| #20 | 0.6724 | 0.9036 | 0.2215 | 0.8923 | 0.6931 | **新 IR 模型：A 設定 + 上下翻轉 + 面板自由交換增強**（打破「最下排 = hotspot」位置捷徑；1124 個 hotspot，與 #19 只重疊 332 個），見 [`docs/METHOD_REPORT_v20.md`](docs/METHOD_REPORT_v20.md) |
| #21 | 0.7014 | 0.9036 | 0.3066 | 0.8940 | **0.0**（原因不明） | **跨圖移植 v2 + 上下翻轉訓練的 IR 模型**：hotspot +0.085；但文字歸零，總分（0.7×TIoU+0.3×TEXT）約 0.491 低於 #20 的 0.679，見 [`docs/METHOD_REPORT_v21.md`](docs/METHOD_REPORT_v21.md) |
| #22 | 0.7074 | 0.9036 | 0.3246 | 0.8941 | 0.6931 | **跨圖移植 v3big + 上下翻轉的 IR 模型**（合成圖加倍：插入 1000、移除 300；與 #21 同設定只差合成量）：總分（0.7×TIoU+0.3×TEXT）約 **0.703**，見 [`docs/METHOD_REPORT_v22.md`](docs/METHOD_REPORT_v22.md) |
| #23 | 0.6902 | 0.9036 | 0.2763 | 0.8907 | 0.6931 | v4（全部資料 + 平衡素材 + 亮度抖動的移植模型）完整預測 3301 個：**低於 #22**（hotspot −0.048），預測太多、精確率下降；隱含 test 真 hotspot ≥ 529 個 |
| #24 | 0.7091 | 0.9036 | 0.3318 | 0.8919 | 0.6931 | **v5 = v4 概念（全部資料、平衡素材、亮度抖動）+ Area-preserving transplant**（Area 型素材保留相對鄰近面板的亮度優勢）：1550 個 hotspot；總分約 **0.704**，見 [`docs/METHOD_REPORT_v24.md`](docs/METHOD_REPORT_v24.md) |
| #25 | 0.7149 | 0.9036 | 0.3492 | 0.8918 | 0.6931 | **v6a = v5 配方、合成圖加倍（插入 1000、移除 500，共 1500 張）**：只改合成量，hotspot +0.017；1702 個 hotspot；總分約 **0.708**，見 [`docs/METHOD_REPORT_v25.md`](docs/METHOD_REPORT_v25.md) |
| #26 | 0.6909 | 0.9036 | 0.2828 | 0.8863 | 0.6931 | v7p（v6b 配方 3000 張移植 + 1500 張**程式化熱點**；用 `best.pt` 第 21 輪快照）完整預測 3874 個：**低於 #25**；預測過多（與 #23 v4 的 3301 個同一類過衝），panel 也偏低（0.8863） |
| #27 | 0.6979 | 0.9036 | 0.3000 | 0.8901 | 0.6931 | v9geo（v6a 資料 + 幾何增強：縮小拼圖、90° 旋轉、偽彩色流程；挑預測數 1714 的快照，與 #25 同數量）：**低於 #25**（hotspot −0.049）；幾何增強在相同預測數下傷害 hotspot，S2 壓力集（0.87→1.00）未能預測這個結果 |
| #28 | 0.6988 | 0.9036 | 0.3153 | 0.8775 | 0.6931 | #25 與 #27（v9）的聯集，2662 個 hotspot：**低於 #25**；v9 獨有的 960 個預測的邊際精確率只有約 11%（低於損益兩平的約 17%），panel 也因 960 片面板改標 hotspot 而降到 0.8775 |
| #29 | 0.7394 | 0.9036 | 0.4295 | 0.8851 | 0.6931 | **hotspot 由 Claude 逐片目視判斷**：面板幾何用 #25 的多邊形；候選池 = 至少 2 個模型／分類器投票的 3879 片面板；我看小圖（局部視窗／拉正面板／減鄰居中位數）打 0–3 分，取 ≥2 分共 746 個（與 #25 共同 449 個）。hotspot +0.080，預測數只有 #25 的 44%；見 [`docs/METHOD_REPORT_v29.md`](docs/METHOD_REPORT_v29.md) |
| #30 | 0.7370 | 0.9036 | 0.4222 | 0.8850 | 0.6931 | #29 ＋ 85 片「盲區」面板（0–1 個模型投票、規則分數 >30、我判 3 分，多為灰階）：**略低於 #29**（hotspot −0.0073）；新增面板的精確率低於約 21% 的損益兩平 |
| #31 | 0.7368 | 0.9036 | 0.4216 | 0.8851 | — | #29 拿掉 84 個灰階熱點（只留 662 個偽彩色）：**低於 #29**（hotspot −0.0079）；#29 的灰階熱點精確率高於損益兩平，應保留 |
| 10/17 外部混合候選（編號待確認） | 0.67794 | 0.90360 | 0.24852 | 0.88171 | 0.69311 | strict40 Afroz＋官方資料 YOLO11s，固定 #29 EO／幾何，重選 746 個 hotspot：**明顯低於 #29**。合成 INFERNO 保留集 AUROC 0.9961 未轉化為官方提升；此候選不採用，最佳仍為 #29。 |
| 10/17 v6a＋Solar＋CSD（編號待確認） | 0.72189 | 0.90360 | 0.38140 | 0.88067 | 0.69311 | YOLO11s 偵測器，v6a＋兩份外部熱點框，conf 0.01 映射到 #25 面板、熱點去重（1464 個）：**純模型最佳**（比 #25 hotspot +0.032），但低於 #29；panel 下降可能是失去熱點／面板雙胞胎的避險 |
| 10/17 #29 同類去重（當時 F1_TIoU 最佳，編號待確認） | **0.74779** | 0.90360 | **0.44627** | **0.89350** | 0.69311 | **#29 只刪 IR 同類重複物件**（IoU≥0.9：熱點-熱點 66、面板-面板 962；保留 234 對熱點／面板雙胞胎），其他不變（[`dedup_same_label.py`](scripts/analysis/dedup_same_label.py)）。hotspot +0.017、panel +0.008，與一對一匹配的預估一致 → **重複物件會被當誤報，之後所有候選都要先做同類去重** |
| 10/18 AnyThermal 純模型（編號待確認） | 0.74356 | 0.90360 | 0.43993 | 0.88715 | 0.69311 | AnyThermal 局部偵測（只用 Solar＋CSD 局部框訓練）＋9 特徵邏輯迴歸面板判斷，2126 個 hotspot；不用語言模型判斷熱點 |
| 10/18 AnyThermal＋India（編號待確認） | 0.72857 | 0.90360 | 0.39952 | 0.88258 | 0.69311 | 局部偵測加入 India 資料（paired），2808 個 hotspot：低於純模型 |
| 10/18 官方 baseline 偵測器（編號待確認） | 0.53196 | 0.50014 | 0.20677 | 0.88896 | 0.69311 | 官方 PRB-FPN、門檻 0.25；文字沿用固定句，F1_TEXT 與所有固定句提交相同 |
| 10/19 AnyThermal XGBoost9（編號待確認） | 0.73292 | 0.90360 | 0.41145 | 0.88371 | — | 同 9 特徵改用 XGBoost：低於邏輯迴歸 |
| **10/20 AnyThermal＋殘差＋視覺選句（當時總分最佳）** | 0.74316 | 0.90360 | 0.43886 | 0.88702 | **0.87950** | 純模型＋殘差 RBF 補 25 片（2151 個）；**reason 由 8287 視覺語言模型零樣本逐個選句**，F1_TEXT 首次上升（+0.186），總分 0.78406 |
| **10/22 精確熱區擴增＋9特徵＋VLM文字** | **0.75184** | 0.90360 | **0.46318** | 0.88874 | **0.99035** | encoder固定，局部偵測部分續訓15輪，273張真實外部資料＋灰/彩成對程序熱區；1881片；不以LLM選框 |

**程式碼索引**：每個腳本的用途與狀態（主線／實驗／封存）見 [`scripts/README.md`](scripts/README.md)。

**歷史困境（2026-10-10 當時狀態；現況以上方新最佳為準）**：#11 之後 6 份上傳（#12–#17）沒有一份超過 #11 的 hotspot 0.2135。10-10 三份全部失敗：set-wise DINOv3（strict CV F1 0.964）在 test 只有 0.034；把偽彩色圖 hotspot 從 581 砍到 111（比率對齊）掉到 0.131；再換入 EO crack 映射面板掉到 0.124。共同結論：(1) 離線分數（含 strict CV、壓力測試）完全無法預測 test；(2) 偽彩色圖上的 hotspot 並非大多是誤報，「偽彩色圖被誤報淹沒」的判斷錯誤；(3) 同一個 A 模型下，hotspot 分數隨預測數量上升（386 → 0.13、568 → 0.19、856 → 0.21），test 真 hotspot 數可能遠多於先前估計的 240–280；(4)「異常數 ≥338 文字就有分」的規則被 #15（342 個、F1_TEXT 0）推翻，文字分數歸零的原因不明，最終提交必須原封不動重傳實測最佳的檔案（目前 #29 `final_official_claude_judged_s2.json`）。詳見 [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)。

**最重要的發現**：test 的 IR 影像有 200 / 696（28.7%）是 INFERNO 偽彩色，訓練集 0%，模型從沒見過；灰階還原後 panel +0.178、hotspot 從 0.007–0.035 升到 0.19。細節見 [`docs/DINO_REPORT.md`](docs/DINO_REPORT.md)（含 DINOv3 實驗與偽彩色發現），已移除的失敗方法見 [`docs/REMOVED_METHODS.md`](docs/REMOVED_METHODS.md)。

**最佳版本（#29）= Claude 目視判斷 hotspot（[`docs/METHOD_REPORT_v29.md`](docs/METHOD_REPORT_v29.md)）；#25 = v6a（v5 配方、合成量加倍）：[`docs/METHOD_REPORT_v25.md`](docs/METHOD_REPORT_v25.md)；#24 = v5（v4 概念 + Area-preserving transplant）：[`docs/METHOD_REPORT_v24.md`](docs/METHOD_REPORT_v24.md)；#22 = 跨圖移植 v3big + 上下翻轉訓練的 IR 模型：[`docs/METHOD_REPORT_v22.md`](docs/METHOD_REPORT_v22.md)；#21：[`docs/METHOD_REPORT_v21.md`](docs/METHOD_REPORT_v21.md)；#20（面板交換）：[`docs/METHOD_REPORT_v20.md`](docs/METHOD_REPORT_v20.md)；#19（A，門檻 0.10）：[`docs/METHOD_REPORT_v19.md`](docs/METHOD_REPORT_v19.md)；#18（0.15）：[`docs/METHOD_REPORT_v18.md`](docs/METHOD_REPORT_v18.md)；#11 = #7 + 門檻 0.25：[`docs/METHOD_REPORT_v11.md`](docs/METHOD_REPORT_v11.md)；完整流程見 [`docs/METHOD_REPORT_v7.md`](docs/METHOD_REPORT_v7.md)**；完整歷程與實驗見 [`outputs/experiments/`](outputs/experiments)、[`docs/METHOD_REPORT.md`](docs/METHOD_REPORT.md)、[`docs/progress_log.html`](docs/progress_log.html)。

主要發現（細節與證據見報告）：
- 驗證集不能代表 test：驗證 F1≈1.00，test 的 hotspot 只有 0.035。（更正：灰階還原後 test IR 面板並不比訓練小，45 px 對 39 px；先前「小一半」是偽彩色破碎碎片造成的假象。）
- 訓練中：把偽彩色當資料增強（`to_yolo.py --colourize`，每張訓練圖多一份 INFERNO 版），尚無結果。
- 把驗證影像縮小（`scripts/pipeline/eval_scaled.py`）能在本地重現這個失敗：基準模型 hotspot recall ×0.5 → 0.48、×0.35 → 0.04；加尺度增強（`--scale 0.65`）後 ×0.5 → 0.99、×0.35 → 0.11。
- 訓練集的缺陷位置高度集中（90% 的 EO crack 在陣列最右 20%），位置捷徑會讓驗證分數灌水。
- EO crack 與 IR hotspot 常在同一片實體面板（用面板排列配對，70% 對應成功，隨機 12%）；`scripts/pipeline/hotspot_from_crack.py` 用 EO crack 推 IR hotspot，**尚未上傳驗證**。
- 文字：Qwen3-VL 自由作文比單一固定句差（離線 proxy 與排行榜都是：#8 0.6656 對 #7 0.6931）；`F1_TEXT` 前 6 份都是 0.0，第 7 份起才有分數，原因未知（文字內容沒變）。

## 結構

```
pvdefect/                 套件：datasets（labelme, near_dup）、inference（polygon, postprocess, submission,
                          yolo_predict, panel_match）、evaluation（proxy_metric）、preprocessing（build_rois）、
                          models/vlm（client, rootcause=CLIP 檢索）
scripts/pipeline/         主流程：make_splits(_strict) → to_yolo → train_yolo → eval_yolo / eval_scaled →
                          predict_test → hotspot_from_crack → finalize_submission；偽彩色：ir_false_colour_to_gray；DINOv3：dino_seg, dino_panel_probe, dino_panel_test
scripts/analysis/         eda, collect_results（實驗登錄表）, crack_to_hotspot_val
scripts/text/             根因文字：text_baseline（固定句）, text_taxonomy, text_knn_choice, make_text_choice
scripts/tools/            memwatch.sh（訓練時保護主機記憶體）, hf_download.py
configs/ deploy/          vllm 的 docker-compose（Qwen3-VL，雙卡）
tests/                    單元測試（27 個）
outputs/experiments/      實驗登錄表（results.csv / .md）與提交分數（submissions.json）
docs/                     方法報告、進度頁
```

## 重現

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
# torch / ultralytics 見 requirements-train.txt（ultralytics 會裝到非 headless 的 opencv，需改回 headless）
python scripts/pipeline/make_splits.py                                    # 分組 5-fold（近重複叢集）
python scripts/pipeline/to_yolo.py --modality IR --fold 1                 # YOLO-seg 資料集（--all-train 用全部資料）
OMP_NUM_THREADS=3 python scripts/pipeline/train_yolo.py --modality IR --fold 1 --scale 0.65 --epochs 40 --device 0
python scripts/pipeline/eval_scaled.py --weights <best.pt> --modality IR --out-json outputs/experiments/scaled/<run>.json
python scripts/analysis/collect_results.py                                # 比較表
python scripts/pipeline/predict_test.py --eo-weights <..> --ir-weights <..> --out <detections.json>
python scripts/pipeline/finalize_submission.py --src <detections.json> --out <final.json>   # 官方格式 + 官方 --check
```

## 注意事項

- 共用機器：CPU 超載時 sklearn 預設執行緒會慢 15 倍以上，請設 `OMP_NUM_THREADS=3`；訓練前看 `nvidia-smi`，並用 `scripts/tools/memwatch.sh` 保護記憶體。
- 每天最多上傳 3 次；**最終名次看最後一次有效提交**，最後務必重新上傳最好的版本。
- 離線指標會被「記住場景」的模型灌水（YOLO 驗證 1.00、CNN AUC 0.999 都是例子）；請以尺度偏移驗證與排行榜為準。
- 用「與 EO crack 的共現率」估 hotspot precision 是錯的（預估 0.3、實際 0.0135），不要再用。
