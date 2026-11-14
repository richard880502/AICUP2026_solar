# 實驗總覽（更新至 2026-10-22）

給隊內成員快速掌握現況：目前最佳、哪些方法有效／無效、還沒上傳的候選、評分規則重點。細節請看各段連結；逐日紀錄在 [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)，所有官方回報在 `outputs/experiments/submissions.json`（`score` 欄＝總分）。

## 1. 目前最佳

2026-11-15 **新最佳（總分 0.848695）：opus_A1_colourAdd147_inherit_20261115.json**
hotspot 0.52437、F1_TIoU 0.78385、panel 0.91226、crack 0.91493、F1_TEXT 1.0。
做法：前最佳 hybrid3_eoeps0002_ireps0001 不刪任何框，只在偽彩圖加 147 片
「微調 OneJev p≥0.877 且原本未選」的面板；新框成因句沿用同圖既有 hotspot 的多數句。
同一批框在 11/02 用 VLM 重新選句時 F1_TEXT 掉 0.010，這次維持 1.0。
方法與後續疊加計畫見 [METHOD_REPORT_A1_20261115.md](METHOD_REPORT_A1_20261115.md)。

2026-11-15 官方回分（未超越最佳）：**opus_A_colourAdd147_graySwapKeepR3_inherit_20261115.json**
hotspot 0.53416（歷來最高）、F1_TIoU 0.78712、panel 0.91226、crack 0.91493、F1_TEXT 0.92459，
總分 0.828361 < 最佳 0.845475。做法：最佳版＋147 片偽彩框（微調 OneJev p≥0.877）
＋hybrid5 的 104 片灰階換入，只刪 78 片非「模組板破裂」句的灰階框；新框成因句沿用同圖多數句
（181）或 11/02 VLM 句（70）。結論：保留 R3 句的框、沿用同圖句都守不住 F1_TEXT
（hybrid5 為 0.92851），文字分的損失來自「新加灰階框的成因句」，不是刪掉 R3 框。
2026-11-15 官方回分（負面結果）：**opus_B_colourAdd147_minusLowVlmNoBlob_inherit_20261115.json**
hotspot 0.46735、F1_TIoU 0.76485、F1_TEXT 1.0，總分 0.835395 < 最佳。做法：最佳版＋147 片偽彩框
（同圖沿用成因句），再刪 293 片「微調 OneJev p<0.05 且手寫亮斑特徵 <30」的偽彩框。
反推被刪的 293 片命中率約 50–60%（損益點約 26%）→ **在偽彩域，OneJev 低分或看不到明顯亮斑，
都不能當作 manual-local 選片是誤報的證據**；不要再用這兩個訊號刪偽彩框。
附帶發現：147 片偽彩加框配同圖沿用句，F1_TEXT 仍為 1.0。
同批未評分候選：`opus_A1_colourAdd147_inherit_20261115.json`（只加偽彩框，依已回分數字推估
hotspot 約 0.525；若 F1_TEXT 維持 1.0，總分約 0.849）。

2026-10-22使用者回報：**manual_local15_text8287.json**。

| F1_TEXT | F1_TIoU | crack | hotspot | panel | 熱點片數 |
|---|---|---|---|---|---|
| **0.99035** | **0.75184** | 0.90360 | **0.46318** | 0.88874 | 1881（灰444／彩1437） |

hotspot比舊純模型0.43993提高0.02325。F1_TIoU與TEXT均為紀錄中最高；
panel尚低於舊Claude同類去重版0.89350，不能說所有單類指標都創新高。
加權總分依0.7/0.3計算0.823393，總分本身未由平台直接回報。

目前最佳定位完全由偵測器及分類器決定；VLM只選成因文字。
方法：舊Solar/CSD局部偵測權重，固定encoder，精確程序熱區灰／彩成對擴增，
續訓15輪，再用官方834場景五折OOF的9特徵Logistic判斷器。
門檻0.9192132234260088，輸出整片面板、去重後1881片。
本機入口outputs/submissions/best/manual_local15_text8287.json。
重現與限制見[重現文件](MANUAL_LOCAL_REPRODUCIBILITY_20261022.md)。

以下第2–9節保留截至2026-10-20的歷史分析；其中「目前」「待上傳」等
敘述不覆蓋本節新最佳，未驗分舊候選不再列為優先提交。

## 2. 管線

| 部分 | 目前做法 | 文件 |
|---|---|---|
| EO：面板＋crack | YOLO11s-seg 960，自 #1 起未變（crack 0.9036） | [`METHOD_REPORT_v7.md`](METHOD_REPORT_v7.md) |
| IR：偽彩色處理 | 200/696 張 test IR 是 INFERNO 偽彩色（train 為 0）→ 以色盤反查轉灰階 | 同上 |
| IR：面板幾何 | #25（v6a 移植增量 YOLO11s-seg）的多邊形，所有後續版本沿用 | [`METHOD_REPORT_v25.md`](METHOD_REPORT_v25.md) |
| IR：選哪些面板是 hotspot | 兩條線：(a) Claude 逐片看圖判斷（#29）；(b) AnyThermal 局部偵測＋面板判斷（純模型） | [`METHOD_REPORT_v29.md`](METHOD_REPORT_v29.md)、[`ANYTHERMAL_IMPROVEMENT_20261018.md`](ANYTHERMAL_IMPROVEMENT_20261018.md) |
| 後處理 | 同類重複物件去重（IoU≥0.9），保留熱點／面板雙胞胎 | `scripts/analysis/dedup_same_label.py` |
| 根因文字 | 視覺語言模型零樣本，逐個異常從 7 個成因群組的代表句中選一句 | `scripts/text/vlm_zeroshot_eval.py`、`scripts/text/text_candidate.py --mode vlm` |

## 3. 評分規則重點（官方 evaluation kit，`/tmp2/richard/README.md`）

- **F1_TIoU**：三類各自算 F1 再平均。重疊越完整分數越高（非 IoU≥0.5 門檻）；同一個 GT 上的多個預測只留最高一個，其餘記 0 仍計入分母 → 重複物件一定扣分（這就是去重 +0.008 的原因）。
- **F1_TEXT**：只看配對成功（同類、IoU≥0.5、一對一）的異常；每個取與其成因類別所有參考描述的最高 BERTScore（bert-base-chinese 第 8 層、rescale）；**各成因類別內平均，再跨類別取調和平均** = raw；F1_TEXT = (raw − 0.30) ÷ 0.40，限制在 0～1。任一成因類別沒有配對成功的 GT → F1_TEXT = 0。成因類別與參考描述不公開。
- 推論：每類只用一句固定句時，F1_TEXT 與框無關（所有固定句提交都是 0.69311），只有逐個異常選句才能提高。

## 4. 有效的方法（官方分數證實）

| 方法 | 效果 | 來源 |
|---|---|---|
| 偽彩色 IR 轉灰階 | panel 0.71 → 0.89、hotspot 0.007 → 0.19 | #6 → #7 |
| 跨圖移植合成（transplant），合成量加倍 | hotspot 0.22 → 0.35 | #20 → #25 |
| Claude 逐片看圖判斷 hotspot | hotspot +0.080（精確率約倍增） | #25 → #29 |
| 同類重複物件去重 | hotspot +0.017、panel +0.008 | #29 → 去重版 |
| 外部真實熱點（Solar＋CSD）＋偵測器 | 純模型 hotspot +0.032 | #25 → 10/17 |
| AnyThermal 只學外部局部熱點＋9 個低維相對特徵判斷 | 純模型 hotspot 0.440，接近人工判斷的 0.446 | 10/18 |
| **視覺語言模型逐個異常選根因句** | **F1_TEXT 0.693 → 0.880（總分 +0.053）** | 10/20 |

## 5. 無效或有害的方法（摘要）

| 方法 | 結果 |
|---|---|
| 面板分類器看影像（DINOv3、EfficientNet、JEFFNet、AnyThermal 線性探針、影像＋鄰居特徵） | train／本地驗證近乎完美，test 失效（#6、#9、#13、#15；影像特徵版 test 只選 118 片） |
| 域適應（AdaBN、DANN＋一致性＋熵） | 偽彩色域完全沒對齊 |
| 幾何增強、程序生成熱點、過多預測 | #26、#27、#23 都退步 |
| 灰階盲區補熱點（無模型投票、只靠局部亮度） | #30 退步，新增面板精確率約 11–16% |
| Afroz 外部資料、India 增量、XGBoost 判斷層 | 0.678、0.729、0.733，皆低於純模型 |
| 更大的模型（官方 baseline PRB-FPN 61M、YOLO11m/x） | baseline hotspot 0.207；大模型本地無差異 |
| 根因自由作文（Qwen3-VL） | F1_TEXT 0.666 < 固定句 0.693（#8） |
| 根因用梯度提升／few-shot 選句 | 訓練集代理分數最高，但 test 場景差太多（hotspot 配對 EO crack：train 48%、test 2%），梯度提升把 90% 選成旁路二極體；未上傳 |
| 多邊形貼合度後處理 | 保留集 IoU 已達 0.97，無改進空間 |

完整清單與數字：[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) 開頭的對照表、[`REMOVED_METHODS.md`](REMOVED_METHODS.md)。

## 6. 主要教訓

1. **本地指標幾乎都預測不了排行榜**：strict CV、壓力測試、合成色盤驗證都曾高分卻退步。可用的弱訊號只有「與 #29 的一致度」（與排行榜相關約 0.8）。
2. **test 有一個 train 沒有的域**：偽彩色圖（domain AUC 約 1.0）。模型越能看到影像細節，越容易學到 train 特有的捷徑；低維、同圖內相對的特徵比較穩。
3. **test 的場景組成也不同**：密集航拍、每圖多個熱點、很少有對應 EO crack。依 train 場景學的規則（包括文字選句的分類器）會外插失準；零樣本＋明確判斷依據比較穩。
4. **test 真熱點估計 ≥ 1000 片**（由 F1 = 2TP/(P+G) 反推）：#29 去重版 680 片偏保守（精確率約 55%、召回約 37%），AnyThermal 2126 片偏寬（約 32%／69%），兩者 F1 相近但只重疊 519 片。

## 7. 待上傳候選（`outputs/submissions/candidates/`，皆通過官方格式檢查）

| 優先 | 檔案 | 內容 | 預期 |
|---|---|---|---|
| 1 | `final_official_best_text_vlm.json` | 第 2 名的框＋視覺選句（hotspot 與 crack） | 總分約 0.787，可能成為新最佳 |
| 2 | `final_official_best_text_vlm_hot.json` | 同上但只改 hotspot 的 reason | 用來分開 hotspot／crack 選句的貢獻 |
| — | `final_official_best_text_rule_hot.json`、`..._rule_all.json` | 只用跨模態規則選句 | 已被視覺選句取代，低優先 |
| — | `final_official_anythermal_appearance_context*`、`..._spatial_*`、`..._crops_*` | 加入影像特徵的判斷層 | test 只選 118–174 片，不建議 |

## 8. 下一步

- 先上傳第 7 節優先 1；若成為新最佳，把它複製到 `uploaded/` 並記錄。
- 文字：視覺選句目前只用一個模型（8287）。可用多個模型投票（≥2 個同意才改句）降低誤判；`hotspot→電池片裂紋` 在 test 占 22%（train 4%），是最可疑的部分。
- hotspot：兩條線互補（高精確率 vs 高召回），可試「#29 去重版＋AnyThermal 獨有且分數最高的前 K 片」。
- 外部資料：東海 Drone（偽彩色、有標註，需 Roboflow 匯出）仍是最可能幫助 hotspot 的來源。

## 9. 文件索引

| 主題 | 文件 |
|---|---|
| 逐日紀錄 | [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) |
| 方法報告（各版最佳） | `METHOD_REPORT_v7` … [`METHOD_REPORT_v29.md`](METHOD_REPORT_v29.md) |
| AnyThermal 系列 | [`ANYTHERMAL_IMPROVEMENT_20261018.md`](ANYTHERMAL_IMPROVEMENT_20261018.md)、[`ANYTHERMAL_APPEARANCE_20261018.md`](ANYTHERMAL_APPEARANCE_20261018.md)、[`ANYTHERMAL_PANEL_CROPS_20261018.md`](ANYTHERMAL_PANEL_CROPS_20261018.md)、[`ANYTHERMAL_CANDIDATES_20261018.md`](ANYTHERMAL_CANDIDATES_20261018.md)、[`ANYTHERMAL_RESIDUAL_20261019.md`](ANYTHERMAL_RESIDUAL_20261019.md)、[`ANYTHERMAL_SEGMENTATION_20261020.md`](ANYTHERMAL_SEGMENTATION_20261020.md) |
| 外部資料 | [`EXTERNAL_DATA_RESEARCH_20261017.md`](EXTERNAL_DATA_RESEARCH_20261017.md)、[`EXTERNAL_THERMAL_DOMAIN_20261018.md`](EXTERNAL_THERMAL_DOMAIN_20261018.md) |
| 官方 baseline 評估 | [`OFFICIAL_BASELINE_REVIEW_20261018.md`](OFFICIAL_BASELINE_REVIEW_20261018.md) |
| 已移除方法 | [`REMOVED_METHODS.md`](REMOVED_METHODS.md) |
| 清理紀錄 | [`CLEANUP_20261019.md`](CLEANUP_20261019.md) |
| 程式索引 | [`../scripts/README.md`](../scripts/README.md) |
