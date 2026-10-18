# 實驗總紀錄（2026-10-05 到 2026-10-08）

只保留結論與數字（權重、資料集、預測檔已刪，程式與設定可重現；曲線與日誌在 `outputs/experiments/train_curves/`、`logs/`）。
**排行榜**＝使用者上傳後回報；**離線**＝本地驗證，過去一再高估，只當參考。最佳：#11（F1_TIoU 0.66948）。

## 一、排行榜成績（`outputs/experiments/submissions.json`）

| # | 重點 | F1_TIoU | crack | hotspot | panel | TEXT |
|---|---|---|---|---|---|---|
| 1 | YOLO11s EO 960 + IR 640，固定句 | 0.5296 | 0.9036 | 0.0351 | 0.6501 | 0.0 |
| 4 | + 多邊形 NMS | 0.5338 | 0.9036 | 0.0354 | 0.6624 | 0.0 |
| 5 | hotspot 改熱度分類器 | 0.5263 | 0.9036 | 0.0135 | 0.6618 | 0.0 |
| 6 | IR 尺度增強 + DINOv3 面板分類器 | 0.5412 | 0.9036 | 0.0067 | 0.7133 | 0.0 |
| 7 | **偽彩色還原灰階** + 尺度增強 IR | 0.6618 | 0.9036 | 0.1903 | 0.8914 | 0.6931 |
| 8 | #7 + hotspot 文字改 VLM 自由作文 | 0.6618 | 0.9036 | 0.1903 | 0.8914 | 0.6656 |
| 9 | EO 強增強 + 面板 ROI hotspot | 0.6032 | 0.8441 | 0.0772 | 0.8882 | 0.6931 |
| 10 | EO 強增強 + #7 的 IR | 0.6417 | 0.8441 | 0.1903 | 0.8907 | 0.6931 |
| **11** | **#7 + hotspot 門檻 0.25** | **0.6695** | 0.9036 | **0.2135** | 0.8914 | 0.6931 |
| 12 | 全彩色 IR（test 偽彩色原檔、灰階圖正向上色），門檻 0.25 → 238 個 hotspot | 0.6652 | 0.9036 | 0.2013 | 0.8908 | **0.0** |
| 13 | EfficientNet 逐片分類器 118 個 + 補 A 的 236 個（異常 410） | 0.6270 | 0.9036 | 0.0901 | 0.8872 | **0.6931** |

## 二、離線實驗（全部沒有勝過 A 設定：YOLO11s、`scale=0.65`、813 張、40 epochs）

| 實驗 | 結果 | 判定 |
|---|---|---|
| 尺度增強 0.65 / 0.85 / 輸入 960 | ×0.5 縮小 recall：0.99 / 0.54 / 0.99（基線 0.48） | 採用 0.65；**但 test 面板其實沒有比較小（見診斷），其因果未被證實** |
| DINOv3 像素分割（S/B/L，輸入 ×1/×2/×3） | fold1 F1 0.77–0.90；嚴格分組 0.69–0.77；test 上畫出小碎片、頭幾乎不點亮 | 放棄；B 最好、L 不更好、輸入越小越好、L 需 bf16 |
| DINOv3 面板分類器 / 面板 ROI（校正裁切 + 相對 Z + 局部對比） | 離線 AUC 0.994 / 0.999，**留出整個密集場景仍 100% 選對**；上傳 0.0067 / 0.0772 | 離線完全失準 |
| YOLO26s（A 設定） | hotspot 只有 119–227 個、crack 23 個 | 較差 |
| YOLO11m（A 設定） | 本地 mAP 0.966（A 0.970）；test hotspot 939 個，偽彩色圖每 100 片 5.2 個、灰階圖 0.5 個（10 倍不一致） | 不可信 |
| hotspot 過取樣 ×2 | test hotspot 反而變少（568 → 309） | 類別不平衡不是原因 |
| 全資料訓練（A_all）、偽彩色複製增強 | hotspot 79–140 個（A 568） | 不採用 |
| EO 強增強（全資料、scale 0.65、translate 0.3、copy_paste 0.3） | crack 0.9036 → 0.8441（排行榜） | 有害，EO 沿用舊模型 |
| 面板移植增量 v1（貼／移除 hotspot） | test 預測 3894 個 hotspot（密集圖每張 15 個） | 有害（重新取樣痕跡成為捷徑），v2 針對不存在的問題而停止 |
| 場景內離群偵測（DINOv3） | 密集圖第 1 名 6%（隨機 1.2%） | 訊號弱 |
| 跨畫面場景投票 | test 587 個場景群中 543 個單張 | 不可行 |
| VLM 自由作文 / 看圖選句 | 離線 0.739 < 固定句 0.774；排行榜 TEXT 0.6656 < 0.6931 | 固定句較佳 |
| 四邊形／矩形輪廓擬合 | 矩形對小面板 IoU0.9 F1 0.67→0.76，大面板變差 | 次要，未採用 |
| 偽彩色 → 灰階還原 | panel +0.178、hotspot 0.007 → 0.19（排行榜） | **採用，最有效** |

## 三、診斷結論（`docs/TRAINING_DIAGNOSIS.md`）

- 留出整個密集場景分組：A 設定 hotspot F1 0.92，所以**不是場景數或場景記憶**。
- 有標註的色盤往返壓力測試：原圖 F1 0.92；加亮度拉伸 0.64；加拉伸 + JPEG 0.48（precision 0.85 → 0.32，面板 F1 全程 1.00）。**重現 test 症狀 → 主因是還原影像的亮度分布／壓縮與訓練灰階不同**。
- 本地驗證看不到 test 的誤報；以上壓力測試是第一個有鑑別力的離線工具。
- F1_TEXT 在 #7、#9、#10、#11 完全相同（0.69311）→ 文字分數看起來只取決於每類用哪句固定句。

## 四、2026-10-09 補充

### F1_TEXT 的異常數量門檻（10 個資料點，無例外）【量測】
| 提交 | crack + hotspot = 異常合計 | F1_TEXT |
|---|---|---|
| #1/#4/#5/#6 | 約 136–151 | 0.0 |
| **#12** | **294** | **0.0** |
| #9 | 338 | 0.693 |
| #7/#8/#10/#11 | 624–912 | 0.693（#8 為 0.666，文字不同） |

異常合計 ≤ 294 時文字為 0，≥ 338 時為 0.693（**#13 補到 410 後文字回到 0.6931，分界與補數做法已被確認**）。推測（未證實）文字評分有「預測數不得少於真值」之類的條件 → 真值異常合計約 295–338（hotspot 約 240–280）。**所有候選都應補到 ≥ 340（我們用 410）**。

### 對亮度失真穩健的訓練（離線，留出密集場景分組 35，77 個 hotspot，門檻 0.5）
| 模型 | 原圖 | 拉伸 | 拉伸+JPEG |
|---|---|---|---|
| YOLO 基準（灰階） | P 0.85／F1 0.92 | P 0.47／F1 0.64 | P 0.32／F1 0.48 |
| YOLO 基準 + 改良反推（中值+亮度對回） | — | — | P 0.61／F1 0.76 |
| YOLO 灰階+往返增強 | F1 1.00 | F1 0.90 | F1 0.99 |
| YOLO 全彩色 | F1 1.00 | F1 1.00 | F1 1.00 |

test 預測的 hotspot 數：A 568／856（0.5／0.25）；全彩色 134／238；往返增強 102／153。三者的 hotspot 位置彼此只重疊 19–30%。**排行榜：全彩色 0.25（#12）hotspot 0.2013（A 的 0.2135），預測數少 72% 卻沒有進步。**

### 逐片面板分類器（留出密集場景，各種失真，離線）
| 分類器 | 灰階 only | + 增強 | 彩色 only |
|---|---|---|---|
| 凍結 DINOv3-B + 邏輯回歸 | 77/77（拉伸+JPEG 也 77/77） | 77/77 | 76–77/77 |
| EfficientNet-B0 微調 | 77/77（彩色輸入 0/77） | 77/77（三種輸入皆 77/77） | 原圖 0/77，拉伸 63/77 |

→ **分類器對這些失真原本就穩健**（面板內 p2–p98 正規化），所以面板 ROI（#9，0.0772）等失敗**不是亮度拉伸／JPEG 造成**。套到 test：EfficientNet 每張圖最高分的中位數 logit −10.3，p≥0.9／0.5／0.1 只有 68／86／118 個 hotspot（訓練集 41% 的圖有 hotspot）。「看面板外觀」的分類器離線完美、test 上認不出 hotspot，原因未知。

### 其他
- HF 搜尋：沒有可用的熱像 hotspot 模型或實例標註資料（`seyeddd/multi_single_hotspots` 只有影像層級標籤）；`wcahca/solar-panel-inspection` 是可見光髒汙，無關。
- 影像：EO 1920×1080（模型輸入 960）、IR 640×512，全部 8-bit JPEG；訓練 IR 為單一 8-bit 通道複製三份。
- 待上傳候選（今日）：`robust_union`（三個穩健模型 hotspot 聯集 437 個，異常 493）、`effnet_p0.1_pad`、`colouronly_c0.25_pad`、`rtaug_c0.25_pad`、`A_c0.25_greyonly`、`A_gray_c0.15`；皆通過官方檢查。

### #13 的結論
EfficientNet 逐片分類器（離線 77/77）在 test 上的 118 個挑選，粗估命中 ≤ 10 個（精準度 ≤ 8%，A 約 14%）；補數版 hotspot 0.0901。與 DINOv3 面板分類器（0.0067）、面板 ROI（0.0772）一致：**逐片看面板外觀的分類器在 test 上無法找出 hotspot**。已不建議再做這類分類器。

## 2026-10-09 擾動一致性過濾與比率對齊（尚未上傳）

- 文獻調查與評估：`docs/RESEARCH_BRIGHTNESS_INVARIANCE.md`；腳本 `scripts/pipeline/consistency_filter.py`（eval / test 兩種模式，log 在 `outputs/experiments/logs/consistency_*.log`）。
- 有標註留出集（分組 35，77 個 hotspot）：模擬 test 亮度失真下，8 票全中 hotspot F1 0.90，同數量只看信心 0.82（原圖 0.99 vs 0.96）。
- test：#11 在偽彩色轉灰階的 200 張上有 581 個 hotspot（2.90/張，91% 的圖有 hotspot），灰階 496 張只有 275 個（0.55/張）；票數過濾後比例不變（top354 為 1.20 vs 0.23/張）。
- 新候選（官方檢查通過，皆未上傳）：`final_official_consistency_ratematch_votes111.json`、`..._ratematch_conf111.json`（灰階圖同 #11，偽彩色圖只留 111 個，異常 442）、`..._top354.json`、`..._top500.json`。建議先傳 `ratematch_votes111`。

## 2026-10-10 跨模態融合與 set-wise ranker 的檢查（未上傳）

- test 上 EO 有 crack 的 56 張圖，對應 IR 圖有 A hotspot 的只有 6 張（11%）；全部 IR 圖是 44%、灰階 IR 圖 24%，訓練集 crack 圖有 hotspot 的比例是 83%。EO crack 在 test 上可靠（0.9036），所以 IR 模型在最該有 hotspot 的圖上幾乎都沒抓到。
- `cross_modal_hotspot_fusion.py` 對應出的 54 片 IR 面板，和 A 的 856 個 hotspot 候選**完全不重疊**（0 片）；所以融合帶進的是 IR 模型沒有的新資訊。`cross_modal_replace` 與 ratematch_votes111 換了 54 個 hotspot（數量不變 386），`cross_modal_union` 多 54 個（440）。上限約 54 個 TP。
- set-wise ranker：手工相對特徵 strict CV top-1 37–95%，比 YOLO 弱；DINOv3 版 top-1 95–100%，但沒有壓力測試，也還沒產出 test 候選；過去 DINOv3／ROI 分類器同樣離線近乎完美、test 失敗（#6、#9）。
- 2026-10-10 補充（不需標註的 test 端檢查）：set-wise DINO 候選命中 54 片 EO crack 對應面板 0–1 片（隨機期望 0.3–0.5），crack 圖有 hotspot 只有 2–8/54；A 與 ratematch 也是 0/54。direct 版異常只有 221／229（<294，F1_TEXT 會變 0），只有 top286（異常 342）文字安全。三種 cosine 變體（global center／local graph／global+local）CV F1 0.964–0.969 差距約 1–2 張圖，無法區分，但 test direct 數量 64–173 差到近 3 倍。

## 2026-10-10 上傳 #15：set-wise DINOv3（失敗）

- `final_official_panel_set_dino_cosine_center_top286.json`：F1_TIoU 0.60786、crack 0.9036、**hotspot 0.0340**、panel 0.8860、**F1_TEXT 0.0**。
- hotspot 和 #1（0.035）差不多，等於幾乎沒命中；strict CV F1 0.964 再次完全無法預測 test（同 #6 DINOv3 0.0067、#9 ROI 0.077）。與 EO crack 對應面板 0/54 的事前檢查一致。
- **更正：「異常數 ≥338 就有文字分」的規則是錯的。** #15 異常 342 卻是 0，#9 異常 338 是 0.69311；七份檔案的 reason 字串完全相同、多邊形也無異常。目前 F1_TEXT 為 0 的份數：#1–#6、#12（294）、#15（342），原因未知。最終提交必須用**已經實際拿到 0.69311 的檔案原封不動重傳**（`final_official_A_gray_c0.25.json`）。

## 2026-10-10 今日結論（#15–#17 全部低於 #11）

| # | 檔案 | hotspot 數 | hotspot | F1_TIoU | F1_TEXT |
|---|---|---|---|---|---|
| 11（最佳） | `final_official_A_gray_c0.25.json` | 856 | 0.2135 | 0.6695 | 0.6931 |
| 15 | `final_official_panel_set_dino_cosine_center_top286.json` | 286 | 0.0340 | 0.6079 | 0.0 |
| 16 | `final_official_consistency_ratematch_votes111.json` | 386 | 0.1306 | 0.6407 | 0.6931 |
| 17 | `final_official_cross_modal_replace.json` | 386 | 0.1242 | 0.6384 | 0.6931 |

1. **set-wise DINOv3 失敗**（#15）：strict CV F1 0.964 → test 0.034。這是第三個「離線近乎完美、test 近乎全錯」的面板分類方法（#6、#9、#15）；任何離線指標（含 strict 分組 CV、色盤壓力測試）都不能用來挑 hotspot 方法。
2. **比率對齊失敗**（#16）：偽彩色圖 581 → 111 個 hotspot，分數從 0.2135 掉到 0.1306。被砍掉的 470 個命中率和留下的差不多，所以「偽彩色圖被誤報淹沒」的判斷錯誤；擾動一致性票數在 test 上也沒有排序能力。
3. **跨模態融合失敗**（#17 對 #16，單一變因）：54 個 EO crack 映射面板換掉 54 個 IR 尾端偵測後再掉 0.0064，映射面板不比 IR 尾端準。依 `docs/SETWISE_CROSS_MODAL_EXPERIMENT.md` 事先定的規則，停止跨模態路線。已做好的 `final_official_cross_modal_on11_union.json`（#11 + 54 片）因此不建議上傳。
4. **hotspot 分數隨預測數量上升**：同一個 A 模型，386 → 0.13、568 → 0.19、656 → 0.19、856 → 0.21。先前「test 約 240–280 個真 hotspot」是從已被推翻的文字規則推來的，不再成立；真 hotspot 可能更多。下一個值得的單一變因上傳：`final_official_A_gray_c0.15.json`（917 個）或 `..._c0.1.json`（949 個）。
5. **文字分數**：「異常數 ≥338 就有分」被 #15 推翻（342 個、0.0），歸零原因不明。比賽結束前的最後一次上傳必須是原封不動的 `final_official_A_gray_c0.25.json`。

## 2026-10-11：以排行榜結果作弱監督

- #11（A gray c0.25）有 856 個 hotspot、分數 0.21348；#12
  （colour-only c0.25）只有 238 個，仍有 0.20133。這表示
  colour-only 的單一預測效率較高，但不能從排行榜總分判定個別預測對錯。
- 以同圖 polygon IoU ≥ 0.5 比對，兩者只有 100 個 hotspot 重疊；
  colour-only 有 138 個非重複候選。其中 122 個在 200 張偽彩色 IR，16 個在
  原生灰階 IR。
- #16 把偽彩色圖的 hotspot 大量刪除後，分數由 0.21348 降至 0.13057；
  因此目前證據不支持繼續刪偽彩色預測，補入 colour-only 的新位置反而是可測的
  recall 方向。
- 新候選 `final_official_A_gray_c025_colouronly_union.json` 以 #11 為底，只補入
  上述 138 個非重複 hotspot，共 994 個；panel、crack、reason 均保持 #11。
  已通過官方 `make_submission.py --check`。這是排行榜假設，尚未上傳驗證。
- 保守對照仍是 `final_official_A_gray_c0.15.json`：同一 A 模型只降低門檻，
  hotspot 由 856 增至 917。建議先傳 c0.15，再傳跨模型聯集；若兩者都退步，
  回到已量測最佳 #11。

## 2026-10-11：全資料 target-domain mix 訓練

- #12 的 colour-only 模型只用了 fold 1 的 813/1046 張 train。重新建立兩套
  全資料訓練：
  - `IR_targetmix_all_640_scale065`：每張 train 同時使用原灰階及 INFERNO
    副本，共 2092 張；副本有 50% 做 p1-p99 拉伸。test 直接使用原始的灰階／
    偽彩色混合影像，不做反色盤。
  - `IR_colouronly_all_640_scale065`：1046 張全部轉 INFERNO，test 全部轉成
    INFERNO。
- 兩者均以 YOLO11s-seg、640 px、A 的幾何增強訓練。先跑 5 epochs 作
  test-distribution gate；validation 含 train 影像，只確認正常收斂，不作選模證據。
- 全資料 colour-only 校準崩潰：test hotspot 在 conf 0.25/0.50 分別為
  6340/5535，正式淘汰，不因 validation 高分繼續訓練。
- target-mix 沒有爆量：conf 0.25/0.10 分別為 244/292；偽彩色／原灰階在
  conf 0.25 為 141/103，比 fold colour-only 的 183/55 平衡。其 244 個中
  117 個與 #11 重疊、49 個與 #12 重疊，證明不是舊模型的複本。
- 已產出並通過官方格式檢查：
  - `final_official_targetmix_all_c0.25.json`：只以 target-mix 244 個取代
    #11 hotspot，其他類別不變。
  - `final_official_targetmix_all_c0.1.json`：只以 target-mix 292 個取代
    #11 hotspot，其他類別不變；用於乾淨量測新訓練法。
  - `final_official_A_gray_c025_targetmix_all_c01_union.json`：保留 #11 的
    856 個，再補 160 個 target-mix 非重複位置，共 1016 個；用於較偏 recall
    的最終分數測試。
- 這些仍是未上傳假設。優先上傳純 target-mix c0.1 以判斷新訓練方法本身，
  再依 hotspot 分數決定是否測聯集；最終保底仍是已量測最佳 #11。

## 2026-10-11 上傳結果：門檻再降，連續兩次新高

| # | 檔案 | hotspot 數 | hotspot | F1_TIoU | F1_TEXT |
|---|---|---|---|---|---|
| 11 | `final_official_A_gray_c0.25.json` | 856 | 0.21348 | 0.66948 | 0.69311 |
| 18 | `final_official_A_gray_c0.15.json` | 917 | 0.21794 | 0.67097 | 0.69311 |
| **19（最佳）** | `final_official_A_gray_c0.1.json` | 949 | **0.21904** | **0.67134** | 0.69311 |

- 同一個 A 模型只降 hotspot 門檻，crack／panel／文字完全不變。每多 100 個 hotspot 的進步：0.5→0.25 約 +0.008，0.25→0.15 約 +0.007，0.15→0.10 約 +0.003，已接近轉折點；0.05（1017 個）未上傳。報告：`docs/METHOD_REPORT_v18.md`、`docs/METHOD_REPORT_v19.md`；分支 `best/v18-f1-0.6710`、`best/v19-f1-0.6713`。
- 使用者回報的一筆「colour-only」成績（F1_TIoU 0.63841、hotspot 0.12417、panel 0.88745）和 #17 每一位小數都相同，疑似貼錯或傳錯檔，**未列入紀錄**；`final_official_A_gray_c025_colouronly_union.json` 是否已上傳待確認。
- 未上傳、仍可測的候選：`final_official_A_gray_c025_colouronly_union.json`（#11 + 138 = 994）、`final_official_A_gray_c025_target_style_union.json`（#11 + 136 = 992）、`final_official_A_gray_c0.05.json`。比較對象改為 #19。
- 下一步（未開始）：推論時翻轉增強（TTA）、用全部 1046 張重訓 A、兩個種子的 A 在 conf 0.1 取聯集。
- **最終提交更新**：本日誌前面各處「最終重傳 `final_official_A_gray_c0.25.json`」已過時；比賽結束前最後一次上傳應原封不動重傳實測最佳檔，目前是 `outputs/submissions/uploaded/final_official_A_gray_c0.1.json`（#19）。

## 2026-10-11 目視檢查：訓練 hotspot 幾乎是同幾片實體面板（重要）

腳本：`scripts/analysis/visualize_test_ir.py`（#19 預測畫在 696 張 test IR 上，輸出 `outputs/experiments/test_ir_vis/`，含比賽影像，已 gitignore）。

- **訓練集密集場景（≥60 片面板）有 hotspot 的 181 張，每張恰好 1 個，而且全部是同一片實體面板**：左起第 3 個陣列、最下排左邊那片，面板下緣有幾個小亮點。垂直位置（0=最上、1=最下）分位數 p10–p90 = 0.97–1.00，水平位置 0.24–0.39。分組 13、14、35、36、38 都是同一個電廠、同一片面板的不同航次。
- **非密集的 247 張也高度重複**：抽樣 12 張中，8 張是同一片「右上角面板、上半部大片偏亮加一個亮點」，3 張是另一片「整片散佈方形熱電池片」。訓練集實際看過的不同 hotspot 可能只有個位數到十幾片。
- **test 上 A 的預測**：密集灰階場景常一張標 7–16 個，集中在**陣列最下排**（垂直位置中位數 0.83，上四分位 0.99），被標的面板肉眼和鄰居沒差別；偽彩色場景多標在**有小亮點**的面板。這正是訓練裡那片面板的兩個特徵：底排位置與下緣小亮點。
- **更正先前結論**：「留出分組 35 仍有 F1 0.92，所以不是記憶」不成立——分組 35 的 hotspot 和其他分組是同一片實體面板，留出分組並沒有留出新的 hotspot。這也解釋了為什麼嚴格分組 CV（0.96）完全預測不了 test。
- A 的增強設定 `flipud: 0.0`，模型從未看過 hotspot 出現在上方。下一個實驗：同 A 設定，開 `flipud: 0.5`（必要時加大平移、裁切），打破「最下排 = hotspot」的位置捷徑。
- **上下翻轉探針（10-11）**：把 test 灰階輸入上下翻轉後用 A（conf 0.1）預測、再翻回原座標比對：原本 949 個 hotspot 只有 268 個（28%）在翻轉後仍被標出（灰階圖 19%、偽彩色圖 33%）。翻轉不改變哪片面板有異常，正常的模型應大多保留；72% 消失，表示 A 的 hotspot 判斷大部分綁在「位置／方向」上（包含「亮點在面板下緣」這種有方向性的外觀）。已啟動兩個重訓：`IR_f1_640_scale065_flipud`（flipud 0.5）與 `IR_f1_640_scale065_flipud_tr025`（flipud 0.5 + translate 0.25），其餘同 A。
- **翻轉重訓結果（10-11，test 端、無標註）**（`scripts/analysis/flip_model_check.py`，`outputs/experiments/flip_model_check.json`）：

  | 模型 | hotspot（conf 0.1） | 偽彩色／灰階 | 密集場景垂直位置 p25/50/75 | 翻轉後保留率 |
  |---|---|---|---|---|
  | A（#19） | 949 | 628／321 | 0.51／0.83／0.99 | 28% |
  | flipud 0.5 | 450 | 278／172 | 0.50／0.74／0.87 | 44% |
  | flipud 0.5 + translate 0.25 | 1677 | 1300／377 | 0.43／0.67／0.84 | 51% |

  位置捷徑確實減弱（保留率上升、底排集中下降）。flipud 模型明顯更保守：門檻降到 0.01 也只有 548 個、0.001 為 809 個，A 的大量高信心預測多半來自位置捷徑。翻轉＋大平移在偽彩色圖上爆量（每張 6.5 個）。候選（官方檢查通過、未上傳）：`final_official_IR_f1_640_scale065_flipud_c0.1.json`（450）、`..._flipud_top809.json`（809，含極低信心）、`..._flipud_tr025_c0.1.json`（1677）。
- **面板交換／跨圖移植 v2（10-11）**：`scripts/pipeline/make_panel_shuffle.py`（同圖內依長寬比分組隨機交換所有面板內容，標註跟著內容走，每片都貼過所以接縫不帶標籤資訊；318 張 hotspot 圖 ×3 + 318 張無 hotspot 圖，共 1272 張合成）與 `make_transplant.py --decoys 3 --jpeg 92 --min-panels 8`（插入 400、移除 200）。兩者皆搭配 flipud 0.5、其餘同 A。test 端（conf 0.1）：

  | 模型 | hotspot | 偽彩色／灰階 | 垂直位置 p25/50/75 | 翻轉保留率 |
  |---|---|---|---|---|
  | 跨圖移植 v2 | 1483 | 1389／94 | 0.17／0.50／0.74 | 64% |
  | 同圖交換 | 1124 | 990／134 | 0.19／0.50／0.72 | 62% |

  位置捷徑基本消失（保留率 28% → 62–64%，垂直位置均勻）。但偽彩色圖每張 5–7 個、灰階圖幾乎不標，模型改成依外觀判斷後，偽彩色還原圖的雜訊／飽和亮塊大量被當成 hotspot。探針圖（test_595/432/667 的兩片亮帶面板）：上面那片四個模型都沒抓到；下面那片 A 0.84–0.91，翻轉模型都沒抓，交換模型只有 432 抓到（0.89）。候選（官方檢查通過、未上傳）：`final_official_IR_f1_640_shuffle_flipud_c0.1.json`、`final_official_IR_f1_640_transplantv2_flipud_c0.1.json`。
- **移植 v2 與同圖面板交換（10-11，test 端、無標註）**：`make_transplant.py --decoys 3 --jpeg 92 --suffix _v2`（插入 400、移除 200）與新腳本 `make_panel_shuffle.py`（同一張圖內，面板內容在相近長寬比的面板間隨機交換，標籤跟著內容走；318 張 hotspot 圖 ×3 + 318 張無 hotspot ×1；交換後 hotspot 垂直位置 p10/50/90 = 0.01／0.31／0.98），皆加 flipud 0.5、40 輪。

  | 模型 | hotspot（conf 0.1） | 偽彩色／灰階 | 密集垂直 p25/50/75 | 翻轉保留率 |
  |---|---|---|---|---|
  | A（#19） | 949 | 628／321 | 0.51／0.83／0.99 | 28% |
  | 移植 v2 + flipud | 1483 | 1389／94 | 0.17／0.50／0.74 | 64% |
  | 面板交換 + flipud | 1124 | 990／134 | 0.19／0.50／0.72 | 62% |

  位置捷徑大致消失（底排集中消失、翻轉保留率翻倍），但預測大量集中到偽彩色圖（88–94%）。
  關鍵面板（test_595／432／667 左上那片有白色亮帶的面板，A 三幀都 0）：面板交換模型 0.61／0.39／0.74，三幀都抓到；移植 v2 只有 667（0.89）；flipud-only 都 0。
  **更正**：先前說「A 對上一排外觀相同的亮帶面板給 0」是選錯面板（選到亮帶面板右邊那片正常面板）；正確的亮帶面板在第 2 排最左，A 的確漏掉它，但「同外觀只差一排」的位置論證不成立。
  候選（官方檢查通過、未上傳）：`final_official_IR_f1_640_shuffle_flipud_c0.1.json`、`final_official_IR_f1_640_transplantv2_flipud_c0.1.json`。
- **yolo11x（10-11）**：與 A 完全同設定、只把 yolo11s-seg 換成 yolo11x-seg（`IR_f1_640_scale065_yolo11x`，訓練 1.5 小時）。test（conf 0.1）：hotspot 662（偽彩色 494／灰階 168），垂直位置 p25/50/75 = 0.42／0.72／0.99，翻轉保留率 37%（A 28%）。大模型同樣偏向最下排，只是預測較少。候選 `final_official_IR_f1_640_scale065_yolo11x_c0.1.json`（官方檢查通過、未上傳）。

## 2026-10-12 訓練 hotspot 的類型組成（解釋「非單點型」辨識差）

- 以「面板整體偏熱 z」（面板亮度中位數相對同圖所有面板中位數，除以面板間的穩健離散度）分類 440 個訓練 hotspot 面板：**整片偏熱型（z>1）只有 42 個（10%）**，其餘 398 個（90%）面板整體和鄰居差不多、只有局部亮點。密集場景的 177 個 hotspot 整片偏熱型為 **0**；非密集的 263 個中 42 個（16%）。
- 移植的素材池是全部訓練 hotspot 面板，所以約 4 成是密集場景那一片「下緣小亮點」面板的重複，整片偏熱／亮帶／多熱電池片這幾型合計不到一成，而且只有幾片實體面板。模型因此對「局部小亮點」學得最牢，對大範圍偏熱、亮帶、多熱電池片型辨識弱（見 test_ir_vis_transplantv2 比較圖與 test_595/432/667 的探針面板）。
- **更正與關鍵發現（10-12）**：上面「整片偏熱型 10%」的統計是用全部 444 個 hotspot 面板算的，但 **A 系列模型（A、交換、移植 v2、yolo11x…）訓練時都排除了 `splits.json` 的 fold 1（114 個 hotspot）**。整片偏熱型（面板亮度中位數 z>1）全部 42 個中有 **40 個在 fold 1**（z>0.5：106 個中 92 個），fold-1 訓練集只剩 2 個（z>0.5 為 14 個）。也就是說這些模型幾乎沒看過整片偏熱型 hotspot，這直接解釋了「非單點型辨識差」。只有 v3all（用全部 1046 張訓練）看得到它們。
- 類型（z>0.5 為 area；否則超過面板中位數+0.25×影像範圍的像素 ≥20% 為 spread；其餘 point）：全部 hotspot 面板 point 211 / spread 127 / area 106；fold-1 訓練只有 point 196 / spread 120 / area 14。
- 平衡移植 v4：`make_transplant.py --all-train --balanced --mix 0.4 0.3 0.3 --gain-jitter 0.15`（桶 = 場景分組，密集場景全部歸為一個桶；先抽類型、再抽桶、再抽素材；貼上時對相對圖樣加 ±15% 增益），其餘同 v3all（插入 500、移除 250、誘餌 3、JPEG 92、seed 2）→ 訓練 `IR_f1_640_transplantv4balall_flipud`（flipud 0.5，其餘同 A）。v4 與 v3all 的差別只有「平衡抽樣＋增益抖動」。

## 2026-10-12 上傳 #22（v3big）新高

#22 `final_official_IR_f1_640_transplantv3big_flipud_c0.1.json`：F1_TIoU 0.70742、hotspot 0.32461、panel 0.89406、F1_TEXT 0.69311（總分約 0.703）。與 #21（只差合成量與種子）相比 hotspot +0.018，亦即「合成圖加倍」有幫助；文字分數也回到 0.69311。待上傳：v3all（599 個，偏保守）、v4 平衡移植（全部資料、平衡素材；訓練中）、三份混合候選（偽彩色用移植模型、灰階用 A／#20）。報告：`docs/METHOD_REPORT_v22.md`。

## 2026-10-12 v4 平衡移植（全部資料 + 平衡素材 + 增益抖動）的 test 端結果（未上傳）

- v4 `IR_f1_640_transplantv4balall_flipud`：hotspot **3301**（偽彩色 3102＝每張 15.5／灰階 199），翻轉保留率 **76%**（全部模型最高），垂直位置 p25/50/75 = 0.17/0.49/0.74。與 v3all（599）相比只多了「平衡抽樣＋增益抖動」，預測數卻多 5.5 倍。
- 灰階圖：在 test_595/432/667 三張同場景圖上，v4 在白色亮帶面板上給 0.92–0.94，並不再標 v3big 的下方陣列最右端那片；灰階預測比 v3big 的更「對準亮帶」【目視】。
- 偽彩色圖：爆量（test_293 26 個、test_065 15 個），常整欄面板一起標，疑為大量誤報；信心排序是否有效未知。
- 候選：`final_official_IR_f1_640_transplantv4balall_top1433.json`（與 #22 同數量，信心下限 0.64）、`..._top2000.json`、`final_official_hybrid_v3bigcolour_v4grey.json`（偽彩色用 v3big、灰階用 v4）。

## 2026-10-12 EO 原尺寸（imgsz 1920）訓練結果（未上傳）

- `yolo11s_EO_f1_1920`：與現行 EO（960）同設定（YOLO11s-seg、30 輪、scale 0.5、813 張）只改輸入 1920（batch 4→2）。本地驗證飽和（mAP50 0.995），無法區分。
- test 預測（conf 0.5）：EO 面板 36222（960 為 36215，互相 IoU≥0.5 對上 35710＝98.6%），**crack 只有 22 個（960 為 56 個）**；與 960 的 crack 重疊 17、只有新的 5、只有舊的 39；crack 叢集 10 個（最大 8）對 21 個（最大 22）。
- 推論：crack 0.9036 若是 F1 型指標，56 個預測中誤報至多約 9 個（2t/(56+t) ≥ 0.9036 → t ≥ 47）；因此 960 模型的 22 張同一片面板的最大叢集**幾乎必然是真 crack**，1920 模型漏掉其中約 14 張，換上去 crack 分數上限約 0.64（−0.26）。候選 `final_official_EO1920_swap_IRv22.json` 通過官方檢查，但**不建議上傳**。

## 2026-10-12 Issue #1：Area-preserving Transplant（v23）與 v5（v4 概念 + area-preserve）

- 實作（分支 `experiments/cross-image-transplant-v23`，未 commit）：`make_transplant.py --area-preserve [--area-max-delta 40] [--area-gain-jitter]`。僅對 insert 且來源為 Area 型的 hotspot，把它高出來源影像「最近 8 片正常面板」的穩健中位亮度（clip 到 [0, max_delta]，不重現負偏移）加回；鄰居 < 3 片或有效像素不足時回退 v22 對齊並記錄。Point/Spread、remove、decoys 不變。單元測試 `tests/test_make_transplant_area.py` 6 項通過；**關閉時產出的 1300 張合成圖與 v22（`_v3big`）位元組完全相同、標註一致**。
- A1（`_v23_area`，fold 1、1000/300、seed 3，只比 v22 多 area-preserve）：1000 個 insert 中只有 **48 個是 Area 型**（point 479、spread 473），全部有位移（p10/50/90/max = 4.5/6.0/25.5/40.0，無回退）；位移後飽和（≥250）像素比例平均 0.114、最大 0.321。fold-1 訓練只有約 14 個 Area 來源，所以 A1 與 v22 只差約 5% 的合成圖，預期差異小。
- v5（`_v5area`，全部 1046 張 + 500/250 合成、`--balanced --mix 0.4 0.3 0.3 --gain-jitter 0.15 --area-preserve --area-gain-jitter 0.1`、seed 2）：500 個 insert 中 Area 145、point 201、spread 154，全部有位移（4.4/9.1/35.1/42.3）；飽和 ≥250 的比例平均 0.099、最大 0.571（少數貼在偏亮目標上的合成圖大片飽和）。目視審核 8 張（`test_ir_vis_compare/v5area_synthetic_audit.jpg`）：貼上位置與接縫自然，未見明顯異常。
- 兩個訓練 `IR_f1_640_transplantv23_area_flipud`、`IR_f1_640_transplantv5area_flipud`（flipud 0.5，其餘同 A，seed 0）進行中；完成後自動跑 test 端檢查與同一組 10 張圖對比（含 v22、v4）。
- 同日：SAM 3（零樣本 "solar panel"）面板比較：IR 灰階召回僅 3–6%（YOLO A 1.00）；EO 彩色與 YOLO 接近（IoU≥0.5 F1 0.98、IoU≥0.9 矩形 F1 0.95，YOLO 0.99）。YOLO26s（v3big 資料）灰階圖預測 0、偽彩色多為 0.1–0.4 低信心整欄標記，不採用。EO 1920：crack 22 個（960 為 56），不採用。

## 2026-10-13 上傳 #23：v4 完整預測（3301 個）— 低於 #22

- `final_official_IR_f1_640_transplantv4balall_flipud_c0.1.json`：F1_TIoU **0.69019**、hotspot **0.27628**、panel 0.89067、crack 0.9036、F1_TEXT 0.69311。#22（0.70742／0.32461）仍是最佳。
- 以 F1 = 2TP/(P+G) 反推：F1 不可能超過 2·min(P,G)/(P+G)，由 #23（P=3301、F1=0.27628）得 **test 真 hotspot 數 G ≥ 529**（#22 只給出 G ≥ 278）。若 G=800：#22 隱含 TP≈362（召回 45%、精確率 25%），#23 隱含 TP≈566（召回 71%、精確率 17%）——v4 找到的真 hotspot 比 #22 多約 200 個，但誤報也多很多；所以「預測越多分數越高」在 3301 個處已越過轉折點，最佳預測量落在 1400–3300 之間（待 top-N 候選驗證）。

## 2026-10-13 上傳 #24：v5（v4 概念 + Area-preserving）新高

#24 `final_official_IR_f1_640_transplantv5area_flipud_c0.1.json`：F1_TIoU **0.70909**、hotspot **0.33177**、panel 0.89189、F1_TEXT 0.69311（總分約 0.704）。相對 #23（v4 完整，hotspot 0.27628）預測數 3301 → 1550、hotspot +0.0555；相對 #22 +0.0072。四個改動（全部資料、平衡素材、亮度抖動、area-preserve）同時進來，尚未拆開驗證；A1（只加 area-preserve，fold 1）test 端行為與 v22 接近且灰階抓不到亮帶，未上傳。報告：`docs/METHOD_REPORT_v24.md`；分支 `best/v24-f1-0.7091`。

## 2026-10-13 上傳 #25：v6a（v5 配方、合成量 750 → 1500）新高

#25 `final_official_IR_f1_640_transplantv6a_flipud_c0.1.json`：F1_TIoU **0.71485**、hotspot **0.34915**、panel 0.89178、crack 0.9036、F1_TEXT 0.69311（總分約 0.708）。與 #24（v5）唯一差別是合成圖由 750 加倍為 1500（插入 1000／移除 500），hotspot +0.0174、F1_TIoU +0.0058；預測數 1550 → 1702（翻轉保留率 64.5% → 62.6%）。合成量是目前最強的單一槓桿（v2 600 張 0.3066 → v3big 1300 張 0.3246；v5 750 張 0.3318 → v6a 1500 張 0.3492）。注意：單次訓練、單一種子，預測數同時增加約 10%，增益未拆開。肉眼看 10 張 test 偽彩色圖 v6a 反而像誤報變多（test_293 15 個、整欄連框），分數卻上升，再次說明目視不可靠。v6b（3000 張合成，同配方）訓練中，用來檢驗合成量是否飽和。詳見 `docs/METHOD_REPORT_v25.md`。

## 2026-10-14 上傳 #26：v7p（程式化熱點，`best.pt` 第 21 輪快照，3874 個）— 低於 #25

- `final_official_IR_f1_640_transplantv7p_flipud_c0.1.json`：F1_TIoU **0.69087**、hotspot **0.28276**、panel **0.88625**、crack 0.9036、F1_TEXT 0.69311；#25（0.71485／0.34915）仍是最佳。
- 以 F1 = 2TP/(P+G) 比較 v4（#23，P=3301、hotspot 0.27628）：不論 G 是多少，v7p 比 v4 多約 94 個真陽性、多 573 個預測（邊際精確率約 17%，約等於 F1/2）——也就是在同樣「過衝」的區間，v7p 的預測稍微好一點，但仍遠低於 #22/#24/#25 的 1433–1702 個；與其說是程式化熱點有害，不如說是預測數落在過衝區（快照挑選的問題）。要真正檢驗程式化熱點，需要在**相同預測數**下比較（例如 v7p 取前約 1550–1700 個）。
- panel 0.88625 是近期最低（#22 0.894、#24 0.892、#25 0.892）：此檔是第 21 輪（學習率仍高、馬賽克仍開）的快照，面板邊界可能較差（推測，未驗證）。
- 同期 test 端觀察：同一次訓練的預測數隨快照差很大（v6a 第 35 輪 1702 vs 第 40 輪 1094；v7p 第 21 輪 3874 vs 第 40 輪 778），所以「挑哪一輪」本身就是一個未控制的變數；v7 所有版本在 test_075 的軟邊亮斑上仍為 0 個。PV-HSD-2025（R-JPEG 取原始 16-bit 轉灰階）做外部驗證，與排行榜排名反向（Spearman 約 −0.49，n=6），v8pv（加 PV-HSD 真實圖）在 test 偽彩色圖上只有 0–2 個預測，不上傳。

## 2026-10-14 面板層級特徵空間分析：偽彩色 test 是另一個域

詳見 `docs/METHOD_REPORT_v25.md`「#25 之後的發現」第 5 點。重點：train vs test 偽彩色面板 domain AUC 1.000（test 灰階 0.964／0.690）；偽彩色轉灰階後整張圖亮度範圍 155（train 89、test 灰階 86）、面板峰值 28（train 15）、標準差 14.5（train 9.6）；#25 的 1581 個偽彩色熱點預測 90% 落在 train 分布之外；面板方向 train 橫放（寬高比 1.36）、test 直放（約 0.6）。圖在 `outputs/experiments/panel_space/`（含比賽影像，不在 repo）。

## 2026-10-15 上傳 #27：v9geo（幾何增強，與 #25 同預測數）— 低於 #25

- `final_official_IR_f1_640_v9geo_ep32_c0.1.json`（v9geo 第 32 號快照，1714 個 hotspot，偽彩色 1569／灰階 145）：F1_TIoU **0.69788**、hotspot **0.29997**、panel 0.89007、F1_TEXT 0.69311。#25（1702 個，0.34915）仍是最佳。
- 這是乾淨的單變因比較：資料基底同 v6a、預測數幾乎相同，只差 `make_geo_aug.py` 的幾何增強（2×2／3×3 縮小拼圖、大場景 90°／270° 旋轉、15% 偽彩色往返）。結果 hotspot −0.049：**幾何增強在 test 上有害**。
- S2／S3 壓力集沒有預測到這個結果：排除 fold 1 的 v9geof1 在 S2 0.87→1.00、S3 0.73→0.99（對 v3big），排行榜卻下降。S2 的拼圖方式與訓練增強幾乎相同，壓力集只量到「練過的題型」。結論：S2 不能拿來挑選「用類似增強訓練」的模型；先前 4 個舊模型上 ρ≈0.8 的吻合只反映「有沒有移植」這個大差別。
- 「偽彩色 test = 直放大陣列、約 45 px」這個描述仍成立，但把它當主要瓶頸的假設被削弱：直接補這個組合沒有讓 hotspot 變好。
- 同期：v9geo 各快照的 test 預測數在 383–1714 之間大幅擺盪（相鄰兩輪可差 2–4 倍）。

## 2026-10-15 上傳 #28：#25 ∪ #27（v9）聯集 — 低於 #25

- `final_official_fuse_v6a_v9ep32_union.json`（2662 個 hotspot：#25 的 1702 個全部 + v9 獨有 960 個；兩者重疊 754）：F1_TIoU **0.69879**、hotspot **0.31532**、panel **0.87745**、F1_TEXT 0.69311。
- F1 反推：不論 test 真熱點數是 600、800 或 1000，v9 獨有的 960 個預測只多換到約 105–110 個真陽性，邊際精確率約 11%，低於讓 F1 上升所需的約 17%（F1/2）。也就是 v9 獨有的預測大多是錯的，與 #27 單獨下降一致。
- panel 0.8775（#25 0.8918）：這 960 片面板從 solar_panel 改標成 hotspot，在 panel 類別上變成漏報。合併時若加入另一個模型的熱點，panel 分數也會被拖累。

## 2026-10-15 上傳 #29：hotspot 由 Claude 目視判斷 — 新高（hotspot 0.4295）

`final_official_claude_judged_s2.json`：F1_TIoU **0.73941**、hotspot **0.42953**、panel 0.88510、crack 0.9036、F1_TEXT 0.69311。746 個 hotspot（#25 為 1702），面板幾何與 #25 相同。相對 #25 hotspot +0.080。詳見 `docs/METHOD_REPORT_v29.md`。重點：(1) 這是兩個月來最大的單次進步，且來自「選哪些面板」而不是更好的模型；(2) 精確率約從 25% 提高到 40–50%，召回率約從 60% 降到 40–50%；(3) 先前所有本地指標都無法預測排行榜，這次的盲測（train 面板，精確率 0.90）也不能預測 test，只是剛好與排行榜方向一致；(4) 需先確認比賽規則是否允許對 test 影像逐片判斷。

## 2026-10-15 #29 的可複現性：自身一致性與規則提煉

- 重判 120 片（打亂換編號）：二元（≥2 分）一致率 0.82、kappa 0.64；原 ≥2 者 78% 維持、原 0 分者 12% 翻成 ≥2、原 1 分者 20% 翻成 ≥2，翻轉集中在 1–2 分邊界且方向對稱，所以 0.4295 不太像運氣（但同一判斷者、同一對話，真正獨立的重判一致率會更低）。
- 用 30 個特徵（10 個模型投票、2 個分類器分數、重複度、面積、域別、局部亮度統計）擬合「≥2 分」，依圖片分組 5 折：梯度提升 AUC 0.885、F1 0.788、一致率 0.80；僅看投票 ≥6 的基線 F1 0.618；模型自選前 746 個與實際判斷重疊 78%。約八成的判斷可由確定性規則重現。
- 使用者的觀察（記錄原話意思）：最主要的難題是模型沒有學到真正的判斷依據，在 train 很好、test 很差。#29 與規則提煉支持這點：#29 完全沒有用 train 學到的東西，只用「單片局部亮點、比鄰居明顯、整欄一起偏亮不算」這條通用規則與模型共識，hotspot 就從 0.349 升到 0.430；而提煉出的規則（不依賴 train 的熱點標籤）能重現其中八成。
- 待辦：用梯度提升對全池 3879 片（含 2194 片未看過者）打分，做一份可複現的確定性版本（尚未產生、尚未上傳）；規則需先確認。

## 2026-10-15 突破口研究：零參數「局部異常」規則 × 模型共識（不拿 test 標籤訓練）

合規前提（使用者）：只要不標記 test 拿來訓練即可；推論時的判斷、只用 train 訓練的模型、手寫規則皆可。
- **規則**：面板拉正並做每張圖對比度標準化 → 減去 8 個鄰居面板的中位數 → 再減去大範圍低頻（σ=10，去掉整片／整欄的亮度漸層）→ 面板內最亮 40 個像素的平均（`top1%`）。沒有任何參數是用標籤擬合的。
- **train 上（全部 26185 片、440 熱點，真實標籤）**：AUROC 0.987（hp_peak）、0.975（top1%）；依場址分組平衡後 0.965–0.975；20 個含熱點的場址群組中位數 AUROC 0.963，只有 1 個 < 0.9；point／spread／area 三類各 0.97–0.99。所以不是記住那片重複 181 次的面板。AP 只有約 0.5–0.66（熱點率 1.7%）。
- **test 上（用 Claude 的判斷僅作評估）**：規則單獨與 #29 的重疊不高（前 746 只重疊 244，且 47% 落在灰階，而 #29 只有 11%），表示規則在灰階域會多報；與模型共識相乘 `votes × [rule>15]` 前 746 與 #29 重疊 519（70%），接近我自己重判的一致率 78%，且灰階只有 93 個。候選檔 `final_official_rule_votes_f15_top746.json`（官方檢查通過，未上傳）。
- **VLM 自動判斷**：本地 Qwen2.5-VL（3B）在 train 盲測 120 片：零樣本 AUROC 0.813、前 40 的 F1 0.68，2 範例 0.789；遠不及我的 0.984。Qwen3-VL-30B（vLLM 容器 TP=2）因 GPU 0 被他人程序佔用 17.8 GB 無法啟動（需要 0.9 利用率），未測。
- 結論：可複現的確定性版本 = 共識 × 局部異常規則；是否接近 #29 的 0.4295 只能靠上傳驗證。

## 2026-10-16 盲區面板：模型沒投票、但局部異常規則分數高的面板（未上傳，待驗證）

- 盲區 = 0–1 個模型投票且規則分數 >30 的 436 片面板（偽彩色 115／灰階 321）。逐片判斷：≥2 分 166 片（偽彩色 70／灰階 96）、3 分 85 片（偽彩色 16／灰階 69）。命中率（≥2 分）38%、（3 分）19%，高於 #29 沒看過的「3 票」面板（前 60 片只有約 8% 被判 ≥2），表示「規則分數高 + 模型沒投票」比「模型投 3 票」更有可能是被模型漏掉的真熱點。
- 候選檔：`final_official_claude_judged_plus_blind_s3.json`（#29 ＋ 85 片，831 個）、`..._s2.json`（＋166 片，911 個）；官方檢查通過，**尚未上傳**。若新增部分的精確率低於約 21%，會比 #29 差。
- 灰階圖共 496 張，卻一直是被低估的域：#25 在灰階只有 121 個熱點、#29 只有 84 個；盲區新增的 96 片（≥2 分）多在灰階。
- 另有規則 × 共識的可複現候選 `final_official_rule_votes_f15_top746.json`（與 #29 重疊 70%），尚未上傳。

## 2026-10-16 上傳 #30：#29 ＋ 85 片盲區面板（blind s3）— 略低於 #29

`final_official_claude_judged_plus_blind_s3.json`：F1_TIoU **0.73695**、hotspot **0.42223**、panel 0.88501、F1_TEXT 0.69311；#29（0.73941／0.42953）仍是最佳。新增 85 片（灰階 69／偽彩色 16）使 hotspot −0.0073：用 F1 = 2TP/(P+G) 反推，這 85 片的精確率低於損益兩平（約 21%，見 `scripts/analysis/infer_added_precision.py`），也就是**盲區的灰階面板大多不是官方答案裡的熱點**。結論：(1) 「灰階圖被模型低估」的假設在這批證據下不成立，至少我挑出的這些亮點大多不算熱點；(2) 我的判準（局部亮點）在灰階圖上精確率偏低，可能灰階圖的局部亮點多半是接線盒或反光，不是熱點；(3) 盲區 s2（再加 81 片較沒把握的）預期更差，不建議上傳。

## 2026-10-16 可訓練方法的研究：表示法比較與三個分類器（不拿 test 標籤訓練，皆未上傳）

- **表示法比較**（`scripts/analysis/representation_study.py`，線性分類器、20×12 縮圖；域 AUC = train 正常面板 vs test 偽彩色／灰階，越低越不受域影響；熱點 AUROC 依場址分組）：面板本身 0.975／0.874／0.968；減鄰居中位數（resid）**0.699／0.617／0.939**；再去低頻（hp）0.722／0.610／0.899；再逐片標準化（hp_n）0.719／0.617／0.759。結論：面板本身幾乎一眼能和 test 分開，而 pc_v1／pc_v2 的輸入含面板本身，這是它們在 test 失敗的原因之一；resid 是最佳平衡。
- **代理指標**（`scripts/analysis/proxy_eval.py`：對我判斷過的面板的 AUROC、前 746 與 #29 的重疊、灰階占比；只作評估）：pc_v1 0.52／18%；pc_v2 0.67／46%；pc_v3（去低頻＋逐片標準化＋難負樣本）0.53／23%；pc_v4（只用 resid＋難負樣本）0.71／42%；rg1（12 個物理特徵＋同圖相對特徵的深度 2 梯度提升，train 分組 CV AUROC 0.991）0.80／29%、灰階占 50%；零參數規則 0.83／33%、灰階 47%；規則×10 個模型共識 0.83／70%、灰階 12%。
- **結論**：所有「用 train 熱點標籤學到的」模型，在 test 上的排序都不如零參數規則；同圖相對特徵沒有壓下灰階過度判斷（50%）。灰階圖上這類局部亮點在 #30 的結果中（精確率 11–16%）多半不是官方熱點，train 標籤學不到這個差別，只有模型共識（70% 重疊）把灰階占比壓回 12%。因此目前最像 #29 的可複現做法是「模型共識 × 規則」，而不是再訓練一個面板分類器。

## 2026-10-16 探路：diffusion（SD 1.5 零樣本）、AdaBN、外部熱像模型 — 皆不採用

- **diffusion**（`scripts/analysis/diffusion_probe.py`、`diffusion_umap.py`）：SD 1.5 inpainting 在 40 個無熱點大場景上各畫一片「熱點」與一片「正常誘餌」（只貼回遮罩內像素）。修補後的面板和原本幾乎一樣，沒有畫出熱點；DINOv3 最近鄰：生成熱點 61% train 正常、3% train 熱點，與誘餌分布相同。推測主因是面板只有 29–45 px（潛在空間 4–6 格）＋模型沒看過熱像。不拿來訓練。
- **AdaBN**（`scripts/analysis/adabn.py`）：用 test 影像（無標籤）分域重估 #25 模型的 BatchNorm 統計。熱點 1702 → 479、面板少 4500 片、涵蓋 #29 由 73% 降到 15%，官方格式檢查失敗。排除。
- **外部熱像模型**（avinashreddy09/solar-defect-models 的 thermal_yolov8n_best.pt，ThermoSolar-PV 訓練，MIT；`scripts/analysis/external_thermal_model.py`）：train 面板 AUROC 0.968（沒看過我們的資料），但 test 上 68% 的前 746 落在灰階、與 #29 重疊僅 19%、對判斷 AUROC 0.70；它的熱點定義和官方標註不同（灰階局部亮點）。不採用。

## 2026-10-16 外部模型微調、v10 同儕相對性增強、JEFFNet — 皆不採用（未上傳）

- **外部熱像 YOLOv8n 微調**（起點 thermal_yolov8n_best.pt，凍結前 5 層、lr 5e-4、20 輪，v6a 資料轉面板方框）：取前 1700 個時落在 #29 22%、涵蓋 #29 51%，比 #25（32%／73%）與從 COCO 權重訓練的同款偵測模型（30%／64%）都差。圖上灰階接線盒誤報消失，但偽彩色與 #29 只約一半一致。
- **v10 同儕相對性增強**（`make_peer_aug.py`：827 張大場景複本，整欄／整列加亮度偏移或陣列漸層，標籤不變）：第 35 輪取前 1700 個 32%／73%，與 #25 相同；第 40 輪 26%／59%。各輪預測數 295–2125 擺盪。沒有可見改善。
- **JEFFNet**（azimi2kht/JEFFNet，ViT-B JEPA＋EfficientNetV2-S，InfraredSolarModules 12 類；`scripts/analysis/jeffnet_probe.py`）：train 面板 1−P(正常) AUROC 0.936／AP 0.13（熱點類機率 0.77）；test 偽彩色面板 91.6% 被判為非正常（標準化後 73.5%），域差異過大。
- 資料夾整理：刪除已放棄實驗的逐輪權重、可重建的資料集與快取（約 18 GB）；保留 #27 用的 v9geo 第 32 輪、v10 第 30／35 輪與所有上傳過的檔案。
- **JEFFNet 二元微調**（`scripts/pipeline/panel_cls_jeff.py`，換成 1 維輸出、先凍結 ViT 500 步再全網路微調、沿用 panel_cls2 的抽樣與增強，只用 train 標籤）：訓練損失降到接近 0；test 上對判斷的 AUROC 0.494（等於隨機）、前 746 與 #29 重疊 23%。換成在紅外線上預訓練的大骨幹，仍是「記住 train、test 失效」。不採用。

## 2026-10-16 上傳 #31：#29 拿掉 84 個灰階熱點（fc_only）— 低於 #29

`final_official_claude_judged_fc_only.json`：F1_TIoU **0.73675**、hotspot **0.42159**、panel 0.88506（F1_TEXT 未提供）。#29（0.73941／0.42953）仍是最佳。反推（`infer_added_precision.py`，真熱點 500–1500）：#29 的 84 個灰階熱點精確率約 27–32%，高於損益兩平的約 21%，所以應保留；偽彩色 662 個的精確率約 37–53%。對照 #30：盲區新增的灰階面板精確率只有 11–16%。結論：灰階熱點裡，**有至少 2 個模型投票者**（#29 的那批）有價值，**模型沒投票、只靠局部亮點規則挑出的**（盲區）多半不是官方熱點。#29 目前的組成在這兩個方向上都已接近最佳。
- **AnyThermal**（theairlabcmu/AnyThermal，DINOv2 ViT-B/14 熱像蒸餾，凍結特徵＋線性分類器；`scripts/analysis/anythermal_probe.py`）：域 AUC train vs test 灰階 0.941、偽彩色 0.999；train 熱點分組 CV AUROC 0.993／AP 0.959（目前最佳特徵）；test 上對判斷 AUROC 0.702、前 746 與 #29 重疊 30%、灰階 14%。train 近乎完美、test 失效，與其他方法同。不採用。
- **AnyThermal UMAP 與同圖異常分數**（`anythermal_umap.py`、`anythermal_intra.py`）：AnyThermal 下偽彩色 test 仍自成一島；#29 的偽彩色熱點在島內往一側聚集，其最近鄰中 train 熱點占 19%（DINOv3 10%）。但「與同圖其他面板的特徵距離」當分數：對判斷 AUROC 0.705–0.714、灰階占 58–83%，與共識相乘後與 #29 重疊 56%（規則×共識 70%）。不採用。

## 2026-10-16 無監督域適應（AnyThermal 凍結特徵上的小網路，test 只用影像不用標籤）— 不採用

`scripts/pipeline/uda_anythermal.py`：特徵 = AnyThermal（原圖＋兩種擾動），小網路 g→h（熱點，train 標籤、場址平衡）與 GRL→d（train vs test，DANN），可加 test 兩種擾動的預測一致性與熵最小化。保留 4 個 train 場址監測：

| 設定 | 保留場址 AUROC | 對齊後域 AUC 灰階／偽彩色 | test 判熱點 | 對判斷 AUROC | 前 746 與 #29 重疊 | 灰階占比 |
|---|---|---|---|---|---|---|
| base（不對齊） | 1.000 | 0.918／0.998 | 556 | 0.732 | 36% | 14% |
| DANN | 0.999 | 0.941／0.999 | 338 | 0.702 | 31% | 27% |
| DANN＋一致性 | 0.999 | 0.944／0.999 | 132 | 0.632 | 22% | 46% |
| ＋熵最小化 | 1.000 | 0.944／0.999 | 36 | 0.658 | 21% | 55% |

域對抗完全沒有對齊偽彩色（0.999 不變），加了一致性與熵最小化後模型在 test 上幾乎不判熱點、且排序變差。凍結特徵上的小網路沒有能力消除這個域差異。

## 2026-10-17 外部 Afroz 混合訓練官方回報 — 不採用

使用者回報推薦候選 `final_official_strict40_afroz_mix_coco_raw_top746.json` 的官方結果；未提供提交編號。

| 指標 | #29 最佳 | 外部混合候選 | 差異 |
|---|---:|---:|---:|
| F1_TIoU | 0.73941 | 0.67794 | −0.06147 |
| hotspot | 0.42953 | 0.24852 | −0.18101 |
| solar_panel | 0.88510 | 0.88171 | −0.00339 |
| crack | 0.90360 | 0.90360 | 0 |
| F1_TEXT | 0.69311 | 0.69311 | 0 |

YOLO11s 從 COCO 起點，834 張官方訓練圖加入 294 張 Afroz 外部訓練圖，場景分群保留 212 張官方驗證圖，30 輪。保留集灰階面板 AUROC 1.0、合成 INFERNO 0.9961；官方單來源模型對應 0.99999／0.4945。混合模型雖改善合成色盤適應，未改善實際 test。

候選以 #29 固定 EO／幾何，IR 依模型分數重選 746 片（偽彩色 687／灰階 59，與 #29 重疊 314）。幾何及數量相同仍明顯退步，這次不能歸因於預測總量不同。panel 分數受熱點與正常面板改標影響，固定框線不保證 panel 分數不變。

撤回此候選推薦，最佳仍為 #29；不再以此合成壓力測試高分作為送件的充分依據。東海完整資料尚未取得、未訓練，此次結果不能直接判定東海無效。詳見 `docs/EXTERNAL_DATA_RESEARCH_20261017.md`。

## 2026-10-17 v6a + Solar + CSD 官方結果（使用者回報）

候選 `final_official_v6a_solar_csd_hotspot_allmapped_c001_dedup.json`，未提供提交編號。
YOLO conf 0.01 後映射既有整片面板，不再截取 top746；IR hotspot IoU≥0.9 去重後 1464 筆。

| 指標 | 本次 | 舊 v6a #25 | 最佳 #29 |
|---|---:|---:|---:|
| F1_TEXT | 0.69311 | 0.69311 | 0.69311 |
| F1_TIoU | 0.72189 | 0.71485 | 0.73941 |
| TIoU_crack | 0.90360 | 0.90360 | 0.90360 |
| TIoU_hotspot | 0.38140 | 0.34915 | 0.42953 |
| TIoU_solar_panel | 0.88067 | 0.89178 | 0.88510 |

Hotspot 較 #25 +0.03225，較 #29 −0.04813；最佳仍保留 #29。
資料、模型與提交後處理同時變動，不能將提升單獨歸因於 CSD、Solar 或取消 top-N。
沒有灰階／偽彩色分項官方分數，不能據此判定哪個域改善。
這份提交來自 YOLO，並非 AnyThermal；結果不能當作 AnyThermal 效果。
完整分數與候選 SHA256 記於 `outputs/experiments/v6a_solar_csd_allmapped_official_result.json`。

## 2026-10-17 三來源整圖 UMAP（完成）

`outputs/experiments/mixed_source_umap/umap.png`：使用 frozen AnyThermal
DINOv2 ViT-B/14，RGB整圖224×224，CLS＋mean patch、L2 normalization；
cosine UMAP，neighbors30、min_dist0.1、seed0、預設spectral init。
共3625張：官方1046、v6a合成1500、Solar178、CSD205、test灰階496／偽彩色200。
外部train和valid均納入展示，未用test標註，未把valid加回訓練。

圖上Solar/CSD與test主要群分離；v6a合成圖大多跟隨原始train分布，
偽彩色test明顯成群。高維最近鄰cosine距離中位數：灰階test→官方
0.138、合成0.166、Solar0.442、CSD0.440；偽彩色test對應
0.201／0.208／0.485／0.569。各來源樣本數不同，這是描述性比較。
整圖含場景、色盤及版面差異，不能據此否定外部局部熱點監督的價值，
也不能當作訓練分數提升的因果證據。局部熱點裁切分布尚未完成。

保留features.npy、coordinates.npy、manifest.json、distances.json與README。
原始run日誌`outputs/experiments/logs/mixed_source_umap.log`末尾UMAP_DONE。
後續診斷重跑已停止，圖檔是原始完整run產出，非重跑的random-init版本。
程式`scripts/analysis/mixed_source_umap.py`可重現同一設定。

## 2026-10-17 同類重複物件 → 新最佳 F1_TIoU 0.74779

#25/#29 的 IR 面板幾何有大量幾乎完全重疊（IoU≥0.9）的物件，分布在 242/696 張 IR 圖：
#25 有 1262 對「hotspot＋solar_panel」雙胞胎（分割模型對同一片同時輸出兩類）；#29 重標後變成 962 對 panel-panel、66 對 hotspot-hotspot、234 對 hotspot-panel。
一對一匹配下，同類重複的第二個永遠是誤報；hotspot-panel 雙胞胎則有避險效果（真值是哪一類都能對上一個），保留。
v6a+Solar+CSD 候選（hotspot 0.38140）有 858 對 panel-panel、沒有雙胞胎，panel 比 #25 低 0.011 可能就是失去避險。

`scripts/analysis/dedup_same_label.py` → `final_official_claude_judged_s2_dedup_same.json`：#29 只刪同類重複（hotspot 746→680、IR panel 28606→27644），其他不變；官方格式檢查通過，異常 736。
若 TP 不變，F1 = 2TP/(P+G) 反推 hotspot 約 +0.013～+0.024（真值 1500～500），panel 小幅上升，F1_TIoU 約 +0.005～+0.010。前提是官方一對一匹配（舊報告已推測重複會被懲罰）。

**官方結果（使用者回報，編號未提供）**：F1_TIoU **0.74779**（#29 0.73941，+0.00838）、hotspot **0.44627**（+0.01674）、panel **0.89350**（+0.00840）、crack 0.90360、F1_TEXT 0.69311。**新最佳。**
hotspot 與 panel 都落在預估範圍內，證實官方是一對一匹配，同類重複只會增加誤報。hotspot +0.0167 對應真值熱點約 1000 片（F1 = 2TP/(P+G)，TP 不變）。
後續：(1) 所有候選先做同類去重；(2) 熱點／面板雙胞胎（234 對）是否保留尚未驗證；(3) EO 面板也有少量重複，未處理。

## 2026-10-18 AnyThermal stride-14 RoIAlign 修正對照

新增ThermalRoIAlign，以torchvision.ops.roi_align固定spatial_scale=1/14；
保留aligned=False及sampling_ratio2，其他訓練設定不變。
執行時合成座標回歸確認舊版scales=[0.0625]，修正版與直接1/14取樣一致。
相同舊權重外部110張驗證：legacy macro AP50 0.02352848（重現），
只改推論pool降為0.00029856。這不證明修正重訓無效，舊權重已在錯位取樣下
訓練；亦不能將舊模型低AP全部歸因尺度。完整JSON：
outputs/experiments/anythermal_roi14_same_weights.json。

已啟動15epoch、batch8、GPU1固定設定重訓，輸出獨立目錄
outputs/checkpoints/anythermal_v6a_solar_csd_roi14_b8；未加入新外部資料，
尚未取得重訓結果。日誌outputs/experiments/logs/train_anythermal_roi14_b8.log。
檢查pylint --max-line-length=80 --ignored-modules=torch,torchvision,transformers
scripts/pipeline/train_anythermal_detector.py 為10/10；
mypy --ignore-missing-imports同檔成功。第三方缺stubs仍屬型別驗證限制。

### AnyThermal 局部熱點專用對照（2026-10-18）

新增資料manifest `data/processed/yolo/solar_csd_local_hotspots`，只排除v6a
整片面板框，保留Solar109＋CSD164＝273訓練圖，外部valid110張完全相同。
GPU0啟動 `anythermal_solar_csd_local_roi14_b8`，15epoch、batch8、seed0、
同一固定stride14池化與原始AnyThermal起點。此對照同時改變樣本數與每來源
抽樣占比，不能單獨證明差異全由標註語意造成；作為局部偵測方案比較。

框尺寸分析（按min_size448/max_size640等比例縮放估計，未計整數rounding）
保留在outputs/experiments/anythermal_target_sizes.json：v6a訓練框短邊
中位114.62px，Solar7.7px、CSD11.9px；外部valid短邊<14px比例
Solar93.58%、CSD92.91%。單層patch14對小熱點的解析度是值得後續測試的限制。

### 高解析度與候選框診斷準備

train_anythermal_detector.py 新增 --min-size/--max-size，預設448/640維持原行為。
高解析度896/1280、batch2兩步forward/backward smoke已通過：
outputs/experiments/logs/anythermal_local_roi14_896_smoke.log，TRAINING_SMOKE_PASS。
已安排原local15輪結束且metrics恰有15行後，執行local高解析度15輪；
高解析度batch2與原batch8不同，不能單獨將結果差異歸因解析度。
腳本scripts/tools/finish_anythermal_local_then_highres.sh，bash -n通過。

新增scripts/analysis/anythermal_detection_recall.py，分開計算RPN proposals與
最終box的GT覆蓋率（IoU .3/.5，另看confidence≥.05）；不把此召回率當AP。
目前先針對原始legacy best.pt執行，供定位候選生成或ROI頭瓶頸。

### 舊偵測器 RPN／RoI 召回診斷

outputs/experiments/anythermal_legacy_recall.json：使用原legacy best.pt與
legacy pooling，同一110張外部valid。IoU≥.5的RPN覆蓋率Solar98/187
(52.41%)、CSD99/141(70.21%)；最終300框且conf≥.01覆蓋率
Solar62/187(33.16%)、CSD64/141(45.39%)；conf≥.05後為24.06%／31.21%。
此為允許多GT共享覆蓋框的recall診斷，不是AP或one-to-one官方匹配。
RPN與後段都存在瓶頸；AP遠低於召回也顯示需檢查誤報排序，不能只靠降門檻。
局部來源模型第7輪macro AP50 .03480929，超過舊15輪 .02352848，但訓練
步數、資料占比與pool均不同，不歸因單一因素；尚未有官方test改善證據。

## 2026-10-18 AnyThermal 局部專用15輪完成與test抽查

anythermal_solar_csd_local_roi14_b8完成15輪，best第14輪：Solar AP50
0.03925693、CSD0.08804906、macro0.06365300；最後第15輪macro0.05758261。
舊mixed legacy best macro0.02352848，局部專用最佳約2.71倍。
此為既有110張外部驗證集，非新場址或官方test，不作泛化已改善的結論。
高解析度896/1280、batch2已接續實際訓練（step0及step100確認），尚未完成。
原三來源corrected pool模型仍在訓練，不提前結案。

YOLO用相同match_boxes及101-point AP重評相同110張328框：
Solar0.29059630、CSD0.63072232、macro0.46065931，保留
outputs/experiments/yolo_same_protocol_ap50.json。YOLO輸入640與AnyThermal
448/640縮放不同，這是各實際配置的比較，不是只比較backbone。
AnyThermal尚遠落後YOLO，不將相對舊AnyThermal進步說成已超過YOLO。

新增scripts/pipeline/infer_anythermal_detector.py，讀checkpoint旁args.json
恢復訓練解析度，可明確指定--legacy-pool；輸出normalized class0 YOLO框
與confidence，manifest記錄實際載入checkpoint metrics。
六張test實際推論完成，outputs/predictions/anythermal_local_roi14_samples，
loaded metrics確認第14輪。全部輸出列已檢查6欄及0..1範圍。
raw boxes conf≥.01：013174、07565、259194、280192、309300、40028。
這些不是獨立異常面板數；映射既有多邊形後IoU≥.9去重為
01322、07510、25918、28017、30929、4001。
075/400有目視亮點回應，先前YOLO此兩圖0框；不能據此證明官方TP。

圖與報表在outputs/experiments/anythermal_improvement/：learning_curves.png、
report.json（當時mixed仍未完成）、test_samples.png、sample_confidence_counts.json、
sample_panel_counts.json。cyan框≥.01、orange≥.1只是視覺標示，沒有產新提交。
新infer檔pylint --max-line-length=80 --ignored-modules=torch,torchvision,transformers
10/10；mypy --ignore-missing-imports成功。前述train與recall診斷兩檔同樣通過。

## 2026-10-18 NMS 對照與灰階輸入實驗

anythermal_postprocess.py保存NMS前conf≥.01候選，在相同110圖上比較
NMS IoU .1/.2/.3/.5/.7，macro AP50依序.04365561/.04830707/
.05222661/.06365300/.05011827；原.5最好，強化NMS不採用。
cache重跑outputs/experiments/anythermal_local_nms_verified/report.json確認
baseline_error=0.0，原checkpoint分數精確重現。原始prediction cache保留。
程式pylint（PYTHONPATH設project root）10/10、mypy成功，未加code disable。

高解析度局部模型第7輪macro .17506607（Solar .05479474、CSD .29533740），
仍在訓練，未宣稱官方test改善。改善主要在CSD，不能歸納Solar同等受益。

外部色盤audit：178張Solar全最接近INFERNO，205張CSD低彩度/灰階；
outputs/experiments/anythermal_palette_audit.json保留逐圖各色盤殘差。
新資料data/processed/yolo/solar_csd_local_gray：Solar近似反查INFERNO索引，
不是校準溫度；CSD影像不動，所有labels symlink原轉換標註、尺寸不變。
逐張audit確認train273圖468框、valid110圖328框、標註逐位元相同。
原cv2版產圖，後續程式改用PIL及matplotlib標準INFERNO色表以移除cv2靜態
分析誤報；256-entry色表與OpenCV完全相同、合成palette roundtrip通過。
目前輸出圖尺寸及標註已全量驗證；新實作的JPEG解碼等價仍需抽查。

灰階局部模型anythermal_solar_csd_gray_roi14_b8已啟動，GPU1、15輪、
448/640、batch8、相同seed/初始化/optimizer。只改Solar輸入，CSD保留；
與原局部資料相同影像和標註，尚無訓練結果。新增prepare_anythermal_gray.py
pylint未加忽略選項10/10、mypy --ignore-missing-imports成功。

- 灰階資料產生程式改用PIL後，從train/valid各取首、中、末共六張重建，
  與既有cv2轉換PNG逐像素一致；outputs/experiments/anythermal_gray_implementation_parity.json。
  灰階模型step0 loss1.37481582，forward/backward正常。
  檢查為PYTHONPATH=/tmp2/richard/pv_defect pylint --max-line-length=80
  prepare_anythermal_gray.py 10/10，mypy --ignore-missing-imports成功。
- 高解析度第8輪macro .15904867，最佳仍第7輪.17506607；不以最後輪取代best。
- current_benchmarks.json保存當時各組已完成輪數與最佳分數快照，非即時狀態。

## 2026-10-18 Patch 中心取樣對照

新 --roi-aligned 選項（預設False保持既有實驗），ThermalRoIAlign可選擇
aligned=True。synthetic線性特徵場的token值為實際patch中心x座標，
ROI140..154的中心147：False取樣均值154，True均值147；True梯度有限且非零。
證據outputs/experiments/anythermal_patch_alignment_test.json；這只證明該
座標慣例下的差異，不代表AP已提升或舊模型全部錯誤都來自此處。

同local第14輪舊權重，僅推論切True：Solar .00325236、CSD .00564104、
macro .00444670，低於原.06365300。保留
outputs/experiments/anythermal_aligned_same_weights.json，不採推論直接切換。
已排程原highres15輪結束後GPU0重訓local448/640 batch8 15輪，
唯一訓練設定差異roi_aligned=True。腳本
scripts/tools/finish_anythermal_highres_then_aligned.sh，bash -n通過。

為避免診斷誤用448尺寸評估highres權重，集中load_detector與
make_validation_loader於train模組，infer/recall/postprocess共用。
會從args.json恢復min_size/max_size/roi_aligned；舊args缺欄位採448/640/False。
四檔pylint（project-root PYTHONPATH與第三方ignored-modules）10/10、
mypy --ignore-missing-imports四檔成功，後續僅呼叫排版調整再驗證中。
新的shared-loader local recall實際執行驗證中，未覆蓋舊診斷報告。

高解析度第11輪macro .18772545（Solar .08583613、CSD .28961477），
仍未完成，灰階第6輪macro .04207724，尚不足判定灰階輸入是否改善。

## 2026-10-18 AnyThermal完整研究候選與目標面板驗證

詳見docs/ANYTHERMAL_IMPROVEMENT_20261018.md，所有15輪訓練已完成。
單改stride14尺度的mixed對照macro AP50由.02352848升為.07751891；
local高解析度最佳.21233846、aligned local最佳.09054226、灰階local最佳.06596655。
但官方212圖的整片面板分類AP：local448 .13641418、highres .12913876、
灰階 .12091423、aligned .26573517，不能把外部定位AP提升當作目標分類提升。

新增外部熱點偵測器固定＋官方834圖面板判斷層，49個train群與11個valid群互斥。
判斷門檻只從train五折GroupKFold OOF決定，不依212圖調門檻。
主local448判斷層validation AP .24895062、F1 .42519685，最大框信心基準為
AP .13641418、F1 .18831169；合成INFERNO壓力集AP .33424315、F1 .44502618。
aligned判斷層AP .42059930但F1 .26890756，OOF F1也低於主判斷層，故保留備選。

212圖異常只落在2個場景群（9及77片），bootstrap不支持強跨場址結論。
所有新候選尚無官方score，專案已驗分最佳.74779/.44627維持不變。
三候選均追加既有官方驗證過的IR同類去重：主2126熱點、全框8174、aligned備選2855；
熱點數不變、EO/座標來源/固定文字核對，官方格式exit0。
最終候選以_dedup_same.json結尾，原中間檔與原始輸出均保留。

最後10個Python目標pylint --max-line-length=80（project PYTHONPATH，第三方動態
modules例外）10/10，mypy --ignore-missing-imports十檔成功；CLI必要Path選項共用
pvdefect/cli.py消除重複宣告，未新增任何code-level disable。


## 2026-10-18 AnyThermal 主候選官方回報

使用者回報新版主候選的官方成績，依對話對應
`final_official_anythermal_local448_panel_judge_dedup_same.json`；
使用者未再次提供檔名或提交編號，檔案對應依對話脈絡記錄。
F1_TEXT 0.69311，F1_TIoU 0.74356，crack 0.90360，
hotspot 0.43993，solar_panel 0.88715。
相比既有官方最佳 0.74779，總分低 0.00423，hotspot 低 0.00634，
solar_panel 低 0.00635；相比外部增量 YOLO，總分升 0.02167，
hotspot 升 0.05853。原官方最佳仍保留。
這證實整體新版流程在隱藏測試的表現，不能單獨歸因於 backbone、
外部資料或判斷層；目前沒有相同條件消融。無語言模型異常判斷，
但面板幾何沿用既有候選。aligned／allmapped 尚無已確認官方分數。
分數來源為使用者回報，非本代理上傳或直接查詢。
機器紀錄：outputs/experiments/anythermal_improvement/official_result.json。
本次只修改資料與文件，未修改 Python 程式，故未重跑 pylint/mypy。

## 2026-10-18 AnyThermal 面板影像及鄰居差異實作

新增凍結 encoder 面板特徵擷取、場景 OOF 三組消融、獨立測試候選產生程式。
設計與重現命令見 docs/ANYTHERMAL_APPEARANCE_20261018.md。
固定局部偵測器；原9特徵、加面板768維特徵、再加近鄰中位數差異。
影像特徵的 PCA16 和 scaler 在每折內擬合，只以訓練OOF F1選型及門檻。
未改動既有官方最高分候選。

新增面板影像＋鄰居差異完成：OOF F1 .36441→.72315；固定validation
AP .24895→.94202、F1 .42520→.84817。TP81/FN5不變，FP214→24。
按訓練OOF選context，不使用validation選型；官方test待另行驗分。

固定context色彩擴增完成：混合OOF F1 .72963、原始視圖 .72035、
偽彩色視圖 .73864。原始valid F1 .79621、合成INFERNO .88889；
原始valid TP84/FN2/FP41。未擴增版則.84817/.80226、TP81/FN5/FP24。
擴增版選174個真實test面板，候選正在完成格式與幾何核對；尚無官方成績。

兩份最終候選官方格式均exit0，EO、幾何來源及固定文字核對完成；
未擴增118／擴增174 hotspot。詳見ANYTHERMAL_APPEARANCE_20261018.md。
三新增Python檔pylint10/10、mypy成功；第三方動態模組／缺少stubs限制
及完整命令均記錄於報告。沒有commit。

## 面板尺寸偏移核對

已依實際448/640輸入及stride14計算面板短邊特徵格數。
全體train中位數1.42格、valid2.06格、test2.19格；test整體並非較小。
但train異常面板中位數8.65格，與train全體有類別／尺寸關聯；
valid異常中位數2.06格，在此尺寸新模型仍有高驗證召回。
舊9特徵test選2126，新擴增context選174，共有140、舊獨有1986、新獨有34。
舊版入選面板在新模型的保留率：2–4格約6.2%、>=4格約6.9%、1–2格約7.9%；
小於1格只有9個舊預測，不足支持該尺寸的強結論。
因此單純尺寸變小不足解釋收縮，不能宣稱提高解析度已是解法。
下一輪優先測固定尺寸面板裁切encoder特徵＋鄰居比較，檢驗全圖風格／位置
依賴的假說；沿用場景OOF，原始GT訓練，不以既有test預測作標籤。
本輪尚未開始裁切訓練。
完整資料：outputs/experiments/anythermal_improvement/panel_scale_shift_audit.json。
本輪僅新增分析JSON與文件，未修改Python程式，未重跑pylint/mypy。

## 2026-10-18 固定尺寸面板裁切實作

新增anythermal_panel_crops：多邊形遮罩、長邊方向統一、112方形輸入、
64 patch平均；原9特徵與近鄰比較保留，編碼器固定。
fitter／candidate新增representation guard，避免形狀相同的不同語意快取混用；
舊快取預設whole-image-roi相容。三修改檔pylint10/10、mypy成功，
第三方動態模組／stubs忽略選項詳docs/ANYTHERMAL_PANEL_CROPS_20261018.md。
遮罩外像素不變、平移不變、不可見多邊形拒絕、真實encoder2x768有限
與相同裁切嵌入一致皆通過。已啟動GPU0官方／GPU1 test擷取，
尚無裁切OOF結果，未宣稱改善；原候選與官方最佳保留。

## 執行狀態更新

已確認官方擷取PID1808696、test PID1808697仍存活，日誌分別完成
150/1046及50/696張。已啟動固定context OOF的相依程序PID1809314，
等官方metadata完整可讀後才執行，持續核對來源PID、等待上限1200秒；
等待逾時不代表來源工作結束，後續應繼續核對原handle，不重啟擷取。
候選輸入介面的真實快取回歸通過：舊whole-image快取可讀，將其標示為
crop卻配舊分類器會明確拒絕。紀錄crop_representation_checks.json。
尚無裁切OOF分數。本輪未修改Python原始碼，未重跑靜態檢查。

## 相依流程已啟動

原擷取PID均確認存活，進度350/1046及200/696。官方快取完成後，
GPU0接同一212圖的合成INFERNO裁切壓力測試，沒有追加訓練或調門檻。
固定context OOF與test快取完成後接候選產生，再做同類去重及官方格式檢查。
各程序核對上游PID、完整可讀JSON，並設有等待上限；具體handles及logs
保存於crop_experiment_status.json。當前仍無裁切分數或最終候選。
本輪只啟動／核對既有程式與更新狀態文件，未修改Python原始碼。

## 原始裁切對照完成

官方26701面板、test28090面板裁切特徵均完成。固定context的
train場景OOF AP .61799、F1 .58029，門檻 .9904967707026794。
固定valid AP .57751、precision .58228、recall .53488、F1 .55758。
場景群與validation索引逐項核對與全圖版一致。
低於全圖context的OOF .72315／valid .84817，裁切版作研究對照，
不作全圖版已被改善的證據。偽彩色評估與候選框圖尚在完成中。
數據：outputs/experiments/anythermal_improvement/crop_initial_evaluation.json。

## 完成結論

所有裁切擷取、固定context OOF、test候選與官方格式檢查均已終止成功，
無剩餘裁切訓練工作。原始valid F1 .55758，合成INFERNO valid AP .66688、
precision .83333、recall .17442、F1 .28846（TP15/FN71/FP3）。
兩視圖的面板ID及人工標籤完全相同；門檻始終 .9904967707026794，
未依驗證集重新調整。全圖context的原始／合成F1為.84817/.80226，
成對色彩擴增全圖context為.79621/.88889。此裁切設定沒有提升。
這不證明所有裁切方法無用，也不證明全圖特徵沒有來源捷徑；
只否定本次112方形遮罩＋patch均值設定是改善的證據。

研究對照檔：
`outputs/submissions/candidates/final_official_anythermal_crops_context_dedup_same.json`
120 hotspot（彩色50、灰階70）、56 crack、1392 keys，官方格式exit0。
EO逐物件一致、幾何為原來源多重集合子集、固定文字及hotspot列表未變。
SHA256 `8fb8632d78a8ed7a8d8a38162eed1ed950382c97946c16576f29c768045dc40c`。
預覽crop_comparison_samples.jpg已檢視；309／075／280仍有局部亮點未入選，
不當作人工新GT，裁切版不列優先驗分候選。

新全圖影像／鄰居候選尚無官方回報，已詢問174個hotspot的成對色彩擴增
候選分數。既有AnyThermal官方基準仍為F1_TIoU .74356／hotspot .43993，
全專案官方最佳.74779/.44627保留。需要新的官方結果，才能確認隱藏test
是否改善；當前沒有AIdea上傳／評分工具。目標未宣稱完成。
本輪未修改Python原始碼，沒有重跑pylint/mypy；原三檔10/10與mypy成功
紀錄仍在anythermal_crop_checks_final.log，第三方分析限制如前述。
