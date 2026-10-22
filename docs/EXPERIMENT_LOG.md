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
相比既有官方最佳 F1_TIoU 0.74779，F1_TIoU 低 0.00423，hotspot 低 0.00634，
solar_panel 低 0.00635；相比外部增量 YOLO，F1_TIoU 升 0.02167，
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

## 2026-10-18 外部來源與原始熱訊號研究

使用者指示繼續研究；保留已驗分0.74356純模型，不採用未驗分的新影像
判斷頭。方向改為新增可追溯的局部熱點監督與保留框的熱訊號重渲染。
完整證據見docs/EXTERNAL_THERMAL_DOMAIN_20261018.md。

印度三份ZIP以Range讀取72張原圖，並在目錄找到1353份JSON。
抽查9份LabelMe內嵌PNG與15個F1矩形；作者轉換程式將F1映射class0。
967份JSON有同路徑非空JPEG候選，尚未全量核對。
一例已確認原JPEG與內嵌PNG解碼像素完全相同，抽出640×512 uint16
原始熱像，再渲染灰階並保持原有兩個F1框。沒有作攝氏溫度校正。
9張與Solar／CSD無完全相同的解碼像素，但未排除其他變形或場址重複。

希臘353張僅252張解碼內容唯一；只有class0面板框，共26678框。
背景實驗跳過2張缺少標註的圖，351張各生成灰階黑底、INFERNO黑底，
共702張，框內灰階像素與已存在PNG均核對一致。
正式配平距離改用解碼像素去重，避免浮點批次差異使重複圖片被多算。

本輪尚未用新來源訓練偵測器，也沒有新的官方TIoU或候選提交。

## 2026-10-18 India 增量與場景平衡

前節「尚未訓練」為較早研究階段狀態。兩組15輪增量訓練與完整測試
推論現已完成，詳見 outputs/experiments/india_transfer_20261018/README.md。

使用者回報 paired 未平衡版（2808 hotspot）的正式成績：
- 檔案：outputs/submissions/candidates/final_official_anythermal_india_paired_20261018_dedup_same.json
- SHA256：d3c4ee1a10dce52f1d963a694a06742fe88592a11c34d6a72334bd7c35210128
- F1_TEXT 0.69311；F1_TIoU 0.72857。
- TIoU_crack 0.90360；TIoU_hotspot 0.39952；TIoU_solar_panel 0.88258。
- 比舊純模型 F1_TIoU 0.74356、hotspot 0.43993 退步；不替換已得分基準。
- 此成績不屬於 color_control 或 scene_balanced 版本。

場景平衡判定器已由訓練分組 nested CV 選出（未使用上述正式分數選擇），
paired nested F1 0.16627→0.29202，固定驗證 F1 0.33400→0.47293。
候選 final_official_anythermal_india_paired_scene_balanced_20261018_dedup_same.json
共2175 hotspot，主辦方格式檢查1392/1392通過，EO預測核對完全相同。
SHA256 b0641eff18e3d7a55e936342a265012567403d6df9985921f7c090201219174e。
尚無正式成績，不將本地驗證提升解讀為比賽提升。

## 2026-10-18 視覺判定與保留舊版補檢

3x3 token attention完成statistics/spatial/context三組，固定10輪、5-fold
scene OOF。詳見 outputs/experiments/anythermal_spatial_20261018/README.md。
Context固定驗證F1 .94318、偽彩色壓力F1 .94798，但實際test只156個hotspot；
spatial只有38個。未採用直接替換。打亂同圖面板特徵使context驗證F1降至
.01342，證實依賴對應影像；±10%框邊界擾動F1 .93785，不能解釋主要落差。

改作原純模型OR視覺補檢，門檻不變。訓練OOF優先選spatial：.36441→.42322，
固定驗證 .42520→.43229。產出original_plus_visual_spatial_20261018候選，
2152 hotspots（舊2126全保留，新增26）。Context對照2200（新增74）。
均沿用舊幾何、異常成因與EO不變，主辦方格式1392/1392通過，未上傳、未得分。

## 2026-10-18 追加15輪偵測器完整提交鏈完成

兩組feature→scene-balanced judge→696張test→submission→official check
均exit0，詳見 outputs/experiments/india_restart_transfer_20261018/summary.json。
彩色組1940 hotspot，paired1911，均保留EO與56crack，1392/1392格式通過。
匹配scene-balanced判定器後，彩色組OOF F1 .24796→.34409、valid
.45970→.50625；paired OOF .31894→.21680、valid .47293→.49848。
本輪優先彩色組，不能只依paired驗證增加就採用。正式成績尚未回報。
此兩份不是2152-hotspot視覺補檢候選，registry已分別記錄路徑與SHA256。

追加偵測器nested訓練場景確認：同5outer/4inner、相同scene-balanced judge，
舊權重F1 .27824（重現先前audit），paired restart .22274，color restart
.34483。未使用固定212驗證圖。支持優先測試1940-hotspot候選，尚無正式分數。

relative視覺版完整鏈exit0：OOF F1 .63539、gray valid .87629、偽彩色
.94972，但actual test僅132 hotspot。1392/1392格式通過，未正式提交；
不採直接替換，不根據test數量降低門檻。共同特徵偏移不變性不足以解決
真實test落差。現階段仍優先1940-hotspot彩色restart候選與舊版視覺補檢。

## 2026-10-18 India新資料多樣性對照啟動

新增Plot16/17各64張，共128張，完整F1與JPEG/annotation/raw TIFF對齊驗證，
與既有train/valid exact-pixel去重後保留128。expanded192張India unique，
repeat_control64張重複，兩組657 train exposures、相同174 valid。
已啟動GPU0/1訓練程序，各15輪，同color-restart best起始權重；完整自動鏈
接official transfer/judge/test/submission/format。不是已完成的成績提升。

## 2026-10-19 狀態補記：純模型基準、YOLO 依賴與新資料對照

目前已取得正式成績的純模型最佳候選仍為
`outputs/submissions/candidates/final_official_anythermal_local448_panel_judge_dedup_same.json`。
共2126個hotspot，F1_TIoU .74356、hotspot .43993、crack .90360、
solar_panel .88715、F1_TEXT .69311。這是純模型最佳，不是所有方法最佳。

流程依賴需區分：AnyThermal偵測器與面板判斷模型決定IR熱點，
不使用新版YOLO熱點預測，也不使用語言模型判定熱點；但提交的既有
面板位置與多邊形沿用先前YOLO流程，基底為
`outputs/submissions/uploaded/final_official_claude_judged_s2_dedup_same.json`，
IR標籤重新判斷，EO沿用。因此面板漏框或邊界偏移仍會影響結果，
不能稱為完全移除YOLO。重新訓練YOLO不會自動修改已產出的候選JSON。

India新資料多樣性對照已完成：expanded與repeat_control各15輪，
完整推論、judge與1392/1392提交格式檢查均成功，兩組程序exit0。
實驗根目錄：`outputs/experiments/india_expansion_20261018/`。

| 方法 | 外部驗證macro AP50 | 訓練分組OOF F1 | 固定驗證F1 |
| --- | ---: | ---: | ---: |
| 新增128張India圖片 expanded | .05064 | .33598 | .43200 |
| 重複原有India圖片 repeat_control | .05383 | .38535 | .49840 |

起始權重的相同外部驗證macro AP50為 .05669。上述均為本地指標，
不是正式TIoU；現階段不支持單純增加這批外部資料就能提升。
新候選尚無正式成績，不取代已得分基準。

縮放拼接擴增目前只有4張試作圖，未用於模型訓練。
`outputs/experiments/anythermal_mosaic_pilot_20261018/audit.json`
記錄284個正常面板與12個熱點，熱點短邊中位數50.54px；
所有父影像均屬fold0訓練組，座標有效，未混入該fold保留組或固定驗證組。
尺度差異是待驗證假設，尚不能說拼接有效；歷史YOLO幾何擴增曾退步，
後續必須保留對照與分組隔離。

本次僅更新Markdown紀錄，未修改Python，未重跑pylint/mypy；未commit或push。

## 2026-10-19 原生patch相對分數與XGBoost對照

使用者建議同圖patch最近鄰分數、等數量排序診斷及多尺度偵測器。
本輪先完成前兩項，隨後完成雙尺度對照（結果見本節後段）。
896版既有官方特徵只有7514個驗證面板與max score，缺乏完整訓練統計，
本輪另行提取完整資料，未直接拿舊驗證報告訓練。
實驗根目錄：`outputs/experiments/anythermal_patch_20261019/`。

原生patch提取完成：官方1046張26701面板、test696張28090面板。
沿用凍結local448 encoder，在原生stride14特徵上計算，未使用ROI3x3插值。
面板bbox相交patch作為query；同圖面板patch聯集扣除所有query patch
作為memory，包含排除重疊面板共享patch，避免自匹配距離為零。
memory不依標籤篩選，並非保證正常。L2正規化後取cosine最近鄰距離的
最大值，再計算同圖排名，共新增2特徵。官方缺少memory為0，test為2。
此為PatchCore啟發的方法，非完整PatchCore，也不保證跨域不變。

固定4組配置，scene/class weights皆僅由各fit組計算，5 outer scene folds，
每個outer的門檻由4 inner folds選出。固定212驗證圖不參與選模型或門檻。
四組均不設detector-hit gate，9特徵對照也採相同規則，不能將gate差異
誤算成新增patch特徵的效果。XGBoost固定150棵depth2樹、lr .03、
min_child_weight20、lambda10、alpha1，未依驗證或test調參。

| 分類器 | 特徵數 | nested訓練F1 | 固定驗證F1 | 固定驗證AP |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 9 | .27824 | .39899 | .34679 |
| Logistic Regression | 11 | .15657 | .26514 | .36550 |
| XGBoost | 9 | .39750 | .41910 | .30410 |
| XGBoost | 11 | .38367 | .36937 | .29922 |

本輪優先XGBoost9，新增patch未帶來更高nested F1，不採11特徵為主候選。
XGBoost9的驗證AP低於匹配LR，且未超過舊已得分版驗證F1 .42520；
所以本地nested進步不能視為已提升正式TIoU。
完整模型、threshold與fold群組名單見 `judges/report.json`。

等數量診斷固定每組test選2126片：原版1410彩色/716灰階；
spatial為1359/767、與原版重疊915；context為1221/905、重疊785；
relative為1119/1007、重疊675。這些僅證明排序選擇不同，無test真值，
不能從重疊低推論排序差，也不能證明只壞在機率門檻。
此top2126僅診斷，未用作新候選選片門檻。
精確對應早期118/174預測的appearance版本亦已補查：各取2126片，
appearance重疊952（1127彩色/999灰階），augmented重疊982
（1072彩色/1054灰階）。沿用已保存機率，包含當時detector-hit gate。
先驗證舊未去重baseline SHA256，再以真實幾何對照；未混用object索引。

新增3支Python程式分別執行pylint與mypy，最終均為10/10與無型別問題；
指令使用 `--max-line-length=80 --ignored-modules=torch,torchvision,transformers`
及 `mypy --ignore-missing-imports`。未新增disable。原生patch自匹配排除、
共享patch、無memory及邊界合成檢查通過。初次提取遇未定義變數，
修正後重跑兩組並成功；attempt logs保留。未正式提交、未commit/push。

候選已完成：
`outputs/submissions/candidates/final_official_anythermal_xgboost9_20261019_dedup_same.json`。
SHA256 `ecb0410cf8d46ae4cc15516f116b8c07bf80eb220a7b751e7d63b2f086c73fcc`。
共2540個hotspot（彩色1921、灰階619），與舊純模型重疊1897，
新增643、移除229；門檻 .8565600514411926，由訓練OOF固定。
56個crack與所有EO物件完全不變，幾何是既有baseline的多重集合子集。
主辦方make_submission.py --check驗證1392/1392，exit0。
獨立核對見 `candidate_independent_audit.json`，原始全機率見
`xgboost9_candidate_audit.json`。test309舊11/新10、test003舊1/新0，
抽樣圖 `xgboost9_vs_scored_reference.jpg` 已檢視；無真值，不判定刪除正確。

### 同日續作：完整雙尺度對照完成

896模型 `anythermal_solar_csd_local_roi14_896_b2/best.pt` 已完成1046張
官方圖（26701面板）與696張test推論，兩組exit0。官方26701面板依
image/object唯一識別碼與標籤完整對齊448資料，再串接各9統計特徵。
兩個偵測器各自訓練、batch與epoch亦不同，結果屬融合實驗，
不能解讀為單獨改解析度的因果效果。
與舊896驗證報告7514面板核對：標籤差異0、max score最大絕對差
7.15256e-7。舊報告無其他統計，回歸核對不涵蓋該等缺失欄位。

固定3組新增配置，沿用相同5 outer/4 inner、weights及模型超參數：

| 方法 | nested訓練F1 | nested訓練AP | 固定驗證F1 | 固定驗證AP |
| --- | ---: | ---: | ---: | ---: |
| Logistic18（448+896） | .22528 | .23118 | .55714 | .46865 |
| XGBoost18（448+896） | .36141 | .28921 | .44086 | .58721 |
| XGBoost20（雙尺度+patch） | .34917 | .27613 | .46591 | .46298 |

相對XGBoost9（nested F1 .39750、AP .21768），雙尺度的排序AP增加，
但訓練組內選門檻後的跨場景F1較差。不能簡化成額外特徵毫無資訊，
也不能只看固定驗證F1 .55714便改推薦。依既定nested F1規則，
本輪7組配置仍以XGBoost9作候選，未為另外三組產出提交檔。
完整結果 `multiscale_judges/report.json`，程序exit0。
新增 `compare_anythermal_multiscale.py` 最終pylint10/10、mypy通過，
未新增disable。此次4支新增Python均完成必要檢查。
本輪研究、對照與可提交候選已完成；正式分數仍待使用者提交後回報，
已評分純模型最佳仍為hotspot .43993的舊local448版。

## 2026-10-19 XGBoost9 正式成績回報：退步，不採用

使用者於預測圖討論後回報XGBoost成績；依對話對應
`outputs/submissions/candidates/final_official_anythermal_xgboost9_20261019_dedup_same.json`，
未另提供提交編號或重述檔名。
F1_TIoU .73292、TIoU_crack .90360、TIoU_hotspot .41145、
TIoU_solar_panel .88371。此次未提供F1_TEXT，不補填或推算。
相較已評分純模型基準：F1_TIoU -.01064、hotspot -.02848、
solar_panel -.00344、crack不變。撤下XGBoost9優先推薦，保留舊local448版。

本地matched nested F1 .27824→.39750未轉化成隱藏測試改善。
這證實現有分組驗證仍不足以可靠挑選跨域候選；不能僅憑本地較高F1
認定正式測試較好。本次同時更換分類器、scene weighting與gate政策，
不能把相對已得分舊版的變化全部歸因於XGBoost演算法本身。
候選相對舊版新增643、移除229面板，總量多414，但無test逐片真值，
不能單從預測數斷定哪些新增是誤報、哪些移除是漏檢，亦不能拆出灰階分數。
新patch與雙尺度尚無正式成績，不能據此把它們判為有效或無效。
後續避免僅替換分類器並依相同本地分數追高；優先研究域外保留驗證與
新增/移除樣本的外觀、尺度及偵測證據差異。此為研究方向，尚未完成分析。
本次只更新紀錄與JSON，未修改Python程式，未重跑pylint/mypy。

## 2026-10-19 完成變動分析、殘差模型與域外保留驗證

完整紀錄：[ANYTHERMAL_RESIDUAL_20261019.md](ANYTHERMAL_RESIDUAL_20261019.md)。
實驗根目錄 `outputs/experiments/anythermal_residual_20261019/`。

XGBoost新增643／移除229的逐片描述與分層抽樣完成：新增526彩色/117灰階，
移除15彩色/214灰階。固定有標籤驗證新增TP2/FP57、移除TP4/FP59；
test無逐片真值，未把影像觀察當成偽標籤或錯誤真值。

新增原生patch異常占比與鄰近面板同ROI位置差異，共6個低維影像分數。
原版9特徵LR凍結；比較線性offset與32維RBF隨機特徵offset，不使用XGBoost。
校準全程OOF，頭部不使用基準在自身訓練資料上的擬合分數。
5個scene外層＋3外觀域＋3尺度域，原圖／INFERNO held-out視圖各自評估。
域定義只用訓練無標籤描述；分類器變換、擬合與門檻皆在各fit內。
原尺寸RGB確認834訓練圖無偽彩色，不能聲稱已有真實彩色來源驗證。

匹配本輪協定的原版scene/appearance/scale pooled F1為
.21672/.25000/.23506；線性直接修正 .31402/.16311/.47589；
RBF直接修正 .55556/.25641/.36457。直接修正均未通過macro/worst域外規則，
雖然固定驗證分別升至 .53242/.56631，仍未採用。

追加只補檢OR策略，以相同外層預測重算，不重訓不改門檻。線性與RBF
guarded皆通過原有規則；RBF的scene F1 .4783優於線性 .2917，選RBF。
RBF只補檢外觀/尺度F1 .2735/.3459。此為沿用同一保留套件的跟進比較，
不是新的獨立驗證。固定驗證原圖 .42520→.43117（TP81→83、FP214→216），
合成視圖 .44503→.44386（多1FP）。不依固定驗證或test數量調門檻。

候選 `outputs/submissions/candidates/final_official_anythermal_original_plus_residual_rbf_20261019.json`。
共2151個hotspot，原版2126個完整物件原樣保留，新增25（彩色8/灰階17），
移除0；總彩色1418/灰階733。EO與56crack核對不變。
SHA256 `d02b06d16fda11fd6c7d4def31a5b937302da1528b69801b1e4ccd31e75817b3`。
主辦方格式1392/1392通過；抽樣圖已檢視，未正式上傳，未有新官方分數。
舊local448純模型hotspot .43993仍為已評分最佳。
七支新增Python均執行pylint/mypy，指令與最終log位於研究紀錄和實驗根目錄。
未新增disable，未commit或push。

## 2026-10-18 官方 baseline 偵測器（使用者回報，編號未提供）

`aicup_pv_baseline` 附的 PRB-FPN 偵測器、預設門檻 0.25、IR 用 BT.601 亮度轉灰階；文字用我們的固定句（`final_official_baseline_prb_conf025.json`）。
F1_TIoU 0.53196、crack 0.50014、hotspot 0.20677（612 個水平矩形框，與 #29 重疊 26%）、panel 0.88896、F1_TEXT 0.69311。遠低於最佳，不採用。
**F1_TEXT 與我們所有提交完全相同（0.69311）**：官方規則是每個成因類別內平均「與該類參考句的最高 BERTScore」，再跨類調和平均（baseline README §9）。每類只用一句固定句時，每個成因類別的平均值是常數，與配對到哪些異常無關，所以文字分只取決於選哪幾句。這也代表依成因選句（例如跨模態規則，`scripts/text/crossmodal_rule_eval.py`）才有機會提高文字分。

## 2026-10-19 文字根因：選句策略離線比較（未上傳）

`scripts/text/fewshot_eval.py`：訓練集 5 折場景分組（splits_strict），對每個 hotspot／crack 從該類別的「成因群組代表句」選一句（群組＝baseline 的 approx_group 關鍵字分群，非官方類別）。輸入為 baseline `describe()` 文字（無影像）。評分＝官方 F1_TEXT 規則的近似（bert-base-chinese rescaled，參考句＝該折保留的真實 reason、無自我比對，各群平均後調和平均）。絕對值不可信（官方參考句不公開，固定句估算 0.78 對不上排行榜 0.693），只看排序。
| 策略 | raw | 群組準確率 | 外力撞擊／表層局部破損／旁路二極體／電池片裂紋（稀有類） |
|---|---|---|---|
| 固定句（現行） | 0.612 | — | 0.42／0.49／0.58／0.57 |
| 跨模態規則 | 0.674 | 88% | 0.42／0.60／0.58／0.65 |
| 梯度提升（describe 的數字特徵） | 0.782 | 85% | 0.72／0.61／0.66／0.84 |
| few-shot（gemma-4-31b-it，每類 2 例） | 0.797 | 81% | 0.93／0.57／0.64／0.91 |
準確率較低但 raw 較高：調和平均看重稀有類別。稀有類別樣本很少（外力撞擊共 8 筆），tree 與 few-shot 的差距在雜訊內；few-shot 只跑了單一種子。

### 10-19 續：套到 test 時的特徵偏移 → 改用保守規則候選
`scripts/text/text_candidate.py`（只改 reason，幾何與標籤逐物件核對相同）。梯度提升套到目前最佳的 test 框時，680 個 hotspot 有 612 個被選成「旁路二極體」（train 只占 9%），不採用。原因是 test 場景與 train 差太多：hotspot 的同編號 EO 有 crack 的比例 train 48%／test 2%，同編號面板數中位數 10／131，每圖 hotspot 數 1／4；crack 的同編號 IR 有 hotspot 88%／12%。few-shot 的範例來自 train，同樣受影響。官方 README 的統計「IR hotspot、EO 無異常、面板約 73 片 → 隱裂或電性異常」正是 test 的主要場景，現行 hotspot 固定句很可能已選對多數。
候選（官方格式檢查通過，未上傳）：
- `final_official_best_text_rule_hot.json`：同編號 EO 有 crack 的 15 個 hotspot 改「模組板破裂」代表句，其餘不變。
- `final_official_best_text_rule_all.json`：再把同編號 IR 無 hotspot 的 49 個 crack 改「表層局部破損」代表句。我們的 IR hotspot 召回約 40%，這批 crack 有不少其實有熱點，風險較高。

### 10-19 續：零樣本看圖選句（LLM，未上傳）
`scripts/text/vlm_zeroshot_eval.py`：192.168.1.79:8287 的 `/workspace/llm_model`（自稱 Google 模型，可看圖），每個異常一張圖〔紅框周圍｜面板放大〕＋同編號另一模態有無異常＋各成因的熱影像特徵定義，不給 train 範例。訓練集代理分數 raw：固定句 0.612、規則 0.674、零樣本 0.719（群組準確率 87%；旁路二極體 28/38 選對，規則為 0；電池片裂紋 17 個全被選成模組板破裂；94 個回答無法解析，退回規則）。
test（目前最佳的框，`text_candidate.py --mode vlm`）：680 hotspot → 隱裂 448、電池片裂紋 148、旁路二極體 69、模組板破裂 15；56 crack → 表層局部破損 44、外力撞擊 5、破裂影響導電 5、未變 2。電池片裂紋占 22%，遠高於 train 的 4%，有可能是誤判。
候選（框逐物件相同，格式檢查通過）：`final_official_best_text_vlm.json`（hotspot＋crack）、`final_official_best_text_vlm_hot.json`（只改 hotspot 的 232 個，crack 不變）。
- 10-19 few-shot 改用 8287 模型重跑（每類 2 例，同 5 折）：raw 0.751、群組準確率 67%（Gemma-4-31B 為 0.797／81%）；稀有類別高（外力撞擊 0.86、電池片裂紋 0.93），模組板破裂只有 0.69（沒有善用「同編號 EO 有 crack」）。稀有類別樣本極少，差距多在雜訊內。尚未套到 test。


### 最終輸出幾何核對（2026-10-19）

最終候選直接複製已得分原版 JSON，只將 25 個既有正常面板改為 hotspot；64,361 個物件的多邊形與順序全部保留。早期重建底稿會帶回 55 個已去重正常面板，已修正並封存，hotspot 選擇未變。XGBoost 舊候選另有 45 個額外正常物件，屬輸出幾何混雜因素，尚不能解釋其 hotspot 分數下降。最終檢查見 `outputs/experiments/anythermal_residual_20261019/completion_audit.json`。


## 2026-10-20 RBF 補檢候選換看圖成因文字

8287 圖像服務恢復，使用 `/workspace/llm_model`、8 路併發，獨立快取 `data/cache/text_vlm_rbf_8287_20261020/`。2,207 個異常均完成請求。候選 `outputs/submissions/candidates/final_official_anythermal_original_plus_residual_rbf_20261019_text_vlm.json`；只修改 reason，全部影像、物件順序、標籤、多邊形和其他欄位逐項核對相同。文字變更 {'hotspot': 919, 'crack': 47}，無法解析 9 次依既有規則回退。主辦格式 1392/1392 通過，未上傳、無正式新分數。未修改 Python 原始碼，因此本輪未重跑 pylint/mypy。完整統計見 `outputs/experiments/logs/rbf_text_vlm_20261020_status.json`。


## 2026-10-20 RBF補檢＋看圖文字正式成績（使用者回報）

候選 `outputs/submissions/candidates/final_official_anythermal_original_plus_residual_rbf_20261019_text_vlm.json`，SHA256 `1658cde93a19a8be823b47db8d05672e53afb1dc6cae373d9b67bd5efea8f386`。

| 指標 | 原版固定文字 | RBF＋新版文字 | 差值 |
| --- | ---: | ---: | ---: |
| F1_TEXT | .69311 | .87950 | +.18639 |
| F1_TIoU | .74356 | .74316 | -.00040 |
| TIoU_crack | .90360 | .90360 | 0 |
| TIoU_hotspot | .43993 | .43886 | -.00107 |
| TIoU_solar_panel | .88715 | .88702 | -.00013 |

新版文字提升明顯；RBF新增25片沒有帶來定位增益，純定位仍保留原版。這次同時改動文字與補檢，沒有「原版定位＋新版文字」的正式消融成績，不能直接保證該組合的文字分。若依0.7定位＋0.3文字加權，本次 .784062，原版 .728425。未提供提交編號，不補編號。僅更新JSON/Markdown紀錄，未修改Python原始碼，本輪未重跑pylint/mypy。

## 2026-10-20 AnyThermal 官方分割頭研究啟動

完成官方linear/non_linear_128/DPT程式與建構介面核對，官方1046張IR
來源清單及444片hotspot的14步長解析度分析。448最長邊下10片沒有
patch中心落入，896為0片；此為整片面板覆蓋，不能當作局部熱點召回。
凍結encoder的獨立雙head不會互相幫助，多任務需共享可訓練neck。
外部box採弱監督局部presence，不當成整片面板或精確mask。
研究與對照協定：`docs/ANYTHERMAL_SEGMENTATION_20261020.md`。
目前尚未開始資料集訓練，無新分數；GPU主要被既有VLLM服務占用，未動其他程序。
未修改Python原始碼，本輪無pylint/mypy執行項目。


## 2026-10-20 正式啟動AnyThermal分割頭訓練

官方834/212場景隔離資料，896、batch1、conv128、30輪，凍結原始encoder，
無外部輔助的首輪基準。真實資料短跑與checkpoint保存通過，pylint10/10、
mypy通過。日誌及參數見 `outputs/experiments/anythermal_segmentation_20261020/`。
詳細協定與限制見 `docs/ANYTHERMAL_SEGMENTATION_20261020.md`。


## 2026-10-20 分割頭訓練後續：來源很好、test輸出收縮

30輪完成，第22輪最佳loss checkpoint。相同7514個來源真實面板polygon，
固定0.5平均分數：TP82/FP1/FN4，F1 .970414；INFERNO stress TP70/FP0/FN16，
F1 .897436。這是oracle geometry發展集，且checkpoint依它選取，非官方TIoU。
原版偵測器與新模型的encoder/輸入尺寸/監督都有差異，不能單歸因head。

696張test灰階還原與原始輸入各84片，彼此重疊63片；灰階版僅保留
原版2126片的21片，新增63、移除2105。沒有test真值，不當成漏檢/誤報數。
研究灰階候選＋8287看圖文字已完成140請求、0解析失敗，保留64361個
物件的幾何與順序，1392/1392格式通過。無官方新成績，不推薦替換基準。

完整證據及抽樣圖：`docs/ANYTHERMAL_SEGMENTATION_RESULTS_20261020.md`。
兩支新增Python的pylint10/10、mypy通過；未commit/push或上傳比賽。

分割頭後續診斷完成：灰階test最大值753片／q95為422片，但來源FP分別105／37（平均池化1）。同數量2126排序與原版僅重疊321，屬診斷而非test正確率。主研究候選維持預先固定的平均分數0.5，未依test數量替換。


## 2026-10-20 啟動hotspot局部證據與殘差合成對照

建立四組固定更新預算對照：平均池化/MIL × 真實資料/真實殘差合成；官方整片
panel標籤和外部局部框共用可訓練局部分數頭，未標註外部區域不當正常。資料
manifest、場景分割、合成donor來源與渲染設定均保留雜湊或逐樣本紀錄。

512張殘差合成完成（422正例、90正常），512個影像SHA唯一，來源／插入框／
可見性審核無錯誤。真實特徵快取1592/1592完成，同一backbone SHA。

四組A/B/C/D均完成30輪、每輪512次更新，初始參數SHA完全一致。門檻只用十個
預留訓練場景校準；最終212張開發集一次評估，沒有用於梯度、checkpoint選擇
或門檻擬合。7514片面板中有86片標註hotspot：A平均池化無合成TP/FP/FN
85/107/1，F1 .6115、AP .9857；B MIL無合成80/2/6，F1 .9524、AP .9931；
C平均池化加合成82/14/4，F1 .9011、AP .9466；D MIL加合成84/4/2，F1 .9655、
AP .9902。MIL顯著降低誤報；殘差合成相較B略增固定門檻召回、但AP稍降，
目前沒有穩定增益證據。此212張保留集曾用於早期研究，且場景正例很少，結果
只供開發比較，不等同官方TIoU或獨立test成績。完整輸出：
`outputs/experiments/hotspot_improvement_20261020/evaluation_final212.json`；
四組固定checkpoint與校準值在同目錄的`runs/{A,B,C,D}/`。

涉及的7個訓練/資料腳本通過`pylint 10/10`及`mypy`；獨立評估腳本也通過兩項
檢查。正式TIoU需另有官方評分，本次保留開發集指標只作模型篩選依據。

## 2026-10-20 印度 UAV 全量標註對照啟動

使用者同意取得原作者三個完整 ZIP，已固定 revision
`ce2ab6703d54589f10ce21c0fe302fabaf6fa256`，背景下載進行中。
yifeiyang51 為 Manishsahu53 副本，不算新來源。新全量審核入口將核對 LFS
SHA256、逐一審核 JSON 與全部 JPEG、保留 raw 配對失敗原因、隔離標註衝突
與跨保留集重複。Plot18 保留；未標註 JPEG 不當正常或直接監督訓練資料。

規劃以原192張對全量通過審核的 Plot16/17，兩組均使用 native RGB、相同
MIL／更新預算／official+Solar+CSD／校準組。原B使用印度raw灰階，故須
重跑192張RGB對照，不能直接把灰階B與全量RGB組差異歸因資料量。
入口與限制見 `docs/INDIA_FULL_COMPARISON_20261020.md`。
此節是啟動狀態，尚無全量審核張數、訓練結果或新正式分數。

後續進度：印度Plot16完整ZIP已取得並通過SHA256，逐標註／raw審核進行中。
Xet在Plot17/18發生response-body decoding錯誤，已改HTTP續傳，恢復程序會
接續原流程；目前尚未開始全量比較訓練。新HTTP shell入口通過bash -n。

ThermoSolar重新盤點完成：7339個影像檔、2431個原圖名稱組。名稱互斥train
2030張全為灰階，其中1336張含單／多熱點，共3782個熱點框；目前MIL資料
清單中無exact-pixel匹配，但尚未排除近重複或實體場景重疊。此來源尚未
加入新MIL訓練，不與印度資料量對照同時混入，以保留可判讀的單因素比較。
輸出：`outputs/experiments/thermosolar_mil_audit_20261020/inventory.json`。

### 印度全量比較已開始模型更新（2026-10-20）

發現原背景程序停在Plot18未標註影像盤點，沒有退出原因紀錄；已恢復並改由
使用者systemd服務`pv-india-full-20261020.service`管理。
三個完整ZIP已通過SHA256；1353份標註均可用、exact-pixel去重後仍1353張。
Plot16/17的1153張作full fit，Plot18的200張保留；原192張皆包含在full fit，
與既有非印度資料清單無exact-pixel重複。原始gray/raw與未標註JPEG剩餘盤點
延後，不參與本輪RGB梯度，報告明記raw延後狀態而不宣稱核對完成。

control192清單共1760筆、快取完成；GPU0已開始30輪訓練，紀錄時第1輪已完成
320/512次更新，梯度與loss均有限。GPU1正為full_annotated清單2721筆抽特徵，
完成後自動訓練full組。兩組同一MIL設定、初始化與15,360次更新預算，無合成。
原高分Faster R-CNN＋9特徵模型不覆寫，ThermoSolar未混入此單因素對照。

新增/修改的2個Python檔執行`pylint --max-line-length=80
--ignored-modules=torch,transformers,cv2 scripts/pipeline/audit_india_full.py
scripts/pipeline/prepare_india_full_comparison.py`為10/10；
`mypy --ignore-missing-imports`相同兩檔通過。runner通過`bash -n`，
`git diff --check`通過。無本輪模型評估結果或新官方分數。

### 2026-10-20：依使用者更正，優先補充原高分方法

使用者要求今天新增資料補進已驗分 hotspot 0.43993 的方法。
先前轉做 MIL 並不符合此主線；MIL 僅保留作獨立對照。
新增 `highscore_india_full_20261020`：從原 local448、stride14 的
AnyThermal Faster R-CNN best.pt 續訓，原 Solar/CSD 273 張加印度
Plot16/17 1153 張，共1426張獨立影像。舊資料每輪4次、新資料1次，
2245次影像曝光；沿用原110張外部驗證選權重，Plot18的200張不參與。
15輪、batch8、encoder/head學習率縮成原本0.25倍。接續重抽官方特徵、
重訓原9特徵無scene加權Logistic Regression與OOF門檻，推論696張test。
不把MIL的標籤或預測作本方法訓練目標，不沿用舊判斷層。

持續執行服務：`pv-highscore-india-full-20261020.service`；
階段與紀錄位於 `outputs/experiments/highscore_india_full_20261020/`。
資料完成後自動續訓、重建判斷層與候選、檢查官方格式；最後仍需目視
抽樣及新版文字核對，尚未有新官方分數，也不能宣稱必然勝過原版。

Python修改：`scripts/pipeline/train_anythermal_detector.py`、
`scripts/pipeline/prepare_highscore_india_full.py`。
檢查：`PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80
--ignored-modules=torch,torchvision,transformers,cv2` 上述兩檔10/10；
`.venv/bin/mypy --ignore-missing-imports` 上述兩檔通過。
執行腳本 `bash -n scripts/tools/run_highscore_india_full_20261020.sh` 通過。

#### 本輪完成：2026-10-20台灣時間22:26

原高分方法加入完整India1153影像的15輪續訓、9特徵判斷層重建、696張
test IR推論與最終提交覆核均完成；最佳權重為第12輪。外部AP50由
0.06365升0.10735，但官方212張開發集判斷層F1由0.42520降0.25037，
precision由0.27458降0.14359，不能視為隱藏test已改善。

最終實驗候選：
`outputs/submissions/candidates/final_official_highscore_india_full_20261020_text_reviewed.json`。
hotspot4536（保留2015、新增2521、移除111），全1392張／64361物件，
官方格式、全幾何／順序、EO／crack保留與重複檢查通過。已目視
`outputs/experiments/highscore_india_full_20261020/submission_review/overview.jpg`
及test_309實際最終框圖。2436片使用固定成因說明，其他沿用相同面板
既有文字；文字服務仍無法連線，無新VLM推理、無新官方成績。
本檔供實驗試交，不取代已驗分最佳版本。

另固定一次舊9＋新9特徵Logistic Regression：開發AP0.25631、F1
0.31923，仍未改善原版固定門檻F1，只存診斷模型、不替換主候選。
該Python檔pylint10/10、mypy通過；主線3個Python變更檔最終檢查
pylint10/10、mypy通過；review排版後再次兩項通過。
shell bash -n與git diff --check通過。完整命令、SHA256、檔案來源與
結果比較見`docs/HIGHSCORE_INDIA_FULL_20261020.md`。無本輪commit/push。

#### 使用者啟動8287後：22:56完成新文字版

`192.168.1.79:8287`實際恢復，模型`/workspace/llm_model`。
使用原高分文字流程、獨立空快取、8併發，重新推理4536個hotspot及
56個crack。4536個hotspot全部解析成功；crack46個分類成功、10個保留
原文。新檔`final_official_highscore_india_full_20261020_text_vlm_8287.json`
已寫至`outputs/submissions/candidates/`。1392/1392官方格式通過，
刪除reason後的完整結構SHA256相等，所有框／標籤／順序均不變。
原開發集F1下降結論未變，無新官方分數；本次重跑只改成因文字。
回答、來源SHA256、模型快照及audit位於
`outputs/experiments/highscore_india_full_20261020/vlm_8287/`。
只新增shell runner，未改Python；bash -n及git diff --check通過。

### 2026-10-21：高分概念加全來源聯合訓練

使用者要求官方與所有相容新增資料共同參與影像模型訓練。
清單核對後去重4378張：官方636、Solar109、CSD164、印度1153、
ThermoSolar2022、Afroz294。官方198張另作校準、212張最終評估；
印度Plot18留出200張。ThermoSolar的8個跨來源重複家族被排除。
只依manifest取樣，避免舊目錄殘留v6a影像誤混入。

local與whole-panel框使用獨立RPN/ROI頭，共享AnyThermal encoder及neck，
雙卡DDP平均梯度，原高分權重起訓。15輪、batch8/卡，學習率原版0.25倍。
正式訓練前要求雙頭有限非零neck梯度，以及兩步更新後跨卡權重同步。
service `pv-all-sources-joint-20261021.service` 已啟動，當前狀態以
`outputs/experiments/all_sources_joint_20261020/stage.txt`及實際log為準。
尚無本輪官方分數，既有主力提交未被替換。

詳見`docs/ALL_SOURCES_JOINT_20261021.md`。新增兩個Python程式通過
pylint10/10、mypy；runner通過bash -n，git diff --check通過。
未commit/push。

使用者補充要包含先前有效的data augmentation，已以v6a原碼與原配方，
只從fit636張重新產生insert1000/remove500，共1500張。底圖及所有
donor的隔離輸入與fit完全一致，held重疊0；與4378原始影像共同訓練，
合計5878筆（local3448、panel2430），不是分成兩版先後訓練。
增強生成、manifest缺圖檢查及雙卡兩步smoke均通過。

正式15輪已實際進行；首輪431步827.21秒，macro AP50=.045189，
已存best/last與panel heads，原loader嚴格讀回成功且所有權重有限。
這是初期外部偵測AP，尚無新版官方分數或改善結論。
新增`fit_joint_panel_judge.py`及watcher，自動接續fit636/cal198/final212
判斷層。原高分特徵的同分組流程測試通過，參考final F1=.443114，
不是新版成績或舊834張OOF判斷層的相同設定。
本輪共4個新Python程式及既有trainer的cache limit修改通過pylint/mypy，
兩個shell runner通過bash -n；原v6a生成器未修改。

2026-10-21 全來源＋v6a增強聯合訓練完成：15輪紀錄完整，
最佳第14輪，Solar/CSD/ThermoSolar AP50=.0397435/.1057970/.3608700，
固定三來源macro AP50=.1688035；第15輪=.1654150。
實際local3448＋panel2430，共5878筆＝4378原始＋1500移植增強。
best/last皆由原loader嚴格載入成功、全部權重有限；相對原權重有54個
state tensors更新，含encoder最後兩個blocks與neck；輔助頭符合最佳輪次。
fit/cal/final場景互斥、增強輸入ID恰為fit636、來源標註SHA檢查通過。

後續9特徵Logistic Regression亦完成，fit636訓練、cal198凍結門檻
.9727198084，final212面板分類F1=.6831276、AP=.8344428、
precision=.5286624、recall=.9651163。舊偵測器同分組參考F1=.4431138、
AP=.275509。此為本地分類評估，沒有新版官方hotspot TIoU成績，
也尚未證明偽彩色test泛化提升；既有已驗分主力提交未替換。
產物與稽核JSON見`outputs/experiments/all_sources_joint_20261020/`，
方法及檢查命令見`docs/ALL_SOURCES_JOINT_20261021.md`。

2026-10-21 使用者要求新版偵測器不經分類器直接產生提交，已完成
`final_official_joint_allmapped_c001_20261021_text_vlm_8287.json`。
696張IR native conf=.01，中心落入面板就映射整片，沒有top-N或分類器。
同片命中合併、hotspot IoU>=.9去重，最終7087片hotspot及原56個crack，
1392張影像、64361物件。vLLM8287全7143筆成因推論完成，17筆依原規則
回退；最終官方格式exit0，文字前後所有非reason欄位相同。
尚未網站上傳、無本輪官方分數；既有主力未取代。
詳見`docs/JOINT_ALLMAPPED_20261021.md`，提交SHA及實際框圖audit均已保存。
新增mapping Python最終pylint10/10、mypy成功；兩個shell runner語法及
git diff --check通過。未commit/push。

使用者回報此全框＋vLLM候選官方成績：F1_TEXT .93518、
F1_TIoU .67856、crack .90360、hotspot .27535、panel .85674。
完整定位分數大幅退步，不取代原高分基準；TEXT的提升不能補證定位正確。
灰階誤報偏多是待驗假說，沒有官方分域分數，亦不可單獨歸因外部彩色資料。
兩域本輪均conf .01；正用既有原始框統計分域信心門檻的選片變化。

使用者要求先提高灰階門檻，已產生灰階.1／彩色.01獨立候選
`final_official_joint_gray_c010_colour_c001_20261021_text_vlm_8287.json`。
灰階2908→1084、彩色4179維持，總5263片hotspot；移除1824片。
官方格式exit0、熱點近重複0，EO/彩色/保留熱點文字及全部座標順序不變。
沿用已完成vLLM文字，無新語言模型呼叫；尚無官方分數。
完整SHA與稽核、實際框圖見JOINT_ALLMAPPED_20261021.md及
allmapped_submission/gray_c010_colour_c001/。本次無Python程式檔修改。

使用者回報同內容短檔名joint_gray01.json成功上傳並得分：
F1_TEXT .98503、F1_TIoU .69335、crack .90360、hotspot .31093、
panel .86552；總分 .780854。提高灰階門檻較前份hotspot+.03558，
仍未回到舊純模型 .43993；文字沿用原VLM，不應解釋成重新提升VLM。
原長檔名拒收原因未定；短檔名接受已在upload_rejection_audit.json更新。

已完成聯合訓練的表示與shared-neck干擾診斷：392個固定視圖、
before/after相同抽樣及448/640 FP32預處理、22次標註梯度，test無梯度。
換色相對同來源不同影像距離的比值：全圖.137→.149、正例ROI
.113→.132，顯示固定樣本的配色敏感度稍升，但不是因果結論。
local灰／彩平均梯度cos .059、panel灰／彩 .145；同圖配色8組7正、
1組小幅負(-.044)，未觀察強烈灰彩梯度抵消，跨頭多接近正交。
不同灰階資料來源仍相距很遠，不能只以配色或UMAP分群解釋退步。
UMAP同投影同軸限，報告、特徵與梯度圖存domain_interference/；
完整限制與檢查命令見docs/JOINT_DOMAIN_INTERFERENCE_20261021.md。
新增Python程式最終pylint10/10、mypy成功，未新增disable，未commit/push。

### 2026-10-21 AnyThermal 共同更新配對實驗（執行中）

計畫：docs/ANYTHERMAL_SHARED_UPDATE_ABLATION_PLAN_20261021.md。
產物：outputs/experiments/shared_update_ablation_20261021/。
先完成 26,701 個標註面板的新舊快取對齊與權重 SHA 核對。
歷史 final212 原始 max-score panel AP：舊 .13641、新 .86915；
cal198：舊 .21232、新 .99895。這不是提交 TIoU，也不是新獨立驗證。
另以相同幾何及映射比較 test696：conf .01 舊8172／新7087，
conf .1 舊3728／新3576，conf .5 舊223／新1597，顯示分數尺度變化。
舊版高分 .43993 有分類器，不能與這些直接映射的數量或分數混用。

新增 scripts/pipeline/train_shared_update_ablation.py：單 GPU 累積
0.5 local + 0.5 panel loss，分支 RNG 獨立，三組參數分開 norm clip。
A1/A2 對 panel 共享特徵切斷梯度，A3 允許共同更新；A2/A3 相同
局部資料及順序，A1 僅舊273張但相同更新預算。全數從舊父權重重啟。
兩步配對 smoke 通過：local batch SHA、第一步 local loss 與梯度
一致，control panel neck 梯度0、joint正值。歷史 DDP 的全域 clip
不同，因此不能拿歷史 H 替代配對 A3。

正式 service pv-shared-update-ablation-20261021.service 已啟動，
順序 A2→A1→A3，GPU1、每組15輪×431步、batch8；尚未完成訓練、
分類器評估或新提交。以 service 與 detector/complete.json 為準。
新增 Python 檢查：
`PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 --ignored-modules=torch,torchvision,transformers,cv2 scripts/pipeline/train_shared_update_ablation.py`
為10.00/10；
`.venv/bin/mypy --ignore-missing-imports scripts/pipeline/train_shared_update_ablation.py`
成功；兩份 runner 的 bash -n 與 git diff --check 通過。未commit/push。

後續已新增 evaluate_shared_update_ablation.py 與等待訓練完成的
finish_shared_update_ablation.sh。主要比較固定第15輪 last.pt，
包含相同636/198/212分類器擬合、原始偵測指標、60場景誤報漏報、
696張test推論、去重、官方格式檢查及6張實際candidate JSON對照圖。
新評估程式 pylint10/10、mypy成功，shell語法與diff檢查通過。

A0舊權重快取回放已端到端完成：原三切分分類指標重現（容差1e-10），
threshold .9048906413、歷史final F1 .44311377。輸出1392張，
hotspot1785、crack56，近重複hotspot0，官方格式通過，6張圖完成；
test309圖已人工檢視。這是舊權重同協定重擬合參考，不是A2新結果，
hotspot文字暫用固定句，尚未重新跑VLM。查核：
shared_update_ablation_20261021/reference_end_to_end_audit.json。
自動評估service pv-shared-ablation-evaluate-20261021.service 已啟動等待，
正式訓練仍在A2第一輪，不能把回放成功當成新模型訓練完成。

A2後續已完成第1輪，進入第2輪；第1輪last.pt在CPU strict reload
通過，239個state tensors的浮點值皆有限。這是早期匯出查核，
不是最終權重驗證，見 A2/epoch1_checkpoint_audit.json。
另新增run_shared_ablation_vlm.sh，支援指定新候選與獨立文字快取，
沿用8287／8併發，驗證文字以外的整份JSON結構SHA不變及官方格式。
bash -n通過，空參數按預期exit2；尚未啟動新模型VLM，端到端文字
階段仍未完成。這輪只新增shell腳本，沒有修改Python原始碼。

後續完成實際5878筆訓練標註尺度查核，見shared_update_ablation_20261021/
training_box_scale_audit.json。local舊Solar+CSD影像佔7.9176%；正例框
面積中位數為Solar .0381%、CSD .1016%、Thermo .2717%、India .0159%。
面積分布不直接證明語意或標註品質。Thermo僅保留原HotSpot類別2/5，
691張無選定目標的圖原始標註皆存在，含旁路、二極體、斷路等其他
故障框，在local偵測器中作背景；不能當作物理正常面板。這是跨域
類別定義的限制，尚未自動改標或修改配對訓練。本輪僅寫JSON／文件。
A2已進入第5輪；前4輪共同Solar/CSD AP約.0304/.0286/.0301/.0340，
低於父權重.06365，Thermo AP上升至.1710；這是早期外部診斷，
不是最終結果，也不能替代官方TIoU或把原因全部歸為共同更新。

GPU0後續釋出24GB，排程改為A2(GPU1)與A3(GPU0)並行，A1待A2
完成後接GPU1；每組15輪/6465步與既有訓練器設定不變。GPU0兩步
smoke通過，起始loss/梯度及兩步batch hash與原GPU1相同；第二步
local loss有數值差異，已記gpu0_smoke_audit.json，不宣稱逐位元
確定性或多種子結論。A2原子程序3288908保留並持續更新，僅凍結
舊串行launcher3288905，防止它重複啟動已分派的A1/A3。交接檔
parallel_handoff.json與a2_child.pid保留實際handle；A1需確認A2
epoch15完成後才退役舊launcher。新評估service為
pv-shared-ablation-evaluate-v2-20261021.service，逐組完成即評估。
run_shared_ablation_a1_handoff.sh、run_shared_ablation_a3.sh與修改的
finish_shared_update_ablation.sh均bash -n通過，diff檢查通過。
本輪沒有修改Python原始碼；A3尚在載入資料，不能稱為已完成對照。

A3後續已開始正式更新；formal_initial_pair_audit.json確認A2/A3
參數僅裝置、輸出路徑、panel_shared不同，前兩個實際局部batch
pixels/boxes hash相同，起始local loss及neck梯度norm一致（rtol1e-6）。
A2 panel共享梯度為0，A3為正。完整15輪的配對與泛化評估尚未完成。
A2此時已進入第12輪，A3第1輪；A1仍待A2完成後接手GPU1。

A3第1輪完成後，rolling_pair_audit.json已核對首輪完整local
schedule hash與A2一致，第1/2輪前兩個實際local batch hash相同，
panel共享梯度開關符合設定。這是滾動查核，full15_epoch_audit_complete
仍為false；不能當作完整實驗或因果結論已完成。

另為每組偵測器加入相同的固定擴增分類器候選，保留官方636主對照：
官方636＋fit-only移植1500＋官方INFERNO636，共2772視圖，source mass
.5/.25/.25、C=.1及cal198/final212不變。偵測器凍結，重用主對照
test原始特徵，不按test選片數調參。A0/A1/A2/A3皆採同配方，以使
A2的有效面板擴增能在下游分類器發揮作用，也避免只替某組換流程。
擴增view不可當成獨立原始影像，test無真值，文字仍待獨立VLM階段。

fit_joint_augmented_judge.py新增weights/features/output參數，維持
歷史預設；新增export_augmented_ablation_candidate.py做SHA、切分、
幾何及官方格式查核與六圖。兩檔pylint10/10、mypy成功，shell bash -n
與diff檢查通過。完整命令見ANYTHERMAL_SHARED_UPDATE_ABLATION_PLAN。
評估service改v3（v2於waiting_A2時退役），A0擴增參考試跑已啟動；
此時仍在特徵擷取，尚未宣稱端到端成功。A2第14輪、A3第3輪。


## 2026-10-22：共同更新配對實驗結案

A1/A2/A3各15輪／6465步全部完成；A0–A3的官方636主分類器與2772視圖
擴增分類器均完成，八份研究候選與48張抽樣圖已產生。完整結論：
[ANYTHERMAL_SHARED_UPDATE_ABLATION_RESULTS_20261022.md](ANYTHERMAL_SHARED_UPDATE_ABLATION_RESULTS_20261022.md)。

主分類器歷史final面板F1 A0/A1/A2/A3為.44311/.28418/.39806/.72727；
擴增版為.42136/.33987/.38444/.75113。A2擴增選1977片（灰673／彩1304），
A3擴增668片（灰181／彩487）。這些不是平台TIoU，test無真值。
A3三個外部局部來源AP均低於配對A2，故結論為任務取捨而非全面損壞；
A2也未通過升級門檻，依計畫保留舊已評分純模型，不宣稱提交改善。

rolling_pair_audit.json全15輪schedule及30對實際batch通過；八份實際
候選重新跑官方檢查、EO/crack/幾何及近重複查核通過；三份最終權重
CPU嚴格重載、239個tensors浮點有限及評估SHA一致。曝光A1為50460，
A2/A3為51720，A1尾batch差異已揭露。完整查核與曲線均在
outputs/experiments/shared_update_ablation_20261021/。

本輪研究候選文字仍占位；因沒有通過推薦條件，不啟動條件式VLM，
沒有新正式提交或新平台分數。沒有commit/push。

最終四檔pylint10/10、mypy成功；七份runner bash -n、git diff --check通過。
completion_audit.json共17項完成條件通過，包含48張圖可解碼、八份候選
與三份最終權重實查。完整檢查命令已附結案報告。

2026-10-22補充：使用者指出test184亮長條漏檢。實查object5，A0/A2/A3
原始最大框分數為.53079/.04221/.83699；擴增分類器分數與門檻分別
.97772/.90933、.52969/.84042、.98080/.98163。A2有偵測但訊號弱且
被分類器排除；A3此例主要為門檻邊界，不應混為同一原因。無test真值，
不由單例宣稱全體長條準確率或依此調門檻。見test184_strip_diagnosis.json。

2026-10-22：依使用者要求產出A2擴增分類器全域門檻0.5視覺診斷，
灰彩皆0.5；偵測器、分類器權重與原始框不變。輸出位於A2/
threshold050_review_20261022，官方格式與幾何稽核通過，文字仍占位。
實際數量：{"threshold_0.840425": {"gray": 673, "colour": 1304, "total": 1977}, "threshold_0.5": {"gray": 2027, "colour": 3291, "total": 5318}}。
test184從0變2片、255從2變5片、309從12變25片，圖由實際候選繪製。
這是使用者指定門檻的探索，不代表test精確率改善或已確立灰彩分域門檻。
本次未修改Python原始碼，未重新訓練、未執行新VLM。

2026-10-22：使用者要求A2彩色原門檻、灰階0.5版。模型檔
outputs/submissions/candidates/a2_gray05_colour084_model.json，3331片
hotspot（灰2027／彩1304），官方格式、近重複0與來源精確一致檢查通過。
六張分域對照圖及model_audit.json在A2/gray05_colour084_20261022。
8287 API已連通，VLM文字透過pv-a2-gray05-colour084-vlm-20261022.service
啟動，3387筆hotspot/crack、8併發、獨立新快取；此刻尚未完成。
本輪沒有修改Python原始碼、沒有重訓、沒有提交平台或git commit。

A2分域門檻正式文字完成：a2_gray05_colour084_vlm.json，SHA256
585e832955d1ac688afff56c933159f3f04a9bef50b9043b21c8afd93fb029e2。
3387筆VLM完成；14筆EO crack解析fallback，3331筆hotspot均可解析；
所有非reason欄位與模型候選完全一致，1392張、60974正常面板、3331hotspot、
56crack；官方格式及先前近重複0查核通過。service正常exit0。
submission_manifest.json保留條件與完整證據；未上傳平台，成績待使用者回報。

2026-10-22：使用者建議放低彩色門檻；先作彩色0.7／灰階0.5診斷。
彩色2225片、灰2027片，共4252片，相對前版新增921片，原3331片皆保留。
模型候選a2_gray05_colour070_model.json，官方格式、去重與灰階/EO/crack
保留檢查通過。沿用同8張彩色抽樣，新增框以橘色標示，對照及manifest
位於A2/gray05_colour070_20261022；新選彩色框仍為占位文字，未重跑VLM
或提交平台。門檻0.6彩色2906片、0.5彩色3291片；數量不是準確率。
沒有修改Python原始碼或重訓。

2026-10-22：使用者追問test亦0.5；依上下文作彩色也0.5、灰階0.5診斷，
重用threshold050_review_20261022既有候選，未重訓、未重跑VLM。彩3291／
灰2027，共5318片。與彩0.7同8張對照在gray05_colour050_colour_review_20261022；
綠框保留、橘框新納入。新增框成因仍占位；本輪僅JSON、圖與文件產出。

2026-10-22：使用者明確要求生成彩/灰皆0.5（紅框預覽）的提交。
模型檔a2_gray05_colour05_model.json與所看預覽來源位元組一致，SHA256
bd92ff95663cbfc298549b7f658b1d6e16f201a1ea87963f53567910b9b0aff1。
5318hotspot（灰2027／彩3291）、56crack、1392張；來源幾何、EO/crack、
預期重複移除與剩餘近重複0已實查。文字service
pv-a2-gray05-colour05-vlm-20261022.service已啟動，5374筆、8287、8併發。
正式VLM檔與最終稽核尚待完成；本輪未修改Python原始碼或重訓。

彩/灰皆0.5正式提交已完成：outputs/submissions/candidates/
a2_gray05_colour05_vlm.json，SHA256 8c6a6ae6687808557ea8c4dd622e73402d282e4e69738cc9da5a05126630c8f5。
5374筆VLM完成（11筆解析fallback：IR1／EO10），service正常exit0。
最終1392張、58987正常面板、5318hotspot（灰2027／彩3291）、56crack，
官方格式通過、7.27MB。非reason欄位與所看紅框預覽來源完全一致，
近重複0。完整證據在A2/gray05_colour05_20261022；尚未上傳平台或有新成績。
未修改Python原始碼，因此本輪沒有新的pylint/mypy變更目標，未commit。

2026-10-22使用者回報a2_gray05_colour05_vlm.json正式成績：
F1_TEXT .83291、F1_TIoU .69306、TIoU_crack .90360、
TIoU_hotspot .30764、TIoU_solar_panel .86792。已核對候選SHA不變，
同步submissions.json與submission_manifest.json。相對舊純模型
F1_TIoU .74356下降.05050，hotspot .43993下降.13229，panel .88715
下降.01923，crack不變。單張長條補回不等於整體泛化改善；可能有額外
誤報，但同A2高門檻官方結果尚未回報，不單獨歸因門檻或灰彩任一域。
文字分數亦受匹配到的異常組成改變影響，不能直接判定VLM變差。
本輪僅紀錄分數／分析，無Python原始碼變更或新訓練。

## 2026-10-22：清理冷實驗特徵快取

依使用者要求清理實驗產出，移除早期MIL／segmentation六目錄的5199個
特徵張量，27.03GB（25.17GiB）；保留全部訓練checkpoint、提交、成績、
日誌、manifest、原始資料及VLM回答。6404來源檔存在，剩餘63040個
產出檔stat完整一致，舊高分權重與近期提交SHA一致。詳
docs/CLEANUP_20261022.md及outputs/experiments/cleanup_20261022/manifest.json。
歷史快取manifest保留作證據；需要重跑舊MIL/segmentation時須先重建
張量，六目錄均放置移除標記。本次沒有修改Python原始碼，無新增
pylint/mypy變更目標；沒有commit/push。

## 2026-10-22：舊局部偵測器＋精確熱區擴增對照啟動

依使用者「可以先嘗試」開始新實驗，不混India／ThermoSolar。
384手工程序視圖（192灰、192INFERNO；point/strip/area/normal各96），
採正常官方fit636背景，保留實際加熱mask與局部緊框；另120視圖
來自calibration正常背景，final212完全不作生成。原273張Solar/CSD
保留，擴增組重抽384舊視圖＋384程序視圖，控制組重抽768舊視圖，
各batch8、15輪、96步/輪、1440updates，從0.43993父權重重設AdamW。
凍結AnyThermal encoder，只訓練neck／RPN／ROI，head LR2.5e-5。
504視圖實際像素/mask、正常對照、調色配對與來源場景隔離稽核通過；
兩步smoke encoder hash不變、neck已更新、GPU張量峰值1.15GB。
三檔pylint10/10、mypy成功、shell/diff通過。
service pv-manual-local-hotspots-20261022已啟動，兩組共享GPU1並行，
GPU0現有程式保留；後續自動評估舊834/212九特徵5-fold OOF分類器、
696test全片框、格式與六張圖。因偵測頭見過部分fit背景，OOF只屬
分類器，不是端到端獨立驗證；不依test數量挑門檻。
詳docs/MANUAL_LOCAL_HOTSPOTS_20261022.md與outputs/experiments/
manual_local_hotspots_20261022/plan.json。尚未訓練完成或產生新平台分數。
沒有修改舊權重或剛清理的特徵快取；無commit/push。

新manual-local實驗發現混合驗證batch會改變CSD padding與初始AP，
已停止第一版初始化，改用外部110／合成120獨立loader。重做smoke
通過，初始Solar/CSD AP精確重現父權重.03925693/.08804906；
不是模型訓練改善。正式service更新pv-manual-local-hotspots-v2-20261022，
兩組從原父權重重啟相同1440步預算，最新source SHA與查核在plan.json。

manual-local v2兩組正式第1輪完成且子程序存活，encoder都未更新，
起始驗證完全相同。首輪約90秒；訓練與完整評估估剩30–40分鐘。
另以保留快取端到端回放新評估器，重現舊高分OOF門檻.8305291687、
選2126片與官方格式通過，確認後續比較流程一致；不是新模型成績。
證據formal_start_audit.json及reference_old_pipeline_smoke/reproduction_audit.json。

## 2026-10-22：提升成績目標，舊高分純模型幾何更新文字

在manual-local訓練持續時，發現0.43993純模型仍是固定文字，產出
old43993_text8287.json，不套用RBF25片或新偵測器。2182筆VLM完成，
8個EO裂痕標準fallback，hotspot2126筆皆可解析；1392張、56crack，
所有非reason欄位逐一精確一致，官方格式通過。新得分尚待平台回報，
來源F1_TIoU .74356／hotspot .43993不可當作新文字得分證據。
SHA256 a5a998af839c6a93eae3217c5203b318834d87dd1a337a18fe74d4b1a10270a7。
詳細OLD43993_TEXT8287_20261022.md與old43993_text8287_20261022/submission_manifest.json。

manual-local最終模型完成前預先固定次要fit636/cal198/final212校準
分類器，保留原834張五折OOF為主流程。只重用特徵，不再推論、
不按test選片數調門檻。新增evaluate_manual_held_judge.py pylint10/10、
mypy成功、runner bash -n通過。父模型cache回放重現threshold .9048906413、
選1785片與歷史final F1 .44311377，官方格式與六圖完成；副service
pv-manual-local-held-20261022已啟動，等各主評估complete後輸出。

manual-local兩組15輪完成：原共同來源AP50擴增.05618、控制.08407，
合成灰/彩擴增.43435/.43588。官方面板評估入口漏設舊流程torch threads3，
造成CPU過量執行緒；修正入口並經pylint10/10、mypy成功。
不重訓，保留所有已完成權重，部分舊評估另存追蹤。主評估service改
pv-manual-local-evaluate-v3-20261022，副監控改pv-manual-local-held-v2-20261022。
原15輪訓練service已退役，不能誤認為訓練失敗或自行重跑。

manual-local正式主／獨立calibration評估全部完成。舊父9特徵歷史212張
AP/F1 .24895/.42520，手工局部擴增9特徵.44283/.59524；獨立636/198
亦由.27551/.44311到.41991/.58036。主test1881片（灰444／彩1437），
門檻OOF .91921322；encoder bitwise未改。沒有隱藏test改善結論。
舊9＋新9配對18特徵次要對照兩協定未超越擴增9特徵，未優先產出VLM。
fit_manual_paired_judge.py pylint10/10、mypy成功，父模型回放、新only
保留／無訊號拒絕／身份不符拒絕專項測試通過。紅框真實純父模型對照
submission_review/與完整comparison.json已保存。主候選1937異常正在
8287作全新VLM文字，service pv-manual-local-text8287-20261022。
詳見MANUAL_LOCAL_HOTSPOTS_20261022.md；官方分數仍待實際平台回報。

manual-local主提交已完成VLM及實際JSON稽核：manual_local15_text8287.json，
SHA256 6dc9354bfcea786d194161fb5c60a0d2881130cd6b5a1924015e029a3503cee9。
1392張、1881hotspot（灰444／彩1437）、56crack；1937VLM答案，12個EO
fallback，熱點皆解析成功；所有非reason欄位逐一精確保留，官方格式exit0。
新版本待平台實測，不取代舊.43993已評分定位基線。

manual-local場景分析確認historical212僅11場景、正例86片只在2場景，
全灰階；F1改善主要FP214→91，TP81→75。新增已通過pylint10/10及
mypy的analyse_manual_colour_stress.py，不重訓、不調門檻，舊／新模型
對同樣212圖各native及INFERNO配對推論全部完成exit0。native指標精確
重現快取；新INFERNO AP/F1 .63420/.65833，舊.33424/.44503。
這是合成轉色診斷，不是實際彩色test成績。提交SHA未改，等待平台回報。

198張轉色校準完成：新模型固定held636原門檻，native AP/F1
.66582/.82500，INFERNO .85582/.81106；僅cal198重校準後門檻
.9659913969、F1 .82629、召回.87129（native .98020）。校準F1增益
僅.00129，暫不晉升新轉色候選。歷史212已查看，轉色重校準F1 .66341
只作探索診斷，非隱藏test改善。原提交未改，等待平台分數。
更新Python檢查pylint10/10、mypy成功；詳見colour_recalibration.json。

2026-10-22使用者回報正式manual_local15_text8287.json：
F1_TEXT .99035、F1_TIoU .75184、crack .90360、hotspot .46318、panel .88874。
hotspot超越舊純模型.43993（+.02325），亦超越舊Claude幾何.44627；
F1_TIoU及TEXT亦超越現有全部已回報紀錄。加權總分計算.823393，
該總分未由平台直接回報，不混作原始官方數值。已更新submissions.json。
目前最佳固定encoder＋精確熱區擴增＋9特徵Logistic門檻.91921322，
1881片（灰444、彩1437）；VLM只選成因。整份正式JSON已保留，SHA未改。
提交目錄172個JSON移入history並逐檔驗SHA，相容candidates/uploaded路徑
以symlink保留，best/為明確入口。重現metadata及Git更新見
MANUAL_LOCAL_REPRODUCIBILITY_20261022.md。推送前共用重複的評估／匯出
函式；分類器重擬合與成因快取重播已還原相同候選與正式JSON。

2026-10-22：使用者人工檢視指出灰階貼邊點、方塊、長條與同源縮放圖失敗。
確認test_262左上兩片已有原始偵測，但9特徵LR分數.712/.814低於.919；
test_432同區亦有67/69重複面板（IoU.876），不能把所有錯誤歸為偵測器。
HGB7候選在人工檢視明顯較差，維持研究對照，不以較高局部F1升格最佳。
已產出去重085候選（1881→1878）及獨立geom6候選（1881不變）；均未評分。
幾何修復確認v6a mask分離碎片經masks.xy連接產生自交，非新分類器畫框。
依使用者要求，主要研究轉回模型能力，幾何僅固定rulebase維護。

新增control/diverse/multiscale等預算續訓比較，保留scored parent及encoder凍結。
每組768views/epoch、15epochs、batch8，包含相同384真實views；
diverse補貼邊點、亮點附近點、局部方塊和橫直短條，normal與point背景成對。
multiscale另抽1/.75/.5倍率並同步變換所有GT框；原始loader的pixels/boxes/RNG
一致性已驗。原230驗證不變，另384views診斷來自8個與fit不重疊的場景。
舊模型完整1152次合成尺度測試已完成；灰local-box recall@.1從.4375降至
半尺度.2431，彩從.4028降至.2292；此為IoU.5局部框指標，不是官方成績。

使用者授權192.168.1.78 GPU0與/tmp2/richard/pv_detect；已搬移、驗證9174
個主流程檔案與1922個診斷檔案，環境版本對齊，兩步smoke均通過。
兩處理組正於GPU0併行，control後續自動跑，再重擬合9特徵分類器及預測。
systemd背景執行，原機自動同步日誌、結果及完成權重（驗SHA）；新診斷另排
背景接續。此時正式最高仍hotspot.46318，沒有新官方改善證據。
細節及命令見HOTSPOT_POSITION_DIAGNOSTICS_20261022.md。

2026-10-23：完成全1046張標註的第二個最終分類器候選。原最高分
manual-local偵測器不變、只重擬合9特徵分類器的版本選出1962片，五折場景
OOF F1 .54545，官方格式通過，尚未評分。另以pixel-balanced局部偵測器
抽取特徵，歷史212驗證F1 .75897（原manual-local同流程 .59524）；全1046
五折OOF AP/F1 .64975/.67937，門檻 .964829，test選924片。該偵測器以
AnyThermal encoder凍結、從manual-local初始化，使用多尺度手工熱區資料續訓
15輪；官方1046張只用來訓練面板分類器，非偵測器。新提交
`final_official_all1046_pixelbalanced_20261023_text_vlm_8287.json` 已完成
8287文字、格式通過，SHA256
41e83766ab0c84fda277ddac05785652f131f6b36c9bdc64cdf17b39525991df；官方分數
待回報，不因少於最高分版的1881片便推定優劣。context-14 ROI pooling 同期
15輪完成，但歷史212驗證F1 .55924，低於pixel-balanced，暫不採用。
詳見 `PIXEL_BALANCED_ALL1046_CANDIDATE_20261023.md`。
逐多邊形對照目前最高分版：新舊共有839片、舊版獨有1042片（偽彩783／灰259）、
新版獨有85片（偽彩33／灰52）；淨減957片，兩版域比例接近。這些數量無法
判定刪除的是誤報或漏檢。紅框抽樣網頁已產出並含先前人工指出的灰階難例，位置
`outputs/experiments/manual_local_hotspots_20261022/submission_review/all_test/pixelbalanced1046_compare/index.html`。
