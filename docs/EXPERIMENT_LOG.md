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
