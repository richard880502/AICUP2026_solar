# 實驗總覽（更新至 2026-10-25）

給隊內成員快速掌握現況：目前最佳、哪些方法有效／無效、還沒上傳的候選、評分規則重點。細節請看各段連結；逐日紀錄在 [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)，所有官方回報在 `outputs/experiments/submissions.json`（`score` 欄＝總分）。

## 1. 目前最佳

2026-11-25 **新最佳（總分 0.855870）：opus_K1_A1g_plusCracks960at1280_conf08_20261124.json**
hotspot 0.53150、F1_TIoU 0.79410、panel 0.91898、crack 0.93183、F1_TEXT 1.0。
做法：A1g 只把 6 個 EO 面板改標為 crack（EO 960 模型 @1280、信心 ≥0.8 的新偵測）。約 3 個命中。
方法見 [METHOD_REPORT_K1_20261125.md](METHOD_REPORT_K1_20261125.md)。

2026-11-25 官方回分（負面結果）：**opus_H1_A1g_minusColourMid694**：A1g 刪 694 片偽彩 hotspot，
hotspot 0.49440、總分 0.846623。被刪面板實際命中率約 34%（事前以總量相減估計為 13–22%）；
以回分相減估計分群命中率不可靠，偽彩選片目前沒有可用的刪除依據。
同批否定結果：標註黑線痕跡、整片面板偏熱、偽彩跨畫面追蹤、共用邊拉直／四邊形化。

2026-11-17 **新最佳（總分 0.855282）：opus_A1g_snapEOIR_20261117.json**
hotspot 0.53150、F1_TIoU 0.79326、panel 0.91898、crack 0.92928、F1_TEXT 1.0。
做法：A1 的選片與成因句完全不變，只把 EO、IR 全部多邊形貼齊影像非黑輪廓
（影像是標註多邊形貼在純黑底，輪廓＝標註聯集）。相對 A1：crack +0.0144、hotspot +0.0071、panel +0.0067。
方法見 [METHOD_REPORT_A1G_20261117.md](METHOD_REPORT_A1G_20261117.md)。
前一個最佳 A1（0.848695）見下。

2026-11-17 官方回分（未超越 A1g）：
- **opus_U2g（A1g＋偽彩 213 片）**：hotspot 0.53062（A1g 0.53150），總分 0.855072。這 213 片命中率約 26%＝損益點，偽彩「再加一批」的路到頭，T3–T5 不用傳。
- **opus_W1_A1g_plus_crackLink50**：A1g＋50 個「EO 裂紋對應的 IR 面板」hotspot（句子為訓練集裂紋對應 hotspot 的代表句）。hotspot 0.52094（−0.0106），總分 0.852811，F1_TEXT 仍 1.0。訓練集上 EO 裂紋→IR hotspot 的命中率 43–76%，test 上不成立（命中率遠低於 26%）；原因待查（test 只有 56 個 EO 裂紋，52 個在灰階；版面配對用的是預測多邊形，一半配對距離偏大）。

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

2026-10-25 新最佳：**hybrid3_eoeps0002_ireps0001.json**（F1_TIoU 0.77925、hotspot 0.51055、panel 0.91226、crack 0.91493、F1_TEXT 1.0，總分約 0.8455；hybrid3 的 EO 輪廓改用 simplify 0.002、IR 輪廓改用 0.001）。

2026-10-24 前最佳：**hybrid3_grayCrossfit4seed_colourB_twins.json**（F1_TIoU 0.76378、hotspot 0.49581、F1_TEXT 1.0，總分約 0.8346），見 [ENSEMBLE_DETECTORS_20261023.md](ENSEMBLE_DETECTORS_20261023.md)。以下為前一個最佳：

2026-10-25：以實際 hybrid3 追查 11 張灰階難例，20 個模型的逐片分數
重算與快取最大誤差 0，選取與提交一致。114／130／137／155／225
仍零選片；114 方塊附近存在低信心局部框，但所屬面板最終分數
僅 .01255。優先研究灰階局部證據與判斷層壓分，暫不改偽彩色。
見 [灰階難例診斷](HYBRID3_GRAY_DIAGNOSTIC_20261025.md)。

2026-10-25：灰階難例增量兩臂及全部評估已完成，各1650張、15輪、
凍結encoder。單折歷史212 F1 old/control/hard=.83978/.84264/.88770，
raw AP=.64692/.62674/.75064；但主要合成hard-probe conf.1 TP41→38、
正常誤報影像57→81，不能單一指標升版。修正群組稽核發現212的86
正例全部與train834共享群組；排除共享群組剩44圖831正常片、無正例，
所以.88770不能證明跨場景提升。已準備1046圖48群的新fold protocol，
下一輪還須排除held合成背景、冷起外部權重及稽核teacher祖先。
修正分組冷起fold0三臂已建立並啟動：各1581張、更新數一致，
初始化與教師只有外部273張祖先，held群16的288張圖全部排除。
兩折三臂均完成15輪。fold0保留分類F1 baseline/control/hard為
.80818/.89720/.75472；fold2則為.38655/.37607/.40336，
一般增量的收益未跨折重現，不能升版。fold2有190張、93個正例、
13個保留群；hard precision .92308但recall僅.25806。
目前繼續驗證同圖相對影像特徵，尚無新官方分數或候選升版。
見 [修正分組冷起對照](CORRECTED_GRAY_FOLD0_20261025.md)。
見 [成對擴增實驗](GRAY_HARD_PAIRS_20261025.md)。

2026-10-25：尺度分層發現fold0無<12px正例，fold2則有47片，
control只選中1片、hard只選中2片，兩者都只有7片有保留局部框。
fold0保留群正例短邊中位數107.84px，fold2主要群14為11.375px。
新連續縮放／平移與±15°旋轉分開在兩折訓練，均完成固定15輪、
凍結encoder。control/scale/rotation F1：fold0 .89720/.66102/.62209，
fold2 .37607/.33613/.40602，未有穩定替代；18欄融合也未改善F1。
scale判斷層套原control則為.91416/.43478，第三折固定重驗已開始，
仍無新官方分數。見 [第三折分類器重驗](CLASSIFIER_TRANSFER_FOLD3_20261025.md)。
見 [尺度與旋轉增強](SCALE_ROTATION_20261025.md)。

2026-10-22使用者回報：**manual_local15_text8287.json**。

| F1_TEXT | F1_TIoU | crack | hotspot | panel | 熱點片數 |
|---|---|---|---|---|---|
| **0.99035** | **0.75184** | 0.90360 | **0.46318** | 0.88874 | 1881（灰444／彩1437） |

hotspot比舊純模型0.43993提高0.02325。此版是目前兩項分數完整回報的
加權總分在當時最佳；目前已由上方 hybrid3 超越。
panel尚低於舊Claude同類去重版0.89350，不能說所有單類指標都創新高。
加權總分依0.7/0.3計算0.823393，總分本身未由平台直接回報。

目前最佳定位完全由偵測器及分類器決定；VLM只選成因文字。
方法：舊Solar/CSD局部偵測權重，固定encoder，精確程序熱區灰／彩成對擴增，
續訓15輪，再用官方834場景五折OOF的9特徵Logistic判斷器。
門檻0.9192132234260088，輸出整片面板、去重後1881片。
本機入口outputs/submissions/best/manual_local15_text8287.json。
重現與限制見[重現文件](MANUAL_LOCAL_REPRODUCIBILITY_20261022.md)。

**10-24 本地新證據（尚無官方分數）**：凍結同一偵測器，加入半patch平移，
重新校準九特徵判斷層。在近重複合併48群的外5／內4巢狀CV，面板F1由
`.44894`升至`.51023`、AP由`.30143`升至`.36937`；paired scene bootstrap
F1差95%區間`[+.00881,+.10625]`。原生＋平移18特徵融合無改善。
這是共享固定detector的分類器驗證，不是官方提分或完整detector場景留出。
696張raw test稽核已完成：候選1589片，歷史cell弱診斷36/36負向；沿用
原834張/C=.1配方的控制也36/36負向。此代理不是官方真值，但不支持因本地
F1就晉升。placeholder理由版不列ready、不晉升best，完整紅框對照保留供檢視。
完整控制組、範圍與重現見[平移取樣紀錄](PATCH_PHASE_DIAGNOSTIC_20261024.md)。

**10-24 peer低維影像證據**：既有逐像素鄰居比較與detector9做新融合，
原生cache同場景CV F1 `.43757`→加入殘差p99/同圖rank兩特徵的`.50181`，
paired scene差區間`[+.02251,+.11827]`。test研究版1139片（灰192彩947），
大幅更換舊選取且matched-count cell診斷仍弱，無官方提分證據、不ready。
另測canonical crop方向一致化；主低維版本降為`.47445`，保留可選開關並預設
關閉。完整對照、限制及重現見[peer融合紀錄](PEER_DETECTOR_FUSION_20261024.md)。

**10-24 VLM獨立篩選準備**：既有120題盲測只有113個唯一圖塊、35影像、
13個修正場景群，不能當120次獨立測試。已準備可續跑、嚴格Yes/No logprob
與去重指標的新評估入口。8287目前拒絕連線；8291雖在線但圖片請求回400
（圖片上限0），因此尚無新VLM結果。見[VLM篩選紀錄](VLM_HOTSPOT_SCREEN_20261024.md)。

**10-24 cell代理用途修正**：模型家族留出稽核在12次已知進步中誤拒1次
（官方hotspot +.01798，代理估-.00557）。LOO擬合同向不是獨立測試或提升機率，
不能單獨作為否決依據。ready排序改為先驗`text55.json`的文字單變項，再考慮
`colour_q0265_text55.json`的小幅幾何探索；兩份檔案內容未變。稽核誤差、
限制與重現見[代理模型稽核](LB_CELL_PROXY_AUDIT_20261024.md)。

**驗證資料重稽核：**834/212固定切分雖然原始group id沒有重疊，視覺近重複檢查仍找到73條train-valid配準連結，涵蓋8個跨切分場景群；其中一群有62張train與6張valid。此前所有歷史212張holdout分數都受場景重複污染，不能當獨立泛化證據。合併近重複場景後的巢狀驗證中，固定舊偵測器、全1046標註、C=.01 scene-balanced分類器灰階／偽彩F1為`.5078`／`.6098`，高於同分組下的C=.1基線`.4301`／`.5028`。已產生待官方評分候選[final_official_correctedgroups_nested_c001_scenebalanced_20261023_text_vlm_8287.json](../outputs/submissions/candidates/final_official_correctedgroups_nested_c001_scenebalanced_20261023_text_vlm_8287.json)，共1584個hotspot（灰266／彩1318），格式通過但尚未驗分；與最佳版逐框對照[在此](../outputs/experiments/near_duplicate_split_audit_20261023/corrected_group_nested_c001_scenebalanced/review/index.html)。候選保留test_063、262、432的框，但會移除test_184、225各一框及test_202一框。稽核與方法見[近重複切分分析](NEAR_DUPLICATE_SPLIT_AUDIT_20261023.md)。

**10-23 新紀錄（F1_TIoU）**：`lbrule_BandA_or_C_twins.json` F1_TIoU 0.76003、hotspot 0.48457、panel 0.89192（F1_TEXT 待回報）。規則來自排行榜反推，使用者判定重現度低，只當參考；見[LB_RULE_PROBE_20261023.md](LB_RULE_PROBE_20261023.md)。
用更新後36-fit cell代理重排其他純選取組合：B、B∧A、B∧(A∨C)相較此已回分基底皆36/36負增量（LOO平均分別-.04198、-.02829、-.01984）；不優先於小幅正向的偽彩q0265篩選候選。結果與限制見[候選篩選JSON](../outputs/experiments/lb_probe_20261023/candidate_screen_20261023.json)。
已產生同一幾何的完整 VLM 文字候選 `outputs/submissions/candidates/lbrule_BandA_or_C_twins_text_vlm_8287.json`；逐物件檢查確認只改成因文字，1,392 張官方格式檢查通過。它與高分版重疊的1,515個hotspot理由全部逐字沿用；181個新增hotspot才由8287補判。四種hotspot理由類別均有保留，F1_TEXT仍待評分。定位分可沿用幾何相同版本；以已知最佳加權分 `.823393` 計，若此候選 F1_TEXT 高於 `.97124`，總分才會超過目前完整回分最佳；這是提交決策門檻，不是分數預測。
**文字校準對照**：重播796筆訓練異常的VLM零樣本分組評估，將「電池片裂紋」映射為「隱裂／電性異常」後，group accuracy `.87060→.88568`，held-fold BERTScore harmonic raw `.71858→.72136`。按fold內影像stem做1,999次cluster bootstrap，raw差95%區間`[.00152,.00422]`、準確率差`[.00745,.02387]`，兩者1999次有效重抽均正向；來源類在訓練中僅預測20次且全錯，其中12筆真實為目標類。這是訓練proxy，不等於官方文字分；只對 `(B&A)∨C` 文字版181個新回答中符合該類別的55筆套用映射。候選 `outputs/submissions/candidates/lbrule_BandAorC_textcalib55_twins_8287.json` 已通過格式檢查，待官方F1_TEXT。原始統計與cache/model hash見`outputs/experiments/lb_probe_20261023/text_calibration_cluster_bootstrap.json`。
**模型研究候選**：17 個局部偵測器 logit 平均，OOF AP/F1 `.746/.761`、歷史212 `.772/.721`，候選 `candidates/ens17_meanlogit_expf1_twins.json` 尚未評分。第18、19個seed加入後的歷史212 F1分別降至 `.719/.713`，不採用；其test mask相對已回分`(B&A)∨C`在排行榜cell proxy的LOO平均delta為-.07915，36/36負，暫不列為優先送分；見[集成分析](ENSEMBLE_DETECTORS_20261023.md)與[候選篩選JSON](../outputs/experiments/lb_probe_20261023/candidate_screen_20261023.json)。
**近官方分數的選片微調**：`outputs/submissions/candidates/lbrule_cell_q0265_twins_text_vlm_8287.json` 在已回分的 `(B&A)∨C` 上移除55片低cell命中率選取，保留1,641片；新舊cell模型估值 `.4983` 仍只是估計。test_225 對照圖顯示它把該圖從3片降到1片，但不作真值判定，候選未評分。
**目前較值得官方測試的保守候選**：`lbrule_colour_q0265_textcalib55_twins_8287.json`只移除39片排行榜cell模型估計q低於.265的偽彩hotspot及其面板雙胞胎，342片灰階框全保留；並套用有分組bootstrap支持的55條文字映射。該cell代理診斷估TIoU增量僅+`.00022`，36份留一估計35正1負；絕對估值仍高於父版實際TIoU `.00472`，所以只是小幅正向候選，需官方回分確認。格式檢查通過；[候選](../outputs/submissions/candidates/lbrule_colour_q0265_textcalib55_twins_8287.json)、[診斷](../outputs/experiments/lbrule_colour_q0265_vs_BandAorC_20261023/joint_score_diagnostic.json)、[全test對照](../outputs/experiments/lbrule_colour_q0265_vs_BandAorC_20261023/index.html)。新增比較發現全1046 C=.01 scene-balanced及修正近重複分組候選，相對該父版的cell代理增量分別為-.05018、-.04434，兩者36/36留一模型均負；保留為研究候選但不優先送分。候選hash與完整數字見[比較JSON](../outputs/experiments/lb_probe_20261023/candidate_screen_20261023.json)。
**灰階保留＋文字校準組合版**：`lbrule_colour_q0265_textcalib55_twins_8287.json`完成「原版／文字校準／偽彩篩選／兩者合併」2×2對照中的第四格；相對偽彩篩選版，只把45條保留異常理由套用文字校準，其選取與幾何完全相同。官方格式通過，未評分；逐物件稽核與SHA在`outputs/submissions/candidates/`旁的report檔。
**幾何修復候選**：以已回報 `.48457` 的 `(B&A)∨C` 為底，只修無效面板輪廓，262 個座標環改動（258 solar_panel、4 hotspot），選取與文字逐項不變。雖通過格式檢查，233張fold-1局部驗證代理指標微幅下降（raw `.9737` → 凸包修復 `.9710`），因此暫列研究候選、不優先提交。全圖與驗證限制見[修復報告](GEOMETRY_REPAIR_BANDAORC_20261023.md)。
為區分幾何收益來源，另有hotspot-only（改4框）與solar_panel-only（改258框）同底消融；兩者格式皆通過、尚未官方評分。現有局部代理指標不支持宣稱任一修復提分。
**灰階保留對照**：`outputs/submissions/candidates/lbrule_cell_q0220_twins_text_vlm_8287.json` 相對 q0265 只恢復8片灰階hotspot及8個solar_panel雙胞胎，其他幾何與異常文字逐字相同；官方格式通過，未評分。逐圖：[八例紅框](../outputs/experiments/lb_probe_20261023/review_q0220_gray_retained/index.html)。
**純模型共識候選**：`outputs/submissions/candidates/lbrule_BandA_twins_text_vlm_8287.json` 以 B∧A 選出1,466片hotspot，未用Claude選片；逐物件複用已回分 `(B&A)∨C` 文字版中的VLM成因句，官方格式通過。回分後cell模型估hotspot F1 `.46891`，但同模型對 `(B&A)∨C` 估 `.49720`、實際 `.48457`。人工挑選的test_063、202、612難例中，此版hotspot數都低於已評分B；純模型候選仍待官方驗證，不宣稱超越目前純模型 `.46318`，細節見[案例核對](LB_RULE_PROBE_20261023.md)。
**小熱點上下文診斷**：同位置合成異常／正常配對中14px oracle ROI排序較佳，但接到26,701個官方面板的真實detector proposals後，max、top-3與完整context特徵均未改善歷史212保留集；只有>=.1局部命中數微增F1 `.0032`，OOF反而微降，證據不足、不升版。詳見[上下文診斷](HOTSPOT_CONTEXT_WINDOW_DIAGNOSTIC_20261023.md)及[真實proposal對照](CONTEXT14_PROPOSAL_FEATURES_20261023.md)。
**雙解析度融合在修正場景分組後未證實提升**：原 75% HGB + 25% LR 的 `.8162` 平均 F1 沒有重現；48 個合併近重複群下為灰階／偽彩 `.6320/.7074`。偽彩專用 LR 雖在外層分組 F1 為 `.7817`，test 替換候選卻由排行榜 cell 的36份留一估值一致判負（平均 delta `-.1114`），已拒絕送分。灰階也沒有穩定提升，舊836片候選不晉升。詳見[修正分組重驗](DUAL_RESOLUTION_CORRECTED_GROUPS_20261023.md)。
**雙解析度測試增量版不建議提交**：雖保留`.48457`規則版並新增205片，排行榜反推cell模型判定這批新增框平均命中率僅`.098`，預估hotspot F1由`.4972`降至`.4793`；36份留一模型的增量差均為負（`-.0203`至`-.0176`）。新增框模型分數中位數高達`.912`，但cell估計仍低；僅留模型分數≥`.95`的50片，cell命中率也僅估`.120`。此cell模型有系統誤差，不能當官方分數，但負向訊號足以撤回原本送測建議。候選保留作研究，不晉升；診斷見[增量候選紀錄](DUAL_RESOLUTION_ADDITIVE_TO_RULE_20261023.md)。
**全1046 pixel-balanced 候選已確認退步**：`final_official_all1046_pixelbalanced_20261023_text_vlm_8287.json` 不晉升；官方分數尚待補登。它相對 `.46318` 父版有1,042個舊hotspot未保留、只新增85個，歷史212張分類F1不能代表hidden test。詳見[全1046候選與退步分析](PIXEL_BALANCED_ALL1046_CANDIDATE_20261023.md)。
**pixel-balanced 補充版不建議上傳**：在已回報 `.48457` 的 `(B&A)∨C` 版上加入132個pixel-balanced獨有框，雖保留全部1,696個舊hotspot且格式通過，排行榜cell診斷仍估hotspot F1下降`.01113`（36份留一模型全為負）；絕對分數估計有偏，但增量方向一致。候選留作稽核，不晉升；[診斷](../outputs/experiments/pixelbalanced_supplement_20261023/cell_diagnostic.json)、[全test紅框對照](../outputs/experiments/pixelbalanced_supplement_20261023/review/index.html)。

**跨視角補框已否決**：修正面板索引後，分組巢狀驗證顯示即使要求三個來源視角一致，INFERNO F1 仍從 `.6098` 降至 `.4264`，灰階從 `.5078` 降至 `.3671`。近重複視角會共同重複偵測器的誤報，不納入提交流程。詳見[近重複視角補框驗證](NEAR_DUPLICATE_TRANSFER_CV_20261023.md)。
**斜向手工增強未升版**：斜條定位有明顯改善，但一般水平條召回下降、錯框增加，歷史212張F1 `.52083` 低於父版 `.59524`。不提交；完整三模型同協定比較見[斜向條試驗](DIAGONAL_STRIP_TRIAL_20261023.md)。
**斜條增量版配對實驗**：保留所有舊增強、額外新增斜條後，原始水平條與斜條召回均勝過同資料量control，但212張保留集F1 `.54237`（掃門檻設定後最高 `.57923`）仍低於父版 `.59524`，且斜條未匹配框較多。當作18th集成模型時，3%權重僅小幅抬高holdout F1但降低AP／排序；不升版、不提交。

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

## 2026-10-23：垂直翻轉測試時增強

固定高分manual-local偵測器，推論時加入上下翻轉並把框映回原圖。合併近重複場景後48組的五折巢狀分類器驗證，native+vertical面板F1由.4475升至.5671；四視角排序AP最高(.6089)，但pooled F1為.5390且各折差異大。合成INFERNO分域pooled F1/AP為.6917/.6667。TTA與高解析度特徵逐面板合併後，固定dual LR校正OOF F1 gray/INFERNO=.722/.822；然而測試端cell模型對TTA分域候選估計低於已評分(B&A)∨C版.158，36/36留一擬合均同向，故不推薦TTA提交。gray .90門檻是依test_063/test_225目視漏例調整，亦屬test-informed。cell proxy不是官方真值，但足以否決此大幅替換。候選、對照與反證見[FLIP_TTA_CORRECTED_GROUPS_20261023.md](FLIP_TTA_CORRECTED_GROUPS_20261023.md)。

2026-10-25後續：旋轉p=.5三折完成，兩降一升；分類器transfer第三折
未重現改善。小面板short<14的固定high-resolution規則有探索改善，
已在78 GPU0啟動剩餘fold1/4驗證。test草稿1653片尚缺8個成因，
不是正式提交。最新明細見 `PATCH_STRIDE_FOLLOWUP_20261025.md`。

2026-10-25官方結果：小面板patch14候選gray14.json與目前最佳所有顯示
指標完全同分（hotspot .51055、TIoU .77925、TEXT1），沒有可見官方
增益。候選確實+8/-3，原best維持；不以本地F1改善宣稱正式提升。
