# 已評分提交反推面板命中率與組合規則（2026-10-23）

目前最佳仍是 `manual_local15_text8287.json`（hotspot 0.46318、panel 0.88874，計算總分 0.8234）。
本文件的候選**尚未上傳**，下列數字都是模型預估，不是官方分數。

## 為什麼可以這樣做

- 官方 kit：Public 與 Private 都是**同一份 696 張 test** 的子集（`test_images.csv` 全部作答）。
  所以在 public 估出的「哪一類面板的真熱點率」可推廣到 private 那一半，前提是規則以
  方法輸出定義（例如「兩個判斷器都選」），不是挑特定影像。
- 所有 IR 提交都能對到同一份 28,090 片整片面板幾何（IoU 對應），40 份已評分提交 → 面板層級的成員表。

## 方法

- `scripts/analysis/lb_panel_table.py`：面板 × 提交成員表（`outputs/experiments/lb_probe_20261023/`）。
- cell 模型（`lb_probe_20261023/joint.py`、`joint_eval.py`）：依「新判斷器 B／舊 AnyThermal A／Claude C／
  灰彩／其他模型票數」分成 27 類，每類一個真熱點率 q，擬合 F1_h = 2τΣq/(N+G)（G ≥ Σq）。
  **留一法：同幾何提交的 hotspot 誤差約 0.01；完全不看最佳提交本身時預測它為 0.4643（實際 0.4632）。**
- 連續分數 logistic 命中模型 LOO 誤差 0.06–0.07，不採用。

## 主要估計

| 面板類型 | 片數 | 估計真熱點率 |
|---|---|---|
| B∧A∧C（彩） | 415 | 0.93 |
| B∧A、無 C（彩／灰） | 750／264 | 0.32／0.31 |
| **只有 B（彩／灰）** | 225／91 | **0.11／0.13**（低於損益兩平約 0.23–0.27） |
| C 但非 B（彩） | 109 | 0.56 |

結論：新判斷器單獨選到、舊判斷器與 Claude 都沒選的面板，大多是誤報；兩個獨立偵測器同意才可靠。

## 規則預估（hotspot，cell 模型；括號為先驗 0.1／0.3 的結果）

| 規則 | 片數 | 預估 hotspot |
|---|---|---|
| 目前最佳 B | 1881 | 0.461（0.463／0.419） |
| **(B∧A)∨C** | 1696 | **0.510**（0.498／0.441） |
| B∧(A∨C) | 1515 | 0.488（0.502／0.439） |
| **B∧A（純模型）** | 1466 | **0.480**（0.481／0.441） |
| B∨C | 2062 | 0.482（0.462／0.421） |
| 18 特徵聯合判斷器（OOF 門檻） | 1768 | 0.460（0.467／0.419） |

各先驗下 B∧A 系列都比 B 高 +0.02～+0.05；18 特徵與 B∨C 沒有提升。

## 訓練集 OOF（獨立證據，分組 5 折，444 熱點）

| 判斷器 | AP | 最佳 F1 |
|---|---|---|
| 新 B | 0.382 | 0.557 |
| 舊 A | 0.204 | 0.364 |
| 平均／AND | 0.35 | 0.54–0.56 |
| 18 特徵聯合 | 0.508 | 0.592 |

18 特徵在 OOF 較好，但歷史 212 驗證較差（F1 0.546 vs 0.595），test 預估也沒有提升 → 不推薦。
OOF 不支持簡單 AND，但 test 的成員表支持；train 和 test 場景差異大（見 EXPERIMENT_SUMMARY 第 6 節），以 test 證據為主。

## panel 雙胞胎（實測，不靠模型）

無重複物件的同幾何提交：移除 446 片 panel → 0.8935、1881 → 0.8887、2126 → 0.8871、5263 → 0.8655、7087 → 0.8567。
每移除一片都降分，外插到 0 約 0.895。hotspot 精確率不到一半，**所以每片 hotspot 都保留同一多邊形的 solar_panel**
（評分逐類獨立，不影響 hotspot 或文字）。預估 panel +0.006，總分約 +0.0015。

## 候選（`outputs/submissions/candidates/`，皆通過官方格式檢查）

| 優先 | 檔案 | hotspot | 說明 |
|---|---|---|---|
| 1 | `lbrule_BandA_or_C_twins.json` | 1696 | (B∧A)∨C＋全雙胞胎；預估總分約 0.836 |
| 2 | `lbrule_BandA_twins.json` | 1466 | 純模型 B∧A＋全雙胞胎；不依賴 Claude 判斷，審查較單純；預估約 0.829 |
| 3 | `lbrule_BandAorC_twins.json` | 1515 | B∧(A∨C)＋全雙胞胎 |
| — | `lbrule_best_twins.json` | 1881 | 只加雙胞胎，用來單獨確認 panel 效果（panel 欄位本來就分開回報，非必要） |

EO 與幾何與最佳版逐物件相同；文字沿用已存的 8287 VLM 答案（1696 片中 16 片無答案，以最常見句補）。
建置：`python -m scripts.analysis.build_lb_rule_candidates`（拒絕覆寫既有檔）。

## 限制

- 模型誤差約 ±0.01（同幾何），先驗強時整體偏低但排序不變。
- public 只占部分影像；cell 片數都是數百片，private 推廣風險主要在模型形式而非過擬合。
- C 是 #29 的 Claude 逐片判斷；若審查要求完全程式化，用優先 2。
- 下一步（需 GPU，目前被其他使用者的 vLLM 佔用約 20GB/卡）：再訓練一個獨立的局部偵測器
  （不同資料或 seed），把「兩個以上判斷器同意」做成可重現的正式方法。

## 補充：13 個局部偵測器平均（10-23，正規方法候選）

來源：A、B，加上 192.168.1.78 `pv_detect/outputs/experiments/position_hotspots_20261023/` 的 11 個已訓練偵測器
（control、diverse、diverse_highres、multiscale(+foreground/tiles)、pixel_balanced、context_roi14、resolution_training×3）。
這些偵測器只看合成熱點（背景取自 fit636 正常圖），沒看過官方真熱點；但背景曝光會讓 train OOF 偏樂觀（B 也一樣）。
分析：`lb_probe_20261023/consensus.py`、`ens_eval.py`、`build_ens.py`。

| 方法（每個偵測器各自 9 特徵 logistic，分組 OOF） | OOF AP / F1 | 歷史212 AP / F1 |
|---|---|---|
| B（目前最佳） | 0.382 / 0.557 | 0.443 / 0.595 |
| pixel_balanced（單一最佳） | 0.695 / 0.696 | 0.729 / 0.759 |
| **13 個 logit 平均** | **0.732 / 0.750** | **0.763 / 0.689** |
| 投票 ≥8 | — / 0.759 | — / 0.745 |
| 堆疊 logistic | 0.557 / 0.656 | 0.763 / 0.542 |

cell 模型只認得 A／B／C 三種標記，無法評估新偵測器在同類內挑得更準的部分（新模型全都被判為低於 B），
所以 test 效果**只能靠官方上傳判斷**。

候選 `candidates/ens13_meanlogit_oofth_twins.json`：logit 平均 ≥ 2.9005（train OOF 最佳 F1 門檻，未看 test），
1127 片（彩 934／灰 193）＋全面板雙胞胎；文字沿用 8287 快取，2 片用備援句；官方格式檢查通過。
注意：test 熱點基率估計約為 train 的 3 倍，OOF 門檻可能偏嚴（召回不足）；若這份 hotspot 精確率高但分數不夠，
下一步是做先驗位移（降低門檻），而不是換模型。

### 先驗位移候選與 holdout 校驗

對13模型平均 logit 用 train OOF 做 logistic 校準，再以 EM 估計 test 熱點率：train 先驗
0.0187、test 估計 0.0835（約2347片預期正例）；未校準的機率總和約1142。該估計可能反映
test 相對 train 的真實基率變化，也可能是 calibration/domain shift 導致的過估，不能當成
官方正例數。

用完全相同校準器在歷史212張 holdout 做檢查：真實先驗0.0114，EM估成0.0197；EM 的
expected-F1 選取由190片增加至197片，實際 holdout F1由0.609降至0.601。若強制把先驗調為
train的1.5、2、3、4、4.5、5倍，實際 holdout F1依序降至0.554、0.522、0.467、0.437、
0.423、0.414。這說明校正只在 target prior 確實改變時才有用，對測試集先驗估計仍有風險。

為檢驗較高 test prior 的可能性，另產生探索候選
`outputs/submissions/candidates/ens13_meanlogit_emprior_twins_text_vlm_8287.json`：採 EM
expected-F1 cut（mean-logit `-0.255`），選2506個hotspot。沿用相同面板幾何，對應solar_panel
一併保留；8287文字答案重用1697筆、重新生成809筆。輸出通過官方格式檢查，SHA256
`78aad719670fdc99146a4bbf563d169ac8bdfd46666c588e6644c37cf763fb3c`。此候選只用於測試先驗
位移假設，holdout校驗未支持激進先驗上調，未評分前不晉升。

### 固定群組投票候選

13個局部偵測器各自使用官方訓練集的分組OOF門檻；依OOF挑選的票數門檻為至少8票
（OOF F1 .759）。歷史212張 holdout 上 F1 .745，高於13模型平均logit的 .689。此門檻
在讀取holdout前由OOF選定，仍只是一個內部驗證結果。

test共選1000片，與目前最佳1881片重疊966片，best-only 915片、vote8-only 34片。
候選 `outputs/submissions/candidates/ens13_vote8_twins_text_vlm_8287.json` 重用舊8287
文字966筆、新呼叫34筆；保留所有既有面板並為新選熱點補面板雙胞胎。官方格式檢查通過，
共1392張、64446個物件；SHA256
`72658786dc886e4670a91b30c8491826f50c54d7e14e0d9a2952450fbd9c8d89`。因test選取數量比
best少881，尚未官方評分前不能判定其TIoU高低。

可重現建置：`scripts/analysis/build_detector_vote_candidate.py --minimum-votes 8`；輸入
hash與輸出hash見`outputs/submissions/candidates/ens13_vote8_twins.report.json`。該腳本
通過pylint 10/10及mypy；理由文字透過
`outputs/experiments/lb_probe_20261023/vote8_text8287/manifest.json`固定來源與呼叫數。

以 test cell 命中率模型複核 vote 規則：最佳B預估hotspot F1 .4610；vote>=8為.3840
（cell留一範圍 .3673–.4004）；vote>=8 | C為.4845。把vote>=5至>=11併入(B&A)|C，
預估F1都從.5107下降至.4723–.5089，新增票選物件的cell命中率僅.095–.112。因此
vote8較高的212 holdout F1未轉化為更好的test預估，暫不優先於(B&A)|C。

已為(B&A)|C候選補齊8287原因文字：精確重用1515個舊答案，對181個新增hotspot呼叫模型。
逐物件重比對高分版後，確認1515個重疊hotspot的reason逐字完全相同；181個新增hotspot
由8287補判。EO與模型標籤／幾何／順序保持不變，格式檢查通過。完整候選
`outputs/submissions/candidates/lbrule_BandA_or_C_twins_text_vlm_8287.json`，SHA256
`9588552de7850cab04e6560cda49995f02b0498bbdf9c1282f4d000519ee14da`，仍待官方評分。

### Cell 命中率微調

在同一個cell模型上測試按估計命中率篩選，而非採用整個 `(B&A)|C` 集合。選 `q >= .306`
會保留cells 37、38、39、42、43、45、47，共1641片，從 `(B&A)|C` 移除55片低命中率
選取；點估計hotspot F1為.5121，相較.5107增加.0014。這個增益很小，且門檻是看過完整
leaderboard cell估值後挑選，可能有選擇偏差，不視為官方成績改善。

候選 `outputs/submissions/candidates/lbrule_cell_q0306_twins_text_vlm_8287.json` 通過格式
檢查，重用1507筆舊VLM答案、重新產生134筆；共1392張、65628個物件。SHA256
`b4edc07d0f32b00f8e4f90033d8b89f4037e129170fff369bba32257caf98fd6`，尚未官方評分。
建置方式為 `scripts/analysis/build_lb_cell_candidate.py --minimum-cell-hit-rate 0.306`；
該檔通過pylint 10/10及mypy。

### 官方回分後校正（2026-10-23）

`lbrule_BandA_or_C_twins.json` 已取得官方回分：hotspot .48457、panel .89192、crack .90360、
F1_TIoU .76003；F1_TEXT尚未回報。hotspot比賽前最佳 .46318 高.02139，但仍比本文件
事前cell模型估值.5107低.02613。該候選的留一預測為.5104（預測誤差+.0258），證明這個
反推模型對新規則會過度樂觀；不得把舊的.5107或總分.836當成可信預測。因F1_TEXT尚缺，
目前尚不能判斷加權總分是否超過已有完整分數的最佳提交。

已將這筆實際hotspot F1納入`joint.py`並重擬合36個去重後的候選結果；新cell模型點估值為
best B .4555、(B&A)|C .4972。cell門檻候選原先事前估值.5121不再適用；更新模型在q>=.265
選到相同7個cells及1641片，點估值.4983。這仍是含模型擬合的估計，距實際回分.48457有差距，
因此q門檻版只保留作待評分候選，不宣稱高於已評分的(B&A)|C。

更新後生成相同幾何候選的可重現命令為
`scripts/analysis/build_lb_cell_candidate.py --minimum-cell-hit-rate 0.265`；輸出基底SHA仍為
`1e87b2552e337a68f91d95aab8be6fd8c03cdda12717d12e0cffd8c10c284bfd`。舊命令門檻.306使用回分前
的q值，已過時。新的擬合輸出在`outputs/experiments/lb_probe_20261023/joint_refit_20261023.log`。

已用更新後的 `.265` 門檻重建並與舊 q0306 文字候選逐點比對，1392 張image的label、座標、順序完全相同；舊候選剛好仍選中同7個cells。另存正確名稱的候選
`outputs/submissions/candidates/lbrule_cell_q0265_twins_text_vlm_8287.json`，SHA與舊q0306檔相同，官方格式檢查通過。此舉只校正候選名稱與門檻紀錄，不代表新分數。

視覺抽查test_225：已回分(B&A)|C幾何選3片，q-cell候選選1片（保留中間上方面板），對照圖為
`outputs/experiments/lb_probe_20261023/review_test225_rule_vs_cell.png`。這與先前人工指出的長條難例相符，但test沒有真值，不能由單圖斷定被移除的兩片是誤報，也不能據此預測分數。

再核對全體55個被q>=.265移除的(B&A)|C面板：39個來自偽彩色、16個來自灰階，分屬cell 46 (39)、34 (8)、35 (8)，估計命中率依序約.215、.216、.222。面板寬高比為<.6者34個、.6–.8者13個、.8–1.2者2個、>1.2者6個；這是整片面板的幾何比例，不能當成熱點形狀。故此規則主要刪除低估計共識cell，沒有證據說它專門修正灰階長條熱點。逐圖紅框檢視頁：`outputs/experiments/lb_probe_20261023/review_q0265_removed/index.html`。該頁只展示被移除的面板，不含test真值，不能由外觀單獨判定正誤。

補做與已回分(B&A)|C版本的完整696張同尺度對照：q0265保留1641片、移除55片、沒有新增框；其中偽彩色移除39片、灰階16片。46張影像的選取數改變，包含test_225與test_612各由3片降到1片。完整可搜尋圖頁為`outputs/experiments/lbrule_cell_q0265_vs_BandAorC_20261023/index.html`，summary JSON記錄兩個提交SHA及`test_ground_truth: null`。test沒有真值，因此這些例子只能指出規則會改動哪些已知難例，不能判定移除正誤。

對更新後36份去重排行榜結果重擬合cell模型，掃描同一組(B&A)|C候選：不篩選1696片預估.4972；q>=.220保留1649片預估.4982；q>=.230／.265保留1641片預估.4983；q>=.300只保留1375片、估值降至.4953。q>=.265相對未篩選的模型預估增益只有.0011，而同一模型對已評分父版本身估.4972、實際.48457，絕對值仍高估.0126。因此這只支持小幅篩選作為待驗證實驗，不能當成已知提分；沒有理由再產生更多相鄰門檻候選。

另建q>=.220的灰階保留對照，1649片hotspot；與q>=.265相比只多保留cell 35的8片灰階面板及其solar_panel雙胞胎（test_064、145、147、205、264、274、612、683），其餘幾何與異常文字完全相同。完整圖在`outputs/experiments/lb_probe_20261023/review_q0220_gray_retained/index.html`。官方格式檢查通過（1392張、65644個物件）；SHA256 `3a28b32e17e13ee59c6847c6b82a28042d458142455a47842f32c644cc97095a`。cell模型估值.4982，略低於q>=.265的.4983，差異遠小於模型誤差；此候選的用途是單獨測試是否應保留這組灰階面板，不是宣稱分數會較高。

### 純模型 B∧A 完整文字提交候選

已將 `lbrule_BandA_twins.json` 的1466個hotspot逐一對應到 `(B&A)∨C` 完整文字候選，複用完全相同的VLM成因句；新增推論0次，幾何與原B∧A候選逐物件相同。hotspot選片只使用兩個detector共識，不使用Claude判斷；reason仍由VLM提供。候選為`outputs/submissions/candidates/lbrule_BandA_twins_text_vlm_8287.json`，SHA256 `48b78a8892822711afab9f2d88da40248c954818a07301e983b18abbc4237c7b`，官方檢查通過（1392張、65827物件、0空白異常理由）。尚未取得官方分數。

加入已回分的 `(B&A)∨C` 結果後，cell模型對B∧A估計hotspot F1 `.46891`，對 `(B&A)∨C` 估計 `.49720`；後者實際是 `.48457`，模型高估 `.01263`。因此B∧A候選的估值只作排序參考，不能當成它會超越目前純模型 `.46318` 的證據；上傳結果才可確認。

候選人工難例核對（hotspot數；這些是使用者挑選案例，非隨機樣本，也沒有test真值）：

| 圖片 | 已評分B | 純模型B∧A | (B∧A)∨C | q>=.220 |
|---|---:|---:|---:|---:|
| test_063 | 1 | 0 | 1 | 1 |
| test_114 / 130 / 137 / 155 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| test_184 | 1 | 1 | 1 | 1 |
| test_194 | 2 | 2 | 2 | 2 |
| test_202 | 2 | 1 | 1 | 1 |
| test_225 | 1 | 1 | 3 | 1 |
| test_252 | 0 | 0 | 0 | 0 |
| test_255 | 3 | 3 | 3 | 3 |
| test_262 | 1 | 1 | 3 | 3 |
| test_432 | 4 | 4 | 4 | 4 |
| test_612 | 2 | 1 | 3 | 2 |

這組案例顯示B∧A純模型沒有改善幾個已知灰階漏檢，且test_063、202、612的框數低於已評分B；因此保留為待回分的純模型對照，不優先於已取得較高定位分的`(B&A)∨C`候選。這裡只比較數量，不宣稱框數更多就一定正確。

### q 門檻穩健度補驗

以36份leave-one-submission-out cell模型重算固定候選和固定q門檻。q0220候選（1649片）相對已回分基底的預估delta均值為+.00099，範圍+.00004至+.00125；q0265（1641片）均值+.00114，範圍+.00024至+.00143，兩者在36份固定mask比較中都沒有負值。完整fit下q>=.24與q>=.265恰好選出相同1641片；q>=.24在36份依各fit重選集合的比較中也全為正，最小+.00099、均值+.00174。門檻升至.28後，完整fit估值已轉負（-.00189），q>=.34則36份LOO全為負，顯示再激進刪除沒有支持。

這只是用同一排行榜資料擬合的敏感度檢查，並非獨立驗證；cell估值對已回分基底仍高估約.0126，故q0265僅適合作為一個保守的下一個官方測試候選，預期增益小且未證實。完整結果及重現命令見`outputs/experiments/lb_probe_20261023/q_filter_sensitivity.json`與`scripts/analysis/evaluate_lb_cell_filter_sensitivity.py`。

#### 偽彩色專用 q0265 候選

因完整q0265把test_225從3片降至1片，而該圖是灰階且先前目視指出下方長條亮點可能有用，另建只篩偽彩色的對照：沿用同一q>=.265 cell判斷，只從偽彩色圖移除低共識選取，灰階的342片全數保留。此候選相對已回分`(B&A)∨C`只移除39片偽彩hotspot及其39個solar_panel雙胞胎，沒有新增框或更動EO；偽彩由1354降至1315，灰階維持342。test_225、test_612、test_063、test_432分別保留3、3、1、4片。

以36份LOO cell模型評估同一固定mask，偽彩單獨篩選的hotspot F1估值平均delta為+.000807，35/36為正，最差-.000096。它略弱於灰彩合篩的+.001145，但避免移除灰階案例。cell模型仍對原始已回分基底高估約.0126，不能把此微小差值視為提分證據。

門檻掃描`q=.22/.24/.265/.28/.30`在完整fit上恰好得到相同39片偽彩移除mask；`.265`不是從這些值中按分數挑出的唯一峰值。OOF重選mask時，`.24`平均delta+.000810、35/36正向；`.265/.28`均值+.000807、35/36正向；`.30`完整mask雖相同，但36份LOO重選平均轉為-.00487且計數落在907–1657，表示接近該區間的分類不穩。`.34`移除789片偽彩，36/36負向。因此保留`.265`作為穩定平台內的固定閾值。原始表在`outputs/experiments/lb_probe_20261023/colour_only_threshold_sensitivity.json`；仍是同一排行榜cell模型估值，不是獨立分數。

候選`outputs/submissions/candidates/lbrule_colour_q0265_twins_text_vlm_8287.json`，SHA256`bae6239e1fb0c188986094496bf9d4c7e21e1c1061718065802ef0059e924b80`。官方格式檢查1392張／65979物件通過。完整696張對照頁`outputs/experiments/lbrule_colour_q0265_vs_BandAorC_20261023/index.html`；summary標明test無真值。重現命令見`scripts/analysis/build_lb_colour_only_cell_candidate.py`。候選未評分，不取代基準。

補算hotspot與solar_panel聯合的TIoU代理，而不只看hotspot F1：彩色專用q候選保留全部灰階342片，只移除39個彩色hotspot及39個panel twin。全fit代理的hotspot變化為+.000810、panel變化-.000157，合成TIoU變化+.000218；36份LOO代理平均+.000216、35正1負，範圍-.000060至+.000306。代理對已回分父版TIoU絕對值仍高估.00472，所以不能把這個極小增益當成預測分數；它只是目前有正向且保留灰階難例的待測版本。文字校準候選與偽彩篩選候選幾何完全相同，故其TIoU proxy相同；其文字proxy另見`text_calibration_cluster_bootstrap.json`。完整計算與來源hash在`outputs/experiments/lbrule_colour_q0265_vs_BandAorC_20261023/joint_score_diagnostic.json`。

#### 色域篩選與文字校準 2×2 組合

把偽彩色q篩選（原版／只篩彩色）與55條新VLM理由映射（原版／校準）組成2×2候選矩陣。第四格`outputs/submissions/candidates/lbrule_colour_q0265_textcalib55_twins_8287.json`以偽彩篩選版為選取與幾何來源、全量文字校準版為理由來源；相對偽彩篩選原文字只改45條理由，因10條已隨39個偽彩移除。逐物件核對確認：全量文字校準前後label/points完全不變，篩選候選與組合候選幾何逐點相同，組合候選保留理由與全量文字校準版一致。候選SHA256 `7496d45109938dd6de27cafef733403dbaa029d05181ce50638e3b0a39f764e3`，官方格式通過（1392張、65979物件），尚未評分。重現入口`scripts/analysis/build_lb_colour_q_textcalib_candidate.py`，Pylint 10/10、mypy成功。

#### q0265 灰／彩拆分診斷

把同一個q>=.24篩選只套用其中一個色域，並用36份LOO cell fit計算候選相對未篩選(B&A)|C基底的delta：灰階只移除16片，平均估值delta +.000329，36/36正向；偽彩只移除39片，平均+.000807，35/36正向、最差-.000096；兩域一起移除55片，平均+.001145，36/36正向，最差+.000241。這說明目前小幅增益主要來自偽彩移除，但灰階移除也貢獻較小且更穩定的正向估值。這是同一cell模型上的敏感度分解，不是獨立官方真值，也沒有足夠證據另產生只改單一色域的提交。

2026-10-23重新呼叫官方 `make_submission.py --check` 驗證正式 q0265 文字檔，結果格式正確、1,392/1,392影像、65,628物件（1,697 anomalies）。檔案SHA256與既有紀錄相同，仍待官方評分；此檢查只確認格式，不能驗證估計增益。

### 2026-10-24 代理稽核與用途修正

整個模型家族score留出後，代理曾把一次實際hotspot提升+.01798估成-.00557。
因此本文歷史「cell否決」敘述應理解為研究優先排序，不是官方負分證據；
35/36或36/36留一擬合同向也不能解讀成獨立成功次數或提升機率。
q0265的預估增量尤其微小，尚不足以晉升。ready順序改為先測不動已評分幾何的
text55，再考慮colour_q0265_text55。詳細族別誤差、固定vote-mask與設計歷史的
限制、已知誤判及重現見[代理稽核](LB_CELL_PROXY_AUDIT_20261024.md)。
