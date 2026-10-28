# 舊局部偵測器＋精確程序熱區擴增

2026-10-22。依使用者「可以先嘗試」已完成實作、資料與smoke稽核，正式訓練已啟動，尚未完成。

目的：不混入印度／ThermoSolar，以0.43993舊父權重為起點，隔離精確局部
熱區擴增效果。舊移植圖只有整片標註，這輪重建可保存實際熱區mask的
程序生成：point、strip、area與normal四種，各48個訓練幾何，灰／INFERNO
成對共384視圖（288正例、96負例）。mask由透視warp、加熱、飽和裁切及
量化後的實際亮度增量計算，閾值max(2,20%最大增量)，框為mask緊外接矩形。
正常對照保留相同灰／偽彩色處理，沒有任何人造熱區標記。

僅用官方fit636內「沒有任何hotspot標註」的正常影像作訓練背景；按場景、
影像、面板依序均勻抽樣。calibration198的正常背景另生成120視圖供合成
診斷，與訓練scene隔離；final212完全不作生成或訓練。原Solar/CSD驗證110
張保留並與合成診斷分來源報AP。這不是熱點物理真值，而是已知注入範圍。

兩組同一起點、seed、batch8、每輪768視圖／96步、15輪／1440步，重設AdamW。
凍結整個AnyThermal encoder，更新neck/RPN/ROI，head LR2.5e-5。擴增組
384舊資料重抽視圖＋384程序視圖；控制組768舊資料重抽視圖。相同總視圖／
步數，不是相同舊資料曝光量；這是50%替換擴增的對照。每輪hash驗證encoder
權重不變，主要比較固定最後一輪；best僅依舊Solar/CSD平均AP作次要保存。

分類器沿用舊九特徵、LogisticRegression C0.1、balanced、官方834張場景
五折OOF選門檻；不使用2772視圖分類器，避免同時改兩層。由於neck/heads
已看過部分官方正常背景，這個OOF只屬分類器，不等於端到端OOF；final212
雖未參與本次生成，但歷史已多次查看，仍不是新獨立驗證。沒有test真值、
數量調門檻或平台得分改善保證。評估會保存60場景結果、全片框候選、
官方格式檢查及309/252/255/049/097/184六張實際候選圖，文字先占位。

程式：prepare_manual_local_hotspots.py、train_manual_local_hotspots.py、
evaluate_manual_local_hotspots.py及run_manual_local_hotspots_20261022.sh。
產物根目錄outputs/experiments/manual_local_hotspots_20261022；資料在
 data/processed/yolo/manual_local_hotspots_20261022。GPU0另有程式，僅用GPU1。
先做504視圖mask/box與背景來源稽核、兩步訓練smoke，pylint/mypy與shell
檢查通過才啟動正式service。smoke張量峰值1.15GB，兩組在GPU1並行訓練，之後依序評估；不覆蓋原權重。


## 啟動查核

504個視圖獨立稽核通過：保存像素SHA、熱區mask與實際加熱量、正常
對照完全不變、灰／彩色配對、fit/calibration場景隔離。實際訓練背景
124張／35場景，驗證背景44張／8場景；灰／彩視圖不是獨立原始資料。
兩步GPU1 smoke通過，encoder權重hash完全不變，neck已更新，loss有限；
張量峰值1,148,284,416 bytes，不含其他程序或CUDA保留／driver空間。

Python檢查命令：

```bash
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers,cv2 \
  scripts/pipeline/prepare_manual_local_hotspots.py \
  scripts/pipeline/train_manual_local_hotspots.py \
  scripts/analysis/evaluate_manual_local_hotspots.py
.venv/bin/mypy --ignore-missing-imports \
  scripts/pipeline/prepare_manual_local_hotspots.py \
  scripts/pipeline/train_manual_local_hotspots.py \
  scripts/analysis/evaluate_manual_local_hotspots.py
bash -n scripts/tools/run_manual_local_hotspots_20261022.sh
git diff --check
```

結果pylint10/10、mypy三檔成功、shell/diff通過，logs在實驗根目錄。
service：pv-manual-local-hotspots-20261022.service，兩組training.pid及
training.log可核對各模型子程序。訓練完成前不把stage或本文件當成果。
無commit/push，Redmine git hook前置不涉及本輪未執行的提交。

## 原始驗證batch隔離修正

將110張外部驗證與120張合成驗證混成一個loader，會使最後不足8張的
CSD batch與合成影像共同padding，使初始CSD AP變成.08126074。
已將兩套驗證各用獨立loader，修正後精確重現舊父權重的Solar .03925693、
CSD .08804906，見initial_validation_parity.json。獨立驗證版兩步smoke
亦通過encoder不變與neck更新。這是評估流程修正，不是訓練成績改善。

舊service在第一輪完成前停止，初始化產物保留於
initialization_before_validation_batch_fix/；正式handle更新為
pv-manual-local-hotspots-v2-20261022.service。資料與預定1440步不變，
兩組都重新由同一父權重開始，沒有接續不完整的初始化。Python三檔
pylint10/10、mypy成功，最新log與source SHA在plan.json。

## 正式首輪與舊流程回放

兩組正式首輪均完成，encoder hash皆不變，初始四來源AP及encoder hash
完全一致，模型子程序皆核實存活。首輪擴增／控制約90.7／88.1秒，
預估剩餘訓練＋兩組完整評估約30–40分鐘，會依實際資源變動。
首輪舊共同來源AP擴增.06011、控制.06290；合成灰階AP .05166/.00860、
彩色AP .05893/.03683。這只是早期合成診斷，沒有平台提升結論。

舊高分權重的快取回放端到端完成：精確重現OOF門檻.8305291686579048、
歷史validation F1 .42519685與test選2126片，1392張、官方格式exit0與
六圖均產生。這是舊pipeline回放，不是新模型結果，無新VLM文字。
reproduction_audit.json在reference_old_pipeline_smoke/，正式啟動證據在
formal_start_audit.json，最新動態以service與各detector/metrics.jsonl為準。

## 完成訓練前預先固定的次要門檻對照

在兩組完成第5輪、尚未讀取最終模型結果前，新增獨立calibration版：
使用同一套9特徵與C=.1，fit636擬合分類器，calibration198選門檻，
final212只作歷史開發診斷。這198張的背景僅用於合成驗證forward，
不參與thermal detector梯度或主checkpoint選擇。此對照不替代原
834張5fold OOF主流程，用於揭露OOF與熱影像訓練背景重複的限制。

重用主流程官方特徵與test原始偵測，不另推論、不按test選片數調參。
產物另存held_judge_evaluation/，包含分類器、逐場景報告、模型候選、
官方格式與同6張圖；文字仍占位。程式evaluate_manual_held_judge.py與
監控runner run_manual_held_judge_20261022.sh，先作父模型cache回放。

獨立calibration副流程父模型回放完成：threshold .9048906413、選1785片、
歷史final AP .27550919／F1 .44311377，與既存A0同協定參考一致，
官方格式及六張圖通過，見held_reference_audit.json。這不是新的
平台成績。副流程監控service pv-manual-local-held-20261022已啟動，
等待主流程control/augmented各自的實際evaluation/complete.json。

新副流程檢查命令：

```bash
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers,cv2 \
  scripts/analysis/evaluate_manual_held_judge.py
.venv/bin/mypy --ignore-missing-imports \
  scripts/analysis/evaluate_manual_held_judge.py
bash -n scripts/tools/run_manual_held_judge_20261022.sh
```

結果pylint10/10、mypy一檔成功、shell語法通過，未修改原主評估流程。

## 第15輪完成與評估執行緒修正

兩組15輪／1440步已全部完成。擴增組原Solar/CSD均值.05618392，
控制.08406886，父權重.06365300；合成gray/colour擴增.43435/.43588，
控制.00516/.01016。合成定位能力提升不等於真實官方hotspot提升。

主評估入口漏設舊流程的torch.set_num_threads(3)，control評估在63個
CPU執行緒下約2.5分鐘只處理208張，GPU利用率偏低。已補回3執行緒，
保留全部15輪權重，將未完成的控制組評估移到evaluation_before_cpu_thread_limit/。
評估改用不訓練的finish_manual_local_hotspots_20261022.sh；目前主handle為
pv-manual-local-evaluate-v3-20261022.service，副為
pv-manual-local-held-v2-20261022.service。不重跑任何訓練更新。

修改入口pylint10/10、mypy一檔成功，log為evaluator_threads_pylint.log／
evaluator_threads_mypy.log；新runner與副監控shell均bash -n通過。
source SHA及最新handle以plan.json為準。

## 最終模型與分類器對照（2026-10-22）

兩組15輪／1440更新全部完成，239個state tensors形狀／鍵與父權重一致、
浮點有限。AnyThermal encoder逐tensor與父權重完全相同；neck/heads有更新。
詳細final_checkpoint_audit.json。主流程與獨立calibration流程均已完成，
以下為歷史212張開發集的面板分類指標，**不是官方TIoU或隱藏test得分**。

| 模型／分類器協定 | AP | F1 | test灰階 | test彩色 | test總數 |
|---|---:|---:|---:|---:|---:|
| 舊父模型9特徵／834 OOF | .24895 | .42520 | 716 | 1410 | 2126 |
| 控制續訓9特徵／834 OOF | .15617 | .28938 | 765 | 1439 | 2204 |
| 手工局部擴增9特徵／834 OOF | .44283 | .59524 | 444 | 1437 | 1881 |
| 舊父模型9特徵／636 fit＋198 cal | .27551 | .44311 | 520 | 1265 | 1785 |
| 控制續訓9特徵／636 fit＋198 cal | .13405 | .17040 | 304 | 722 | 1026 |
| 手工局部擴增9特徵／636 fit＋198 cal | .41991 | .58036 | 354 | 1191 | 1545 |

主擴增門檻.9192132234260088，仍是OOF決定，沒有按test數量調整。
與舊純模型2126片比，共同1466、新增415、刪去660。test_184長條片保留；
test_309 11→13、test_255 4→3、test_252及097仍0，不能說灰階已全部修好。
以真正舊純模型JSON為左側、主候選為右側的紅框圖在submission_review/；
其他evaluation/內沿用既有繪圖器的綠框左側參考為舊RBF幾何版本，勿混淆。

原Solar/CSD真實外部AP的擴增組反而低於控制組；因此目前只能說精確局部
擴增在兩種官方歷史開發協定有改善，尚不能宣稱隱藏test超越.43993。
本輪凍結encoder，證明差異不需encoder更新也能發生；neck/heads及資料
配比仍會改變結果。沒有證據把先前A2退步全部歸因於encoder被改壞。

### 保留舊訊號的18特徵次要對照

看到控制組9特徵結果後、讀取擴增組結果前預先記錄此對照。將舊9與新9
原始統計串接，Logistic C=.05；18維重複特徵的L2對應9維C=.1，避免純粹
因重複欄位放鬆正則。此等價是目標函數層次，不保證數值最佳化逐bit一致。
重複父模型回放834 OOF為2125片（原2126），歷史F1相同，AP差約2e-5；
636/198回放1764片（原1785），F1 .44377（原.44311），如實保留差異。

兩個偵測器任一有訊號即可進分類，不強制舊模型先有框；新增專項測試
確認new-only可以選、兩邊都無框拒絕、面板identity不符拒絕。沒有框聯集、
數量補足或test調門檻。兩種分類協定均輸出獨立候選及官方格式、6圖。

| 模型18特徵 | 協定 | 歷史AP | 歷史F1 | test總數 |
|---|---|---:|---:|---:|
| 舊＋控制 | 834 OOF | .30263 | .38821 | 1961 |
| 舊＋擴增 | 834 OOF | .40780 | .53378 | 1749 |
| 舊＋控制 | 636/198 | .36582 | .24277 | 3313 |
| 舊＋擴增 | 636/198 | .39644 | .51406 | 1309 |

18特徵未超越擴增9特徵，故本輪先產出預定主流程9特徵候選，不額外
產生多份VLM提交。完整數字、灰／彩分布與舊版重疊在comparison.json。

新程式檢查：

```bash
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers,cv2 \
  scripts/analysis/fit_manual_paired_judge.py
.venv/bin/mypy --ignore-missing-imports \
  scripts/analysis/fit_manual_paired_judge.py
bash -n scripts/tools/run_manual_paired_judge_20261022.sh
git diff --check
```

pylint10/10、mypy成功；父模型完整回放、new-only專項測試及6份新／舊
配對候選格式檢查成功。無commit；Redmine hook安裝不涉及本次未執行提交。

### 主候選文字處理

主候選augmented/evaluation/candidate_model.json已通過官方格式檢查，
1392張、1881 hotspot、56 crack；熱點文字先占位。新啟動
pv-manual-local-text8287-20261022.service，向192.168.1.79:8287/v1
以8併發、全新隔離cache處理1937個異常，保留所有非reason欄位。
預定提交outputs/submissions/candidates/manual_local15_text8287.json。
是否完成須核實augmented/text8287/audit.json與service，不能把此段預定當完成。

文字已於2026-10-22 14:12:17台北時間完成，service終止exit0。正式檔案
manual_local15_text8287.json，SHA256
6dc9354bfcea786d194161fb5c60a0d2881130cd6b5a1924015e029a3503cee9。
實際讀檔再次逐物件核對，所有非reason欄位完全不變；1392張、1881 hotspot、
56 crack、62424 solar_panel。1937個VLM答案中12個無法解析，全為EO crack，
沿用標準fallback；1881個hotspot答案皆可解析。官方格式通過，6.93MB。
新提交尚未由agent上傳，尚無官方分數；不能用本地AP宣稱目標已達成。
詳細augmented/text8287/submission_manifest.json，redbox圖為該提交同一定位。

## 提交後待分數期間：場景與顏色穩健性診斷

historical_robustness.json使用已凍結門檻，未重新擬合。212張共有11場景、
7514片、86正例，全部灰階；正例集中scene15（9片）、35（77片）。
擴增組真陽性81→75、誤報214→91，故F1改善主要是誤報下降，召回率
.94186→.87209。排除任一場景後F1仍改善，最小差+.08313，但5000次
場景成對bootstrap的差值2.5/50/97.5百分位為0/.15394/.20583，
88.64%重抽樣改善；這是歷史開發的描述，不能當新獨立泛化信賴區間。
驗證正例場景少且無彩色，不能從.59524推論真實彩色test改善。

因此新增analyse_manual_colour_stress.py，在同樣212張、同樣batch順序
分別推論native和INFERNO，對照parent及augmented，全部沿用既有9特徵
分類器及門檻。重新推論native避免僅比較不同batch padding的舊快取。
不訓練、不新增提交、不依結果調門檻；INFERNO只作轉色診斷，不等於
真實test測溫或實際palette。GPU1循序推論，service
pv-manual-local-colour-stress-20261022，產物paired_colour_stress/。

```bash
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers,cv2 \
  scripts/analysis/analyse_manual_colour_stress.py
.venv/bin/mypy --ignore-missing-imports \
  scripts/analysis/analyse_manual_colour_stress.py
```

pylint10/10、mypy成功。提交檔SHA保持不變。

### 配對轉色結果

service已結束exit0，4次212張推論均完成。兩模型重新native的AP/F1與
原快取逐值相同，確認本次batch組成沒有引入指標差異。INFERNO之下：

| 模型 | 灰階AP / F1 | INFERNO AP / F1 | 灰階 / INFERNO召回 |
|---|---|---|---|
| 舊父模型 | .24895 / .42520 | .33424 / .44503 | .94186 / .98837 |
| 手工局部擴增 | .44283 / .59524 | .63420 / .65833 | .87209 / .91860 |

固定原門檻，沒有任何再訓練或調門檻；新版在此程序轉色未崩潰。但
訓練augmentation同為INFERNO，這是指定轉色的敏感度診斷，不是未知
真實test palette的獨立證明。結果paired_colour_stress/complete.json
保存全部逐面板機率與影像ID，metrics_summary.json為精簡報告。

historical_decision_transitions.json記錄175個判斷翻轉；真陽性方面，
舊有9片漏掉、新增3片，淨少6片。validation_lost_positives.png顯示
9個官方GT正例的紅框局部與舊新機率；包含接近門檻者，仍不事後為這些
final開發例單獨降門檻。此圖是有GT的官方驗證集，不是test標註。

主要模型、判斷器與提交均保持原版本；下一個關鍵證據是平台新分數。

## 198張校準場景的配對轉色診斷

在歷史212張轉色結果已查看後，繼續檢查198張calibration，屬探索性
研究而非未觸碰的最終test。使用fit636訓練的held_judge_evaluation分類器，
不用包含198張校準影像訓練的834分類器。固定既有門檻：parent .9048906413、
augmented .9598611319；不因轉色重新選門檻。兩個模型各自native/INFERNO
保持198影像相同batch組成。此時僅診斷，不修改現有1881片提交。

analyse_manual_colour_stress.py新增--calibration，資料／judge選取分開。
pylint10/10、mypy成功；實際prepare配置測試確認兩模型皆精確198張，
與fit636/final212影像完全無交集。service
pv-manual-local-calibration-colour-20261022，log calibration_colour.log。
程式來源SHA在plan.json；本輪沒有新增訓練或commit。

### 198張校準結果與門檻重校準

配對推論全部完成exit0。新版沿用held636分類器原門檻.9598611319：
calibration198原灰階AP/F1 .66582/.82500，INFERNO .85582/.81106。
轉色提升排序，但沿用機率門檻反而降低F1及召回，不能直接推廣為提交。
僅用198張的INFERNO分數重校準門檻，得到.9659913969，校準F1 .82629，
召回.87129（原native .98020）；增益只有.00129，代價是少抓正例。
將此既有held636分類器及該門檻套到先前212張INFERNO特徵，歷史
AP/F1 .58211/.66341，相對native .41991/.58036。這些212圖已看過，
不能當新獨立測試；只作探索性結果。完整colour_recalibration.json。

未晉升轉色候選，未新增test推論或提交。保留manual_local15_text8287.json，
待官方回報再決定後續方向。新版與舊版判斷差異不能由模型分數尺度直接
比較；兩模型各自分類器門檻不同。既有提交SHA未改。

原門檻與重推native校準門檻可能相差數個1e-8，邊界處可翻轉個別判斷；
已保留原門檻／重校準數值，不宣稱calibration重推與舊判斷逐bit完全相同。
更新analyse_manual_colour_stress.py後pylint10/10、mypy成功；無commit。

## 官方已回報：新版改善成立

使用者於2026-10-22回報manual_local15_text8287.json成績：
F1_TEXT .99035、F1_TIoU .75184、TIoU_crack .90360、
TIoU_hotspot .46318、TIoU_solar_panel .88874。
與舊純模型.43993相比hotspot增加.02325，F1_TIoU增加.00828。
本文件先前「待回報」段落是歷史狀態，已由本次官方回報取代。
資料／偵測器／分類器／提交已保存；新最佳不包括18特徵、灰階推論轉色
或重校準研究版。文字仍由VLM選句，定位不依賴LLM。
重現入口與限制見MANUAL_LOCAL_REPRODUCIBILITY_20261022.md。
