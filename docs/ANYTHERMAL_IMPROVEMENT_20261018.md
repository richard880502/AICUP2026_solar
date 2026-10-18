# AnyThermal 改進與研究候選（2026-10-18）

本輪已完成偵測器對照、面板判斷層、完整 test 推論與三份格式合格候選。
本地驗證點估計改善，但新候選尚未上傳 AIdea，不能宣稱隱藏 test 或官方 TIoU 已改善。
目前專案已有已驗分的 `final_official_claude_judged_s2_dedup_same.json`
（F1_TIoU 0.74779、hotspot 0.44627）；保留為官方最佳，不以本輪離線分數取代。

## 發現與對照

AnyThermal 是 DINOv2 ViT-B/14。此偵測器接 1×1 Conv、RPN、RoIAlign、
Faster R-CNN 的 MLP 分類／框回歸頭；只有 encoder 最後兩層及 LayerNorm 解凍。
沒有 FPN，偵測頭從零訓練，與完整 COCO 偵測預訓練的 YOLO 起點不同。

原 torchvision MultiScaleRoIAlign 把 stride 14 的尺度推成 1/16。
執行時已重現 scales=[0.0625]；固定成 1/14 後，保持其他訓練設定重訓。
另一個獨立對照是 aligned=True：在 token 值等於 patch 實際中心座標的線性場，
中心147的ROI取樣均值從154變147，且反向梯度有效。這是幾何測試，不是AP證明。
舊權重直接換尺度／對齊都退步，因此兩項均重新訓練，未直接替換舊權重的推論設定。

所有下表模型均完成15輪，seed0。外部驗證為同一批110張、328個局部熱點框，
Solar 69張187框、CSD 41張141框。AP50是來源分項的等權平均，非官方 TIoU。

| 配置／checkpoint目錄簡稱 | 外部 macro AP50最佳 | 最佳輪次 | 官方212圖面板分類AP |
|---|---:|---:|---:|
| 原 mixed `anythermal_v6a_solar_csd_hotspot_b8` | 0.02353 | 15 | 不作未見官方資料的轉移測試 |
| mixed固定1/14 `anythermal_v6a_solar_csd_roi14_b8` | 0.07752 | 15 | 同上，已用官方all-train |
| 外部local 448/640 batch8 `anythermal_solar_csd_local_roi14_b8` | 0.06365 | 14 | 0.13641 |
| 外部local 896/1280 batch2 `anythermal_solar_csd_local_roi14_896_b2` | 0.21234 | 13 | 0.12914 |
| 外部灰階local 448/640 batch8 `anythermal_solar_csd_gray_roi14_b8` | 0.06597 | 12 | 0.12091 |
| 外部local、aligned=True `anythermal_solar_csd_local_aligned_b8` | 0.09054 | 11 | 0.26574 |

mixed兩組使用原v6a＋Solar＋CSD、2819張1919框；local各組使用Solar109＋CSD164，
273張468框。官方整片面板框與外部局部框粒度不同，local支線刻意不混用兩種定位目標。
local與mixed每輪更新步數不同，不能把差異全歸因於標註衝突；高解析度也改了batch，
不能把其增益只歸因解析度。固定尺度mixed及aligned低解析度各自是較乾淨的單因素對照。
各配置目前都是單一種子。

縮放到448/640後，Solar／CSD驗證框短邊<14像素的比例為93.58%／92.91%；
v6a訓練框短邊中位數約114.6像素，局部外部框約7.7／11.9像素。
提高輸入解析度改善外部定位，但沒有改善官方整片面板的分類排序，證明兩者不可混為一談。

Solar178張都最接近INFERNO色盤、CSD205張低彩度。灰階對照僅反查Solar色盤，
不是還原校準溫度；原框、影像尺寸、train/valid分割全量核對不變。
NMS IoU .1/.2/.3/.5/.7對照仍以原.5最好，沒有採用更強去重當作模型改善。

## 分開學局部熱點與整片面板異常

主研究候選的流程為：

1. AnyThermal局部偵測器只用Solar＋CSD定位框訓練。
2. 固定此偵測器，用官方834張訓練圖的面板GT取得每片面板的局部框證據。
3. 使用信心、數量、相對面板面積與同圖內排名，共9個特徵訓練logistic判斷層。
4. StandardScaler只在訓練折擬合；LogisticRegression固定C=0.1、class_weight=balanced。
5. 門檻由834張內49個場景群的GroupKFold五折OOF預測決定；固定212張的11群不參與擬合或門檻選擇。
6. test使用既有面板幾何。先合併近重複幾何以避免排名偏差，再套同一判斷層，最後作同類去重。

主候選不是從舊v6a權重續訓，也沒有在局部偵測器內加入v6a合成框。
原始官方標註在第二階段提供整片異常監督，與外部小框分工；不混成同一個定位類別。
#29在test只提供幾何，原hotspot判斷不作特徵、訓練標籤或候選數量目標。
絕對位置、影像編號、場景編號都不作判斷特徵。

固定212張共有7514片GT面板、86片異常。此測試使用GT面板範圍，並非端到端TIoU。
下表F1門檻均從訓練資料決定，未依212張的最佳F1挑門檻。

| 方法 | 面板分類AP | F1 | 判斷門檻 |
|---|---:|---:|---:|
| local448原始最大框信心 | 0.13641 | 0.18831 | 訓練資料0.267386 |
| local448＋面板判斷層（主研究候選） | 0.24895 | 0.42520 | 訓練OOF 0.830529 |
| aligned448原始最大框信心 | 0.26574 | 0.32487 | 訓練資料0.091871 |
| aligned448＋同設定判斷層（備選） | 0.42060 | 0.26891 | 訓練OOF 0.808845 |

主判斷層訓練OOF F1為0.36441，aligned判斷層為0.31281。
aligned判斷層排序AP較高，預先決定的門檻卻有較低F1，不能只報AP而忽略校準。
主判斷層在同一212圖的合成INFERNO壓力測試，AP0.33424、F1 0.44503。
該壓力測試只改色盤並保留黑底，不能代替真實test的場景、對比或感測差異。

驗證集中只有2個場景群含異常（9片及77片）。1000次場景重抽樣保留107次無正例的抽樣，
主方法相對最大框信心的AP差95%百分位區間約[-0.0211, 0.1220]，F1差約[0, 0.2871]。
點估計上升，不代表已證明跨新場址的一般性提升；需要官方隱藏test分數。
`outputs/experiments/anythermal_improvement/validation_uncertainty.json`保留細節。

## 候選與抽樣

三份候選均未上傳，1392張影像完整、官方格式驗證exit0。
EO／crack不變；IR多邊形均取自原基線，原因文字維持固定模板。
只刪IR同類幾何重複，熱點數不因最後這步改變。

| 用途 | outputs/submissions/candidates/內檔名 | hotspot筆數 |
|---|---|---:|
| 優先研究驗分：面板判斷層 | `final_official_anythermal_local448_panel_judge_dedup_same.json` | 2126 |
| 保留「有局部框就映射」流程 | `final_official_anythermal_local448_allmapped_c001_dedup_same.json` | 8174 |
| 對齊版本的判斷層備選 | `final_official_anythermal_aligned_panel_judge_dedup_same.json` | 2855 |

全框版的偵測conf=0.01，之後沒有top-N或額外信心截斷；Faster R-CNN本身仍有每圖300框輸出上限。
面板判斷版使用學到的面板分類門檻，與全框版是兩個不同研究配置。
三份都尚無官方分數，不替換專案既有已驗分最佳。

- 主候選hash、各色域數量、EO／幾何／文字核對：
  `outputs/experiments/anythermal_improvement/candidate_audit.json`。
- 最後實際框圖：`outputs/experiments/anythermal_improvement/final_candidate_samples/`，
  309/280/075/013/259/400各有一張左右比較；右側直接畫正式候選內的hotspot物件。
- 主候選test_309：300個局部框→11個面板；075：65→1；400：28→0。
- 輸出模型權重、原始696張labels、判斷層joblib及分數報表均已保留於outputs。

## 重現與檢查

所有訓練args.json／metrics.jsonl保留於各checkpoint目錄，訓練入口：
`python -m scripts.pipeline.train_anythermal_detector`。
新輸出目錄預設拒絕覆寫；重跑請另取名稱。

```bash
cd /tmp2/richard/pv_defect
.venv/bin/python -m scripts.pipeline.infer_anythermal_detector \
  --weights outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt \
  --source data/raw/9_30_test_set/test/IR/image \
  --output outputs/predictions/NEW_RAW --device cuda:0
.venv/bin/python -m scripts.pipeline.anythermal_panel_candidate \
  --baseline outputs/submissions/uploaded/final_official_claude_judged_s2.json \
  --predictions outputs/predictions/NEW_RAW \
  --judge outputs/experiments/anythermal_panel_judge_local448 \
  --output outputs/predictions/NEW_CANDIDATE.json \
  --report outputs/experiments/NEW_AUDIT.json
.venv/bin/python scripts/analysis/dedup_same_label.py \
  --source outputs/predictions/NEW_CANDIDATE.json \
  --output outputs/predictions/NEW_SAME.json
.venv/bin/python scripts/pipeline/finalize_submission.py \
  --src outputs/predictions/NEW_SAME.json \
  --out outputs/submissions/candidates/NEW_FINAL.json
```

實際完成的檢查命令：

```bash
thermal_targets=(
  pvdefect/cli.py
  scripts/pipeline/train_anythermal_detector.py
  scripts/pipeline/infer_anythermal_detector.py
  scripts/pipeline/anythermal_panel_candidate.py
  scripts/pipeline/prepare_anythermal_gray.py
  scripts/analysis/anythermal_postprocess.py
  scripts/analysis/anythermal_detection_recall.py
  scripts/analysis/anythermal_official_transfer.py
  scripts/analysis/fit_anythermal_panel_judge.py
  scripts/analysis/deduplicate_hotspots.py
)
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers "${thermal_targets[@]}"
.venv/bin/mypy --ignore-missing-imports "${thermal_targets[@]}"
```

結果：pylint 10/10，mypy十檔成功。第三方動態API的pylint分析與缺少stubs的型別檢查
有上述選項限制，並以真實模型前向／反向、完整驗證與test推論補充。
未使用code-level pylint disable。
原有兩份已保存的去重候選與新helper逐物件一致，相鄰不同面板不合併；
色盤往返、六張重建影像逐像素一致、所有影像尺寸及標註不變均已核對。
訓練工作均已結束；目前缺的是三份新候選的官方成績，而非模型尚未訓練。

## 等待官方回報期間的差異核對

與已驗分最佳的680個熱點以IoU≥0.9近重合分組比較，主AnyThermal候選共有514個、
最佳版獨有166個、AnyThermal獨有1612個。既有候選的判斷不是GT，此結果不作訓練
標籤、不代表新增1612個是真陽性，也不作新候選可取代最佳版的證據。
詳見outputs/experiments/anythermal_improvement/best_candidate_comparison.json。
目前提交紀錄尚無新AnyThermal官方分數；六組訓練均已結束，待已交付候選的官方回報
才能判定隱藏test改善與後續方向，未另外啟動無法驗證效果的訓練。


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
