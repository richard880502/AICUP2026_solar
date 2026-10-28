# AnyThermal 面板影像與鄰居比較實驗

目前官方新版基準 F1_TIoU 0.74356、hotspot 0.43993。這輪固定局部
偵測器與原 9 特徵，檢驗影像特徵和鄰居差異是否能減少誤報。
不使用語言模型標籤，不把既有提交的 hotspot 判斷當作訓練答案。

## 預先固定的比較

- statistics：既有 9 特徵，作為相同程式路徑的重現基準。
- appearance：9 特徵加 768 維面板 encoder 特徵。
- context：再加入面板特徵減最近六片非重合鄰居特徵中位數。

外部資料訓練的 AnyThermal local448 第14輪權重保持凍結。
編碼器輸出為 768 維 patch tokens，在 stride14 特徵圖上按面板軸向外框
RoIAlign 3x3 後取平均，aligned=True 是本輪額外特徵讀取的座標設定；
沒有修改原偵測器的 aligned=False 偵測頭，也不重跑或改寫其原始框。
面板外框會包括多邊形外少量背景，這是本輪特徵的限制。

每種影像特徵獨立 PCA 16 維，再與 9 特徵一起標準化、Logistic Regression
C=0.1、class_weight=balanced。PCA、標準化、分類器全部在各訓練折內
擬合。近鄰只使用幾何與影像特徵，不使用任何面板異常標籤。
孤立面板／沒有不同位置的鄰居，其鄰居差異設為零。

沿用834張訓練、212張固定驗證，場景群49/11互斥；訓練採5折GroupKFold。
三組全部完成訓練 OOF 後，以 OOF F1 選擇組別及門檻，之後才計算固定
驗證集的結果。無局部框者機率設零，保持與原版相同的受控比較。
沒有增加以固定驗證集選擇 C、PCA 維度或門檻的搜尋。

驗證集只有兩個異常場景群，不足支持強跨場址保證。面板使用 GT 幾何，
這些指標是分類 proxy，不是官方 TIoU；彩色測試與灰階驗證仍有分布偏移。
測試候選只沿用既有面板幾何，清除原 IR 異常判斷，再套新分類器。

## 重現

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python -m scripts.analysis.anythermal_panel_appearance \
  --weights outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt \
  --split official --device cuda:0 \
  --output outputs/experiments/anythermal_appearance_official

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python -m scripts.analysis.anythermal_panel_appearance \
  --weights outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt \
  --split test --device cuda:1 \
  --output outputs/experiments/anythermal_appearance_test

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python -m scripts.analysis.fit_anythermal_appearance_judge \
  --cache outputs/experiments/anythermal_appearance_official \
  --output outputs/experiments/anythermal_appearance_judge
```

新輸出目錄不覆寫既有結果。官方分數必須另外驗分，本代理不具備 AIdea
上傳介面。

## 程式檢查

```bash
appearance_targets=(
  scripts/analysis/anythermal_panel_appearance.py
  scripts/analysis/fit_anythermal_appearance_judge.py
  scripts/pipeline/anythermal_appearance_candidate.py
)
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers "${appearance_targets[@]}"
.venv/bin/mypy --ignore-missing-imports "${appearance_targets[@]}"
```

三檔 pylint 10/10、mypy 成功，完整紀錄
`outputs/experiments/logs/anythermal_appearance_checks.log`。
第三方動態模組與缺少型別 stubs 有上述檢查限制，另外以真實特徵擷取補充。
鄰居特徵的順序等變性、平移不變性、均勻特徵為零與孤立面板為零均通過，
見 `outputs/experiments/anythermal_improvement/appearance_synthetic_checks.json`。
全部1046張官方IR影像均核對為640x512，與標註尺寸一致。

## 完成結果

| 組別 | train OOF F1 | valid AP | valid precision | valid recall | valid F1 |
|---|---:|---:|---:|---:|---:|
| statistics | 0.36441 | 0.24895 | 0.27458 | 0.94186 | 0.42520 |
| appearance | 0.60738 | 0.69535 | 0.72222 | 0.75581 | 0.73864 |
| context | 0.72315 | 0.94202 | 0.77143 | 0.94186 | 0.84817 |

只依 train OOF 選中的組別為 context；門檻 0.9521948224101382。
statistics 完整重現先前 OOF/validation 指標。context 固定驗證集
TP81 / FN5 / FP24 / TN7404；原版 TP81 / FN5 / FP214 / TN7214。
同樣召回下誤報減少190片，約88.8%。這仍是 GT 面板分類驗證，
不是官方 TIoU；不可把0.848當作預期官方分數。
影像編碼器和局部偵測框均固定，沒有使用 Claude 判斷訓練。
完整模型、OOF/valid機率與群組索引在
`outputs/experiments/anythermal_appearance_judge/report.json`。

## 真實測試分布與成對擴增對照

原 context 模型在合成INFERNO固定驗證圖 AP0.87644、F1 0.80226，
原門檻0.9521948224101382完全不變。此測試沒有調參，不代表真實彩色泛化。
真實測試只選118個唯一面板（彩色75、灰階43），兩種域都比9特徵版保守。
不能用預測數量推斷準確率。抽樣圖顯示 test_075 的局部亮點、
test_309 多個局部亮點未入選，故有漏報風險；不是新增人工GT。
預覽：outputs/experiments/anythermal_improvement/appearance_comparison_samples.jpg。

原版候選已通過官方格式檢查：
`outputs/submissions/candidates/final_official_anythermal_appearance_context_dedup_same.json`。
118 hotspot、56 crack、1392 image keys；EO逐物件不變、面板座標是原候選子集。
SHA256 `890199b730a240ab3d4edf410a3d4d74db3e2db036cd4604194342357e33ab80`。
此為研究候選，未上傳，不取代已驗分最佳。

接續固定context架構，加入官方訓練圖的合成INFERNO版本。
偵測器仍完全凍結，灰階／偽彩色均使用實際重新推論的9特徵與encoder特徵。
只追加834張訓練圖的特徵；212張驗證圖的偽彩色特徵不進入擬合或PCA。
兩個影像版本保留相同scene group，一起進出OOF折；門檻只由擴增訓練OOF決定。
不再搜尋架構或超參數，單獨檢查色彩擴增效果。擴增後OOF包含兩種視圖，
不能把其分數當作兩倍獨立資料量；會另外回報原始／擴增視圖的OOF結果。

```bash
.venv/bin/python -m scripts.analysis.anythermal_official_transfer \
  --weights outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt \
  --output outputs/experiments/anythermal_official_features_colour_all \
  --split all --false-colour --device cuda:1
.venv/bin/python -m scripts.analysis.anythermal_panel_appearance \
  --weights outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt \
  --split official --false-colour --device cuda:0 \
  --features outputs/experiments/anythermal_official_features_colour_all/report.json \
  --output outputs/experiments/anythermal_appearance_colour_all
.venv/bin/python -m scripts.analysis.fit_anythermal_appearance_judge \
  --cache outputs/experiments/anythermal_appearance_official \
  --augmentation-cache outputs/experiments/anythermal_appearance_colour_all \
  --modes context --output outputs/experiments/anythermal_appearance_judge_augmented
```

特徵快取改用未壓縮NPZ，避免壓縮浮點陣列耗時；數值與讀取介面相同。
此修改後另跑pylint 10/10、mypy單檔成功，紀錄
`outputs/experiments/logs/anythermal_appearance_cache_checks.log`。

## 成對色彩擴增完成

固定context，追加19187片訓練面板的偽彩色視圖，訓練共38374列、
驗證7514列保持不變。49/11群互斥，兩視圖一起進出同一場景OOF折。
門檻0.8987507632345306由混合訓練OOF決定。
混合OOF F1 .72963；原始視圖OOF .72035、偽彩色視圖OOF .73864。
原context原始OOF .72315，兩個視圖不能當作兩倍獨立資料。

| 版本 | 原始驗證F1 | 合成INFERNO驗證F1 |
|---|---:|---:|
| 原9特徵 | 0.42520 | 0.44503 |
| 影像＋鄰居 | 0.84817 | 0.80226 |
| 影像＋鄰居＋成對色彩擴增 | 0.79621 | 0.88889 |

擴增版原始驗證AP .94500、TP84/FN2/FP41，合成驗證AP .91155、
TP84/FN2/FP19；原始圖誤報較未擴增版多，但召回較高。
兩份均維持訓練OOF門檻，不依驗證集重新調整。
真實測試擴增版選174個唯一面板；原context選118個。這不是準確率，
不能據此保證隱藏test改善，也不能以合成偽彩色代替真實域驗分。
擴增版獨立輸出候選，保留未擴增版作對照，不自動取代目前官方最佳。
詳細分數與訓練視圖拆解：
`outputs/experiments/anythermal_improvement/appearance_augmented_summary.json`。

## 最終候選核對

擴增版：`outputs/submissions/candidates/final_official_anythermal_appearance_context_augmented_dedup_same.json`。
174 hotspot、56 crack、1392 keys，官方格式exit0。
EO逐物件一致、全部座標為原來源多重集合子集、固定hotspot文字不變，
抽樣圖與最終候選hotspot列表逐物件相同。
SHA256 `dc50a1c0cb93e20482450c44abd0f0e9e8740d1475b7718b4ed4c88e2106772e`。
彩色／灰階hotspot數：{'colour': 102, 'gray': 72}。
抽樣：outputs/experiments/anythermal_improvement/appearance_augmented_comparison_samples.jpg。
兩份均為尚無官方分數的研究候選，原最高分檔案保留。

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
