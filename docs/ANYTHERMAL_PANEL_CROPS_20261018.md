# AnyThermal 固定尺寸面板裁切對照

前一輪全圖token的面板池化特徵提高場景OOF與固定驗證分數，但真實test
候選較保守，抽樣有局部亮點未入選。尺寸核對顯示此收縮橫跨不同尺寸，
不能單憑「test面板較小」解釋。本輪測試局部裁切，檢查全圖風格／位置
依賴是否影響泛化；此為待驗證假說。

## 固定設計

- 同一個external-only AnyThermal local448 第14輪權重，全程凍結。
- 按面板多邊形遮掉框外像素，裁切可見軸向外框。
- 長邊統一為縱向，再縮放至112×112；不做每片獨立亮度拉伸。
- 使用既有CLIP mean/std，直接編碼8×8 patch，忽略CLS，取64個patch均值。
- 768維面板特徵加最近六片面板特徵中位數差異；原9偵測統計保持不變。
- 沿用同一834/212影像切分與49/11場景群，先固定context架構、PCA16/16、
  C=0.1與class_weight=balanced，門檻由train場景OOF決定。
- 原始偵測框、資料標籤及測試幾何來源保持相同；不以test預測作GT。

裁切會改變長寬比，且保留多邊形遮罩邊緣，不能保證完全排除形狀／來源捷徑。
鄰居差異從同一圖不同面板獨立裁切特徵計算，不帶入異常標籤。
212張驗證的異常只在兩個場景群，GT面板分類分數不是官方TIoU。

新增representation識別，fitter與candidate拒絕混用全圖池化／裁切特徵；
舊快取及舊分類器缺欄位時維持whole-image-roi相容行為。

## 命令

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python -m scripts.analysis.anythermal_panel_crops \
  --source-cache outputs/experiments/anythermal_appearance_official \
  --output outputs/experiments/anythermal_crops_official --device cuda:0
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python -m scripts.analysis.anythermal_panel_crops \
  --source-cache outputs/experiments/anythermal_appearance_test \
  --output outputs/experiments/anythermal_crops_test --device cuda:1
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python -m scripts.analysis.fit_anythermal_appearance_judge \
  --cache outputs/experiments/anythermal_crops_official --modes context \
  --output outputs/experiments/anythermal_crops_judge
```

程式已實作，三檔pylint 10/10、mypy成功。遮罩外像素不變性、整體平移
不變性、不可見多邊形拒絕、真實encoder有限2×768輸出及相同裁切特徵
一致性均通過，見outputs/experiments/anythermal_improvement/crop_smoke_checks.json。
完整官方／test裁切特徵已啟動，OOF尚未開始，不宣稱改善。

```bash
crop_targets=(
  scripts/analysis/anythermal_panel_crops.py
  scripts/analysis/fit_anythermal_appearance_judge.py
  scripts/pipeline/anythermal_appearance_candidate.py
)
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers "${crop_targets[@]}"
.venv/bin/mypy --ignore-missing-imports "${crop_targets[@]}"
```

第三方動態模組與未安裝stubs有上述忽略設定限制，以實際encoder推論補充。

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
