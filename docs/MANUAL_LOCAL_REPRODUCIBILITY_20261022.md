# 已驗分版本重現與本機產物（2026-10-22）

提交manual_local15_text8287.json：F1_TEXT .99035、F1_TIoU .75184、
crack .90360、hotspot .46318、solar_panel .88874，使用者回報。
1881片hotspot（灰444、彩1437）。相對舊純模型hotspot .43993提升.02325。
加權總分依0.7/0.3計算為.823393；此總分是計算值，非平台直接回報。

## 可重現的範圍

- 原始已提交JSON可直接重傳，SHA256為
  `6dc9354bfcea786d194161fb5c60a0d2881130cd6b5a1924015e029a3503cee9`。
- 已保存偵測器、分類器、原始偵測結果、VLM回答快取及句庫。以快取重訓
  分類器／輸出定位後，再重播成因，已得到逐byte相同的正式JSON。
- 從頭訓練有固定seed、資料來源與參數，但未驗證另一次完整15輪訓練能
  得到逐bit相同權重。GPU/CUDA版本、批次及數值運算可能造成差異。
- 重新呼叫vLLM亦不保證回答完全相同。本次用temperature0、max_tokens8、
  8併發、model /workspace/llm_model；hotspot只選成因，並未選取定位框。

Git包含程式、資料來源metadata、場景分割、訓練曲線與雜湊。
**不包含競賽影像／標註文字、模型權重、VLM快取、句庫或完整提交。**
另機clone後仍需自行準備這些前置產物；不能只靠clone取得完整模型。
舊研究用VLM新呼叫腳本仍留本機，本次Git保存的是已驗分文字的確定性
快取重播入口，不宣稱公開了完整的新呼叫／句庫重選流程。

## metadata與必要輸入

`outputs/experiments/reproducibility_20261022/` 保存：

- official_partitions.json：fit636／calibration198／final212的場景與ID。
- official_manifest.json：1046張的路徑、標註檔SHA及場景metadata，沒有多邊形。
- external_local_manifest.json：舊Solar109＋CSD164／外部驗證110的來源路徑。
- data_protocol.json：504個生成視圖的背景來源、像素SHA、類型與mask路徑。
- training_plan.json：原始執行的資料量、參數及程式SHA；部分程式後續為了
  共用評估函式而重構，最初程式SHA不等於本次Git版本SHA，回放稽核另保存。
- control/augmented_metrics.jsonl：15輪實際訓練記錄。
- local_artifacts.sha256：私有權重、判斷器、輸入與提交檔的校驗清單。
- python_environment.txt：實際Python及套件版本；不是跨硬體確定性保證。

必要本機目錄包括data/raw/9_16_train_set、data/raw/9_30_test_set、
data/processed/yolo/solar_csd_local_hotspots、data/external/anythermal，
以及原best.pt、既有整片面板幾何JSON與上述metadata指向的來源。

## 檢查保存版本

在原專案根目錄：

```bash
sha256sum -c outputs/experiments/reproducibility_20261022/local_artifacts.sha256
```

最終模型：outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt。
分類器：同augmented/evaluation/judge.joblib。encoder逐tensor與父權重完全相同，
neck/RPN/ROI有訓練更新，見final_checkpoint_audit.json。

## 從資料重跑

僅在尚無產物的新工作目錄執行，勿覆蓋已驗分版本。先備妥上述輸入，
將official_manifest metadata放到原相對路徑，official_partitions放入
outputs/experiments/all_sources_joint_20261020/protocol.json的同名欄位。
既有protocol已含其他研究欄位時保留，不要直接覆蓋整份檔案。

```bash
.venv/bin/python -m scripts.pipeline.prepare_manual_local_hotspots \
  --output data/processed/yolo/manual_local_hotspots_20261022
bash scripts/tools/run_manual_local_hotspots_20261022.sh
```

runner訓練控制與擴增兩組，各15輪、768視圖／輪、1440步；固定encoder、
head LR2.5e-5。然後輸出兩組官方9特徵分類器及測試面板JSON。
生成seed為20261022（合成驗證20261023）。訓練背景只用fit636正常圖；
cal198另生成合成診斷，不參與梯度，final212不作生成。

主分類器用834張場景五折OOF決定門檻.9192132234260088，再固定套test；
不是調到1881片。額外held636/198、18特徵及轉色對照皆未進正式提交。

## 確定性重播成因

原VLM所有1937筆回答都已保存；12筆EO crack無法解析時沿用既有成因。
1881個hotspot全有可解析群組。句庫已凍結在本機text8287/sentences.json。

```bash
.venv/bin/python -m scripts.text.replay_cached_text \
  --base outputs/experiments/manual_local_hotspots_20261022/augmented/evaluation/candidate_model.json \
  --cache outputs/experiments/manual_local_hotspots_20261022/augmented/text8287/workspace/data/cache/text_vlm \
  --sentences outputs/experiments/manual_local_hotspots_20261022/augmented/text8287/sentences.json \
  --out /tmp/manual_local15_replayed.json \
  --expected-sha 6dc9354bfcea786d194161fb5c60a0d2881130cd6b5a1924015e029a3503cee9
```

輸出已存在時拒絕覆寫；缺快取或雜湊不同時失敗，不自動呼叫VLM。
該腳本限定本次已凍結答案；其他版本若有未解析hotspot需另保存fallback。

## 提交目錄

目前最佳入口為outputs/submissions/best/manual_local15_text8287.json。
其餘172份既存JSON搬入history/並逐檔驗證SHA不變；candidates及uploaded
保留相容目錄連結。root README、index.json及best/manifest.json列出成績、
狀態與來源。未刪提交；ready/目前沒有優先於新最佳的候選。

## Git檢查與hook

沿用使用者先前「直接推吧」所授權的.githooks/pre-commit替代設定。
core.hooksPath=.githooks。無可用Redmine infra原文，故不宣稱已核對該原文
全部安裝要求。OpenCV動態API與torch等套件採相同的pylint忽略模組設定；
不關閉重複程式碼警示，已收斂實際重複區塊。執行pylint、mypy與shell檢查。
具體回放包括分類器重新擬合、輸出所有物件欄位相同、官方格式、共享head
初始化一致及文字重播byte相同，見replay_audit.json與check_results.json。
