# 原高分 hotspot 方法加入完整印度標註資料

依使用者要求，今天取得的資料作為原方法的補充，不改成 MIL。
主線是已驗分 hotspot TIoU 0.43993 的 AnyThermal Faster R-CNN
local448/640、stride14 pooling，加原9特徵 Logistic Regression。
該官方分數屬於原版；本輪候選尚無官方成績。

續訓起點已實際核對：`detector/initial_metrics.json` 的 Solar AP50
0.03925693094149821、CSD AP50 0.0880490646397792、平均
0.06365299779063871，與原訓練紀錄第14輪（原best）完全一致。
2026-10-20 13:14 UTC已實際進行第1輪更新，step100 loss
0.03678130358457565，非僅啟動排程。這不代表新候選已完成或有新成績。

## 固定資料與方法

| 階段 | 影像數 | 用途 |
| --- | ---: | --- |
| 原 Solar/CSD | 273 | 保留，從原 best.pt 續訓 |
| 印度 Plot16/17 | 1153 | 今天完整核對的新增標註影像 |
| 獨立訓練影像合計 | 1426 | 原資料每輪4次，印度每輪1次，共2245次曝光 |
| 原外部驗證 | 110 | 原 Solar69、CSD41；選 detector 權重 |
| 印度 Plot18 | 200 | 排除於訓練和選權重 |
| 官方標註資料內部fit子集 | 834 | 重抽特徵、重訓9特徵判斷層及5-fold scene OOF門檻 |
| 官方標註資料內部開發子集 | 212 | 評估，不調 test 預測數 |
| test IR | 696 | 原始影像推論；加 EO 共1392筆正式提交 |

官方標註資料共1046張；834／212是內部分組，不是官方原始train/dev切分。
其後另以全部1046張重訓分類器的候選及OOF門檻見
`ALL_OFFICIAL_1046_FINAL_JUDGE_20261023.md`。

15輪、batch8。encoder/head學習率分別2.5e-6、2.5e-5，為原版0.25倍。
保留原水平、垂直翻轉。每輪完整遍歷新增1153張；不加入合成圖。
不把 MIL、既有 test 異常標籤、LLM 判斷當作訓練或選片目標。
原9特徵判斷層重新訓練，使用預設無 scene 加權設定，並重新校準門檻。

## 持續執行與輸出

主服務 `pv-highscore-india-full-20261020.service`；
檢查服務 `pv-highscore-india-review-20261020.service`。
主目錄 `outputs/experiments/highscore_india_full_20261020/`：

- `protocol.json`：原權重SHA256、完整資料ID與固定設定。
- `train.log`、`detector/initial_metrics.json`、`detector/metrics.jsonl`：
  載入原權重的初始驗證、各輪loss與原外部驗證AP50。
- `detector/best.pt`：本輪驗證最佳權重，另保留last.pt。
- `official_features/report.json`、`judge/`：新特徵與新判斷層。
- `test_raw/labels/`：696張原始偵測結果。
- `candidate_audit.json`：判斷層的每片面板分數與門檻。
- `submission_review/audit.json`：官方格式、幾何、文字來源與SHA256。
- `submission_review/test_309.png`、`overview.jpg`：從最終JSON直接畫框。

提交檔已寫入 `outputs/submissions/candidates/`：

- `final_official_highscore_india_full_20261020.json`：模型原始選片。
- `final_official_highscore_india_full_20261020_text_reviewed.json`：
  選片不變，恢復相同面板可用的新版文字，作為最終待提交候選。

原有hotspot保留已知新版文字，新選片只在同圖且座標完全一致時重用先前
影像文字；沒有相符文字則沿用固定說明並在audit記錄fallback。
未呼叫新的VLM，不能聲稱沿用原官方F1_TEXT成績。EO與crack物件完全保留。
已讀取audit及目視抽樣，確認圖上標記來自最終JSON，非局部偵測框。

## 檢查

修改過的Python檔需執行pylint及mypy。資料準備與trainer兩檔已通過
pylint10/10與mypy；新增review同樣通過pylint10/10與mypy。
兩個runner通過`bash -n`。無本輪commit或push。

## 最終結果：2026-10-20台灣時間22:26完成

15輪完成，原110張外部驗證選出第12輪權重。所有696張test IR已推論。
判斷層使用新偵測器特徵重訓，仍為原9特徵、C=0.1、無scene加權的
Logistic Regression，門檻0.368287794745548來自訓練場景OOF。

| 指標 | 原高分方法 | 本輪增量續訓 |
| --- | ---: | ---: |
| 原外部驗證detector平均AP50 | 0.06365 | 0.10735 |
| 官方212張開發集判斷層AP | 0.24895 | 0.16667 |
| 官方212張開發集判斷層F1 | 0.42520 | 0.25037 |
| 官方開發precision / recall | 0.27458 / 0.94186 | 0.14359 / 0.97674 |
| test hotspot數（不是準確度） | 2126 | 4536 |
| 偽彩色清單 / 其餘IR | 1410 / 716 | 2412 / 2124 |

外部定位改善沒有轉成官方場景分類改善：本輪開發集precision下降，
recall略增；不可僅以外部AP提高宣稱比賽TIoU變好。本候選供實驗比較，
不推薦直接取代已驗分版本，原高分權重及候選保持不變。

新候選保留原hotspot2015片、新增2521片、移除111片。1392張影像及
64361個物件通過官方checker；EO、crack、物件順序和座標完全保留，
IoU0.9重複hotspot為0。已實際查看六張overview及test_309：11片變22片；
灰階test_252與097則各由0片變23片，不將這些新增標記視為真值。

原父權重SHA256（未變）：
`2253e4a1a7e881f935490b197fd2a6e58092630afe8a0b113f558128f7baaabd`。
本輪best.pt：
`247ed897ddf8a4414d70c8951d0cceb09b6c744ba61081eeec6f17440ac013dd`。
最終text_reviewed.json：
`255cf362815d728aa5c6e38e2f361bf7b54ddd45b87a94978944874e9200cc46`。

4536片文字來源：2015片保留底稿、85片重用相同面板的既有VLM文字，
2436片固定回退。8287/8291在本輪結束再次確認仍connection refused。
沒有新VLM推理，也不能繼承舊候選F1_TEXT 0.87950作為本檔成績。

快速診斷只追加一次固定18特徵Logistic Regression（舊9＋新9），
仍用834張訓練與相同5-fold scene OOF校準，未使用test調參。
開發AP0.25631、F1 0.31923：AP略高於原版，但固定門檻F1仍低，
因此只留`dual_evidence/report.json`與judge.joblib，不改主候選或繼續
依212張結果搜尋參數。此分析不構成新已驗分方法。

主訓練與覆核兩個systemd服務均exit0；
`review_stage.txt`為`reviewed_candidate_ready`。
完整機器審核及文字來源在`submission_review/audit.json`和
`text_sources.json`，最終檔已可供試交，尚未上傳比賽、尚無新官方成績。

最終實際檢查命令（pylint10/10、mypy通過，shell與格式檢查exit0）：

```bash
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers,cv2 \
  scripts/pipeline/train_anythermal_detector.py \
  scripts/pipeline/prepare_highscore_india_full.py \
  scripts/analysis/review_highscore_india_full.py
.venv/bin/mypy --ignore-missing-imports \
  scripts/pipeline/train_anythermal_detector.py \
  scripts/pipeline/prepare_highscore_india_full.py \
  scripts/analysis/review_highscore_india_full.py
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers,cv2 \
  scripts/analysis/fit_india_dual_evidence.py
.venv/bin/mypy --ignore-missing-imports \
  scripts/analysis/fit_india_dual_evidence.py
bash -n scripts/tools/run_highscore_india_full_20261020.sh \
  scripts/tools/review_highscore_india_when_ready.sh \
  scripts/tools/review_india_mil_when_ready.sh
.venv/bin/python data/raw/9_16_train_set/make_submission.py \
  --check outputs/submissions/candidates/final_official_highscore_india_full_20261020_text_reviewed.json \
  --test-images /tmp2/richard/pv_defect/data/processed/test_images.csv
git diff --check
```

review檔後續只做字典排版修正，也已重新跑pylint與mypy通過，紀錄分別在
`pylint_review_final.log`及`mypy_review_final.log`；其他檢查輸出保留於
`pylint_final.log`、`mypy_final.log`、`pylint_dual.log`、`mypy_dual.log`。

## 語言模型恢復後重新推理：台灣時間22:56完成

使用者啟動並確認`http://192.168.1.79:8287/v1`，實際models端點可用，
served model為`/workspace/llm_model`；單張視覺成因分類測試成功後，
重新呼叫全部4536個hotspot與56個crack，共4592筆。
沿用先前文字高分流程`text_candidate.py --mode vlm`，8併發、溫度0，
IR仍用既有灰階轉換圖，模型看周邊標框及面板放大圖，只選成因類別。
類別映射回原訓練文字medoid；不使用語言模型改變hotspot選片。

新提交檔：
`outputs/submissions/candidates/final_official_highscore_india_full_20261020_text_vlm_8287.json`。
SHA256：
`2aee88466763b80b08f6e28eba7f242ec71ec78dbd241be8bfdeb14911bd5cf5`。
所有4536個hotspot都有本輪新取得、可解析的VLM分類；crack46個有分類，
另外10個回答無法解析，沿用原成因文字。舊檔2436筆固定回退不再是新版
hotspot文字的來源，不能把舊版回退統計誤套用至本檔。

本次用獨立workspace把預設`data/cache/text_vlm`指向新目錄，未混用歷史
回答，其他既有資料與程式透過symlink引用。4592份本輪回答、models快照、
來源檔SHA256、原始輸出、組別統計與審核存於：
`outputs/experiments/highscore_india_full_20261020/vlm_8287/`。
模型階段從22:48:28到22:56:57，服務exit0。

官方格式檢查1392/1392、64361物件通過。對兩份完整JSON移除reason後，
以`jq -cS 'with_entries(.value |= map(del(.reason)))'`排序序列化並比對
SHA256，完全一致：框、標籤、物件順序及其他非文字欄位均保留。
原六張抽樣圖仍代表本檔的全部框與標記。沒有新官方F1_TEXT或TIoU，
原本偵測器／判斷層的開發集結果沒有因文字重跑而改善。

本次只新增shell runner，沒有修改Python；檢查命令
`bash -n scripts/tools/run_highscore_india_vlm_8287.sh`與
`git diff --check`通過，官方checker完整命令與上節相同但改用新檔名。
執行入口與輸出檢查流程保留於runner；完成審核在`vlm_8287/audit.json`，
各類別數量及10個解析失敗在`vlm_8287/answer_groups.json`。
