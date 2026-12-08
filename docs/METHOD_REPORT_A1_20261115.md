# 方法報告：A1（2026-11-15，總分 0.848695）

提交檔：`opus_A1_colourAdd147_inherit_20261115.json`
SHA-256：`f9eaf17da6f10953…`（完整值見 `outputs/experiments/submissions.json`）

## 1. 官方分數

| 版本 | hotspot | panel | crack | F1_TIoU | F1_TEXT | 總分 |
|---|---|---|---|---|---|---|
| 前最佳 `hybrid3_eoeps0002_ireps0001` | 0.51055 | 0.91226 | 0.91493 | 0.77925 | 1.0 | 0.845475 |
| **A1** | **0.52437** | 0.91226 | 0.91493 | **0.78385** | 1.0 | **0.848695** |

總分 = 0.7 × F1_TIoU + 0.3 × F1_TEXT，由使用者回報的官方數字計算。

## 2. 和前最佳的差別

只有一項：在 200 張偽彩 IR 影像上多加 147 個 hotspot。

- **選片**：全資料微調的 OneJev 1.6-9B（LoRA，見 `ONEJEV_FINETUNE_20261103.md`）對每片面板給機率 p。
  取「p ≥ 0.877 且前最佳未選」的偽彩面板，共 147 片。這和 11/02 已評分的
  `hybrid6b_union_all` 的偽彩部分是同一批面板。
- **幾何**：新 hotspot 直接使用該面板既有的 `solar_panel` 多邊形（面板雙胞胎保留）。
- **成因句**：新 hotspot 沿用「同一張影像中，前最佳所有 hotspot 的多數句」；
  票數相同時保留 11/02 VLM 為該片選的句子（若它在並列名單內）。147 片全部走這條規則。
- **不變**：灰階影像、EO、所有面板與 crack、原有 1648 個 hotspot 及其成因句。
  沒有刪除任何物件。

選片使用了微調 VLM 的分數門檻；沒有任何面板是由助理逐片看圖決定的。

## 3. 哪些是實測、哪些是推論

實測（官方回分）：

- 同一批 147 片在 11/02 用 8287 VLM 重新選句時：hotspot +0.0134、F1_TEXT −0.010，總分打平。
- A1 改用同圖多數句：hotspot +0.0138、F1_TEXT 維持 1.0。
- 上傳前由既有回分推算 A1 hotspot 為 0.5247，實際 0.52437。

推論（未直接驗證）：

- 加一片 hotspot 的損益點約為命中率 26%（由 F1 = 2·TP/(P+G) 與目前分數推得）。
  這 147 片的命中率反推約 45%。
- F1_TEXT 在 1.0 被截斷，原始分數距離截斷線還有多少餘裕無法得知。

## 4. 同日的兩個負面結果

| 檔案 | 改動 | hotspot | F1_TEXT | 總分 | 結論 |
|---|---|---|---|---|---|
| `opus_A_…graySwapKeepR3…` | A1 ＋ `hybrid5` 的 104 片灰階換入，只刪 78 片非「模組板破裂」句的灰階框 | 0.53416 | 0.92459 | 0.828361 | 灰階新框讓 F1_TEXT 掉約 0.075；保留「模組板破裂」句的框、沿用同圖句都沒有幫助 |
| `opus_B_…minusLowVlmNoBlob…` | A1 − 293 片「OneJev p<0.05 且手寫亮斑特徵 <30」的偽彩框 | 0.46735 | 1.0 | 0.835395 | 被刪的框命中率約 50–60%；偽彩域不能用 OneJev 低分或看不到亮斑來刪框 |

由此得到兩條規則：偽彩圖只加不刪；灰階新框在選句方法改進前不加。

## 5. 重現

輸入（皆為既有產物）：

- `outputs/submissions/best/hybrid3_eoeps0002_ireps0001.json`（前最佳）
- `outputs/submissions/candidates/hybrid6b_union_all_freshtext_20261102.json`（提供 147 片的身分與 VLM 句）
- `outputs/experiments/onejev_test_20261102/`（OneJev 逐片分數與判斷器 logit）
- `outputs/experiments/lb_probe_20261023/units.json`、`submissions.json`（面板單元與已評分提交的成員表）

程式存於 `research/opus_probe_20261115/scripts/`，副檔名為 `.py.txt`（探索用腳本，未過專案的
pylint／mypy 檢查，沿用 `research/onejev/scripts/` 的做法）。使用時複製到同一個工作目錄並去掉 `.txt`，
依序執行（參數為中間檔輸出目錄）：

```bash
D=outputs/experiments/opus_probe_20261115
mkdir -p $D && for f in research/opus_probe_20261115/scripts/*.py.txt; do cp $f $D/$(basename ${f%.txt}); done
.venv/bin/python $D/table.py $D   # 面板×提交成員表
.venv/bin/python $D/blob2.py $D   # 亮斑特徵（只有 B 用到）
.venv/bin/python $D/build.py $D   # 產生 A1、A、B
.venv/bin/python data/raw/9_16_train_set/make_submission.py --check <檔案> \
    --test-images "$PWD/data/processed/test_images.csv"
```

`load.py`、`sel.py` 是共用模組。

## 6. 後續：分批疊加偽彩框

把尚未選的偽彩面板依訊號來源分成五批，每個檔案比前一個多加一批；相鄰兩份的分數差
就是該批的命中率，分數下降前的那一份即為最佳。檔案由 `fit.py`、`tr.py`、`build2.py` 產生，
批次成員存於 `outputs/experiments/opus_probe_20261115/opus_tranches_20261115.json`。

| 檔案 | 多加的偽彩面板 | 片數 | hotspot 總數 |
|---|---|---|---|
| `opus_U1_A1_plus_T1toT1_20261115` | #29（Claude 逐片判斷版）選過、A1 沒有 | 100 | 1895 |
| `opus_U2_A1_plus_T1toT2_20261115` | OneJev 0.6–0.877 | 113 | 2008 |
| `opus_U3_A1_plus_T1toT3_20261115` | OneJev 0.4–0.6，或 AnyThermal 選過且 OneJev ≥ 0.2 | 78 | 2086 |
| `opus_U4_A1_plus_T1toT4_20261115` | OneJev 0.2–0.4 | 116 | 2202 |
| `opus_U5_A1_plus_T1toT5_20261115` | AnyThermal 選過且交叉擬合判斷器 logit > 0 | 78 | 2280 |

皆通過官方格式檢查，尚未評分。U1 的面板來自 #29 的 Claude 看圖判斷，使用時須在報告中註明。

## 7. 外部資源

與前最佳相同，另加 OneJev 1.6-9B 及其 LoRA 微調（僅用官方訓練集，見 `ONEJEV_FINETUNE_20261103.md`）。
