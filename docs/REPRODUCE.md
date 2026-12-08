# 重現最佳結果（K1，總分 0.855870）

比賽結束後（2026-12-08）專案只保留最佳方法需要的內容。這份文件說明留了什麼、怎麼重現。

## 一行重建最佳提交檔（只用 CPU）

在專案根目錄（w77：`/tmp2/richard/pv_defect`）執行：

```bash
scripts/tools/reproduce_best.sh
```

它在暫存目錄裡由保存的輸入依序重建並核對 SHA-256，不寫入專案內任何檔案。要把 K1 另存一份：

```bash
scripts/tools/reproduce_best.sh k1.json
```

| 步驟 | 內容 | SHA-256 前 16 碼 | 2026-12-08 |
|---|---|---|---|
| manual_local15 | 偽彩熱點選片＋成因快取重播 | `6dc9354bfcea786d` | 逐位元相同 |
| hybrid3 | 灰階改用四組交叉擬合 | `52c82f2f9b0eaa34` | 逐位元相同 |
| hybrid3 重畫輪廓 | EO／IR 多邊形簡化變細 | `15d3ee2c85271c78` | 需 GPU，使用保存的結果檔 |
| A1 | 加 147 片偽彩框（微調 OneJev 分數） | `f9eaf17da6f10953` | 逐位元相同 |
| A1g | 多邊形貼齊影像非黑輪廓 | `861a702acd73cc57` | 逐位元相同 |
| **K1** | 6 個 EO 面板改標 crack | `da7a4f48f6e8b233` | 逐位元相同 |

腳本只能在保有資料與產物的機器上跑；競賽資料、權重、提交檔都不在 Git。

## 需要 GPU 的步驟（本次未重跑）

權重都在專案內：

| 用途 | 權重 |
|---|---|
| EO 面板／crack | `outputs/checkpoints/yolo11s_EO_f1_960/weights/`（重畫輪廓用 `last.pt`，K1 用 `best.pt`） |
| IR 面板輪廓 | `outputs/checkpoints/IR_f1_640_transplantv6a_flipud/weights/best.pt` |
| 偽彩熱點（manual_local15） | `outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt` |
| 灰階熱點（4 組 × 5 折） | `outputs/experiments/crossfit_real{,_seedB,_seedC,_seedD}_2026102*/fold*/detector/last.pt` |
| 訓練灰階模型用的三個教師 | `outputs/experiments/position_hotspots_20261023/{multiscale,pixel_balanced}/detector/last.pt`、`outputs/experiments/ensemble_seeds_20261023/pb_s1/detector/last.pt` |
| 上述偵測器的起點 | `outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt`、`data/external/anythermal` |
| 偽彩加框的 VLM | `models/runs/g_all_inc_9b_lora/`（只保留 `adapter/` 的 LoRA；合併後的完整模型已刪） |

重畫輪廓（hybrid3 → hybrid3_eoeps0002_ireps0001）：

```bash
.venv/bin/python -m scripts.analysis.eo_shape_test --weights outputs/checkpoints/yolo11s_EO_f1_960/weights/last.pt --base hybrid3.json --epsilon 0.002 --output eo.json
.venv/bin/python -m scripts.analysis.ir_shape_redraw --base eo.json --epsilon 0.001 --output final.json
```

K1 的 EO @1280 推論（`research/opus_geo_20261124/scripts/eo_test_infer.py.txt`，參數 `960 1280 0`）。
它會覆寫 `outputs/experiments/opus_geo_20261124/raw_960_at1280.pkl`，重跑前先備份。

OneJev 重新打分：合併後的模型與服務環境已刪（只影響重新打分，重建 K1 用的是已存分數）。要重跑：

1. 下載底模 OneJev1.6-9B（公開模型；清理後沒有確認是否仍可下載），與 `adapter/` 合併，
   寫回 `models/runs/g_all_inc_9b_lora/merged/`。該目錄保留了設定檔，`decision_config.json`
   必須存在，否則服務會把它當一般對話模型、分數失效。
2. 依 `models/venv_onejev_freeze.txt` 建 `.venv_onejev/`。
3. `bash models/serve_all_inc.sh`，再執行
   `.venv/bin/python models/onejev_score.py test --output <目錄> --tag _ft_all_inc --criteria --workers 4`。

## 從頭訓練

- 灰階四組：`prepare_crossfit_real_hotspots --output data/processed/yolo/crossfit_real_20261023`
  （資料集已於 2026-12-08 重新產生並放在原位置），再跑 `scripts/tools/run_crossfit_real_*.sh`。
  腳本遇到已有 `evaluation/complete.json` 的折會跳過，重訓要換輸出目錄。
- manual_local15：見 `docs/MANUAL_LOCAL_REPRODUCIBILITY_20261022.md`。
- OneJev LoRA：訓練資料在 `models/onejev_train_all/`。底模 OneJev1.6-9B（公開模型）與訓練環境已刪，
  需重新下載底模，並依 `models/venv_onejev_train_freeze.txt` 建環境。

重新訓練不保證得到逐位元相同的權重，也沒有在清理後驗證過。成因句由當時另一台主機上的 VLM 產生，
這裡保存的是它的回答快取。

## 不在 Git、只在本機的東西

- 主辦單位的 baseline 程式 `aicup_pv_baseline/`（成因文字相關腳本會匯入它）。
- 整片面板的基礎幾何 `outputs/experiments/india_full_20261020/original_geometry_best_known_text.json`：
  當作保存的輸入使用，repo 裡沒有重新產生它的腳本。

## 清掉了什麼

中間實驗、未使用的權重與外部資料（含印度資料集）、沒上傳過的候選檔。
清理前本機未提交的程式與筆記封存在 `archive/artifacts/`（不在 Git）。
