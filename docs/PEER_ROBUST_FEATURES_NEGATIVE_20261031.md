# peer／robust／整片偏熱特徵：弱偵測器有效，交叉擬合偵測器有害（負面結果，2026-10-31）

結論：在 hybrid3 使用的灰階交叉擬合判斷器上，加入 peer、robust 或對比／雙峰特徵
會讓按場景分組的 OOF F1 從 .767 降到 .51～.64，四組 seed 全部退步。**不建議上傳，
hybrid3_eoeps0002_ireps0001（總分約 0.8455）維持最佳。** 沒有產生任何提交檔，沒有官方分數。

## 動機

hotspot 是目前最大的瓶頸。想法：判斷器只看偵測器的局部分數，補上「面板和同圖其他面板比」的
像素特徵，也許能分辨正常面板，並抓到整片偏熱的情形。

## 三個實驗

所有實驗都不使用 test 影像或標註；特徵是固定公式，只有邏輯回歸（balanced）是擬合模型。

### 1. 凍結偵測器上的消融（`evaluate_peer_robust_ablation.py`）

資料：官方 1046 張、26,701 片面板、444 個熱點；偵測器特徵來自舊的凍結 manual_local 偵測器；
修正後場景群 48 組的巢狀交叉驗證，C=.01，配對場景 bootstrap 1999 次。

新特徵 `pvdefect/features/peer_robust.py`（13 欄）：同陣列最近鄰中位數殘差（取代平均）、
跨陣列參考（只用其他陣列的面板做中位數）、`local_residual_area_ratio`、陣列異常分數、面板對陣列中位數的差。
陣列＝中心距離小於長邊平均 1.2 倍的面板連通元件（696 張圖只有 1 個陣列，350 張有 2 個以上）。

| 設計 | pooled F1 | 相對 native9 | 相對舊 peer12 |
|---|---|---|---|
| native9 | .4376 | — | — |
| ＋舊 peer12 | .5053 | +.068 [−.055, +.113] | — |
| ＋A 同陣列中位數 | .4850 | +.048 | −.020 |
| ＋B A＋跨陣列參考 | .5106 | +.073 | +.005 |
| ＋C B＋陣列異常分數 | .5022 | +.065 | −.003 |
| ＋peer12＋robust13 | **.5575** | +.120 [−.016, +.167] | +.052 [+.022, +.104] |

兩個最大的折各只有一個場景（9,832 與 9,154 片），pooled F1 被它們主導；合併設計的 AUROC .827 低於 native9 的 .871。

### 2. 整片偏熱特徵與合成彩色壓力測試（`evaluate_area_warmth.py`）

動機：彩色圖常見整片面板偏熱，鄰居比較在整陣列都熱時殘差為 0，百分位排名又會壓縮「熱面板很多」的圖。
`pvdefect/features/area_warmth.py`（8 欄）：面板對非面板背景的原始灰階對比、每張圖面板平均亮度的
Otsu 雙峰分群（是否在偏熱群、偏熱群占比、群間分離度）。

合成彩色：官方灰階 → INFERNO → JPEG q95 → 最近調色盤反查還原；判斷器只用灰階訓練，
預測時換成彩色還原後的特徵（偵測器特徵取 manual_local 的 INFERNO 特徵）。

| 設計 | 灰階 F1 | 合成彩色 F1 |
|---|---|---|
| native9 | .438 | .527 |
| ＋對比／雙峰 | .453 | .531 |
| ＋peer12＋robust13 | .557 | .583 |
| ＋peer12＋robust13＋對比／雙峰 | .563 | .583 |

對比／雙峰在 peer＋robust 之上：灰階 +.006 [−.009, +.017]、彩色 −.0004，都不顯著。
所有特徵在彩色還原前後相關係數 ≥ .91（多數 ≥ .98），對調色盤穩定。

限制：官方訓練資料沒有任何一張圖的熱點占比 ≥ 30%（908 張圖中 0 張），所以「整片偏熱」的情境無法
在有標註的資料上驗證；合成彩色的 F1 高於灰階是因為偵測器用 INFERNO 副本訓練過，不代表彩色更好判斷。
此實驗的 AUC 沒有套用 native9 的缺值處理（native9 AUC .781，與實驗 1 的 .871 不可比），F1 不受影響。

### 3. hybrid3 交叉擬合判斷器內（`evaluate_crossfit_peer.py`）— 失敗

設定與 `build_crossfit_hybrid.py` 一致：官方 834 張訓練圖（19,187 片面板、358 個熱點）每片面板取
「沒看過該圖」那一折的 9 個偵測器特徵，C=0.1 balanced 邏輯回歸，無偵測面板機率強制為 0，
修正後 48 個場景群巢狀 CV，門檻只由內層折選；4 組 seed 各自評分，並以 logit 平均合併。

| 設計 | 4 個 seed 各自 | 4 組合併 | AP | AUROC | 相對 native9（95%） |
|---|---|---|---|---|---|
| native9 | .627／.783／.497／.775 | **.767** | .820 | .963 | — |
| ＋peer12 | .537／.749／.420／.644 | .643 | .759 | .963 | −.124 [−.181, −.089] |
| ＋robust13 | .454／.698／.479／.632 | .509 | .665 | .960 | −.258 [−.414, −.066] |
| ＋peer12＋robust13 | .439／.688／.482／.610 | .554 | .720 | .963 | −.213 [−.336, −.070] |

## 為什麼失敗

已量到：
- 四個 seed 全部退步，bootstrap 區間完全在 0 以下；單獨加 peer 或 robust 都變差。
- AUROC 幾乎不變，AP 從 .820 降到 .665～.759：整體分得開，但排名最前段混進更多非熱點。

推測（未驗證）：
- 交叉擬合偵測器用官方熱點訓練，AUROC 已 .963，像素特徵能補的訊號很少。
- 358 個正例、48 個場景群，多出 12～25 欄讓邏輯回歸擬合訓練場景特性，換場景就失準（與
  `EXPERIMENT_SUMMARY.md`「看影像細節的判斷器 test 失效」的教訓一致）。
- 機率分布改變，內層折選出的門檻在外層折不再適用。

尚未排除的混淆：
- **C 值不同**：實驗 1、2 用 C=.01，實驗 3 用 hybrid3 的 C=.1，沒有在交叉擬合設定下用 C=.01 重跑。
- 單 seed 的 OOF F1 範圍 .497～.783，由少數場景決定，雜訊大。
- 未評估最後的 Platt＋期望 F1 選片數；無官方分數；本地指標過去多次預測不了排行榜。

## 下一步（如要再試）

先在交叉擬合設定下以 C=.01 重跑四組設計。仍變差就收掉；持平或正向才值得做灰階候選。
彩色圖沒有任何有標註的資料能支持換掉 manual_local15 的選法。

## 重現

```bash
# 實驗 1（約 3 分鐘，CPU）
PYTHONPATH=. python -m scripts.analysis.evaluate_peer_robust_ablation \
  --features outputs/experiments/manual_local_hotspots_20261022/augmented/evaluation/official_features.json \
  --peer-cache outputs/experiments/peer_detector_fusion_20261024/peer_cache.npz \
  --output outputs/experiments/peer_robust_20261031
# 實驗 2
PYTHONPATH=. python -m scripts.analysis.evaluate_area_warmth \
  --features <同上> --inferno outputs/experiments/manual_local_hotspots_20261022/augmented/evaluation/inferno_features/inferno_features.json \
  --peer-cache <同上> --robust-cache outputs/experiments/peer_robust_20261031/robust_cache.npz \
  --output outputs/experiments/area_warmth_20261031
# 實驗 3（四個 seed 根目錄在 outputs/experiments/lb_probe_20261023/crossfit*/）
PYTHONPATH=. python -m scripts.analysis.evaluate_crossfit_peer --roots <A> <B> <C> <D> \
  --protocol <A>/protocol.json --features <同上> --peer-cache <同上> \
  --robust-cache outputs/experiments/peer_robust_20261031/robust_cache.npz \
  --output outputs/experiments/crossfit_peer_20261101
```

三個實驗共用 `scripts/analysis/peer_study_common.py`：把 10-22～10-24 研究用輔助模組（一直未進 git、且本身未通過 pre-commit 的重複程式碼檢查）中用到的修正場景群、C=.01 邏輯回歸、巢狀 CV 與配對 bootstrap 原樣複製出來，所以本分支不依賴那些模組；結果與先前用舊模組跑出的完全相同（報告 JSON 逐位元比對）。
`peer_template.py` 沿用 main 上已提交的版本（只用到 `rank_foreground`、`_rectify`、`_ordered_rectangle`、`peer_features`）。
實驗 1、2 讀取的 `peer_cache.npz` 來自舊的 `evaluate_peer_detector_fusion`（未進 git，需用到另一個 session 尚未提交的 `peer_template.align_orientation` 參數，預設 False 與已提交版本行為相同）；要重建快取，直接對每張官方灰階圖呼叫 `peer_features(image, polygons)` 即可。其餘快取與權重依 .gitignore 不納入。
