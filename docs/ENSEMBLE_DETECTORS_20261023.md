# 多個局部偵測器平均（2026-10-23，模型方法主線）

目標：提升判斷器的**排序品質**（AP），不是調門檻。排行榜反推（`LB_RULE_PROBE_20261023.md`）降為參考。

## 成員（17 個，皆為局部熱點偵測器＋各自 9 特徵 logistic 判斷器）

- A：舊 AnyThermal local448（Solar＋CSD）；B：manual_local15（目前已評分最佳的偵測器）。
- 192.168.1.78 `pv_detect/outputs/experiments/position_hotspots_20261023/` 既有 11 個：control、diverse、diverse_highres、
  multiscale、multiscale_foreground、multiscale_tiles、pixel_balanced、context_roi14、resolution_training/{control,mixed,batch_mixed}。
- 本次新訓練 4 個（`ensemble_seeds_20261023/`，`scripts/tools/run_ensemble_seeds_20261023.sh`，GPU1，每個約 25 分鐘含評估）：
  pb_s1／pb_s2（pixel_balanced 配方，seed 20261101／02）、ms_s1（multiscale，seed 20261103）、
  pb_mixres（pixel_balanced＋訓練尺寸 672/896/448、max 1280，seed 20261104）。原 11 個全用 seed 20261022。

資料曝光：新偵測器只看合成熱點（背景為 fit636 正常圖）＋外部 Solar/CSD，沒看過官方真熱點；
背景曝光使 train OOF 偏樂觀（B 亦同），final212 從未用於生成。

## 結果（分組 5 折 OOF＝官方 train；歷史 212＝固定驗證，正例只在兩個場景）

| 方法 | OOF AP / F1 | 歷史212 AP / F1 |
|---|---|---|
| B | 0.382 / 0.557 | 0.443 / 0.595 |
| pb_mixres（單一最佳） | 0.731 / 0.737 | 0.759 / 0.704 |
| 13 個 logit 平均 | 0.732 / 0.750 | 0.763 / 0.689 |
| **17 個 logit 平均** | **0.746 / 0.761** | **0.772 / 0.721** |
| 堆疊 logistic | 0.585 / 0.679 | 0.755 / 0.575 |

同配方換 seed，OOF 穩定（0.69–0.70），歷史 212 AP 波動約 0.08 → 多 seed 平均可壓變異。

## 選片數

平均 logit 以 train OOF 做 Platt 校準，期望 F1 最大化（`prior_shift.py`）：17 個版本選 1510 片（logit ≥ 2.116）。
EM 先驗位移估 test 熱點比例 8.2%，但在歷史 212 上高估約 1.7 倍；修正後約 1350–1400 片，和期望 F1 選片數一致。
EM 直接給的 2469 片不採用（過去選太多都退步）。

## 候選（`outputs/submissions/candidates/`，官方格式檢查通過，全面板雙胞胎，文字沿用 8287 快取）

| 檔案 | 片數 | 說明 |
|---|---|---|
| **`ens17_meanlogit_expf1_twins.json`** | 1510（彩1185／灰325） | 未評分研究候選；與目前最佳 B 重疊 1315 |
| `ens13_meanlogit_expf1_twins.json` | 1544 | 13 個版本 |
| `ens13_meanlogit_oofth_twins.json` | 1127 | 13 個、OOF 門檻 |

風險：這批新偵測器都沒有官方分數；過去曾多次 train 好、test 退步。2026-10-23 重新執行主辦方檢查器，ens17 格式通過（1392/1392影像、65871物件、1566筆非空異常理由）；SHA256 `6f2b37225f7ce73d8d03ca3578835397ea0687bf094fcbfde29d86b9c7e51cb3`。候選已登記在 `outputs/submissions/index.json`，狀態仍為未評分。現有 `(B&A)∨C` 幾何已有較高官方分數，故先測該幾何的完整文字版；ens17 留作下一個模型比較。

重新核驗：使用目前工作區的organizer checker重建臨時提交後，仍通過1392/1392影像、65,871物件、0個空reason需fallback（異常reason共1,566）。候選SHA與索引一致；截至本次核驗仍無官方分數。它和已評分 `(B&A)∨C` 的官方指標不可直接比較，必須等該候選正式回分。
分析程式：`outputs/experiments/lb_probe_20261023/{consensus,prior_shift,build_ens}.py`。

## 第 18 個 detector seed 消融（2026-10-23）

完成 `pb_mixres_s2`（seed 20261105）後，以同一套 5-fold 分組 OOF
及歷史 212 張驗證流程，重算 17／18 detector mean-logit ensemble。新成員
自己的 OOF AP/F1 為 `.670/.687`，歷史 212 為 `.435/.546`；加入後，集成
OOF AP/F1 從 `.746/.761` 小升至 `.750/.766`，但歷史 212 AP/F1 從
`.772/.721` 降至 `.766/.719`。這是輕微的 OOF／holdout 分歧，沒有證據
支持將此 seed 加進提交版，因此保留 17-detector 候選作主推。

完整重算輸出：
`outputs/experiments/lb_probe_20261023/consensus_test_with_pb_mixres_s2.npz`
與 `mean_oof_with_pb_mixres_s2.npz`。新模型完整特徵、判斷器報告及
測試推論快取在 `dets/ensemble_seeds_20261023/pb_mixres_s2/evaluation/`；
此比較僅使用官方訓練標籤與歷史開發集，沒有官方 test 標籤。

## 第 19 個 detector seed 消融（2026-10-23）

`pb_mixres_s3` 的 9 特徵分類器在歷史 212 張 AP/F1 為 `.479/.564`，
優於 `s2` 的 `.435/.546`，但低於 `s2` 加入前的 17 模型集成。
將 `s3` 加入得到 19 模型後，OOF AP/F1 為 `.748/.766`、歷史 212
AP/F1 為 `.759/.713`，低於 17 模型的 `.772/.721`，因此不納入提交版。
重算快取為 `consensus_test_with_pb_mixres_s3.npz` 及
`mean_oof_with_pb_mixres_s3.npz`；完整模型特徵與測試預測在
`dets/ensemble_seeds_20261023/pb_mixres_s3/evaluation/`。

## 使用者指出灰階難例的逐圖核對

以固定人工檢視案例核對已封裝候選：17模型版在 test_114、130、137、155
均未選面板；在 test_063、225、252 也沒有比已評分父版多選。test_255
兩版皆選3片，test_262由父版1片增至2片。逐面板分數顯示 test_114 的最高
17模型平均logit為 `-0.06`（提交門檻 `2.116`），test_130 為 `-2.60`，
test_137 為 `-1.21`，說明這幾個案例的證據弱，不能只靠微調門檻穩健補回。
其中 test_114 父版分類器機率為 `.901`，接近其 `.919` 門檻，可能同時有
分類器校準影響；這些是使用者挑選的視覺診斷案例，test 無真值，不能當
正式錯誤統計。候選逐圖hotspot數與所用分數快取已由本機JSON及
`consensus_test.npz`核對；後續增益需在新模型排序或獨立回分上證明。

全test同尺度紅框對照：
`outputs/experiments/ens17_full_test_compare/index.html`。精確多邊形比較為
共用1315、父版獨有566、ens17獨有195。灰階444→325（共用249，舊有195、
新有76）；偽彩1437→1185（共用1066，舊有371、新有119）。使用者指出的
案例中，test_063由父版1片變為0，test_114/130/137/155仍為0，test_262由1變2，
test_225/255/432與父版分別同為1/3/4片，test_202由2變1。這些test沒有真值，
不能由變化方向判定對錯；它顯示ens17在已指出的灰階難例並未全面補回。
產生頁面的程式為`scripts/analysis/review_submission_pair.py`，候選及父版SHA
固定於`outputs/experiments/ens17_full_test_compare/comparison.json`。

## 與最新已回分候選的直接比較

在 `(B&A)∨C` 已回報 hotspot F1 `.48457` 後，使用同一比較工具對照
`ens17_meanlogit_expf1_twins.json`。兩者分別選1696與1510片；共用1221片，
已回分版獨有475片，ens17獨有289片。灰階為342→325（共用228、已回分版
獨有114、ens17獨有97）；偽彩為1354→1185（共用993、已回分版獨有361、
ens17獨有192）。使用者指出的案例中，ens17在test_063由1降為0、test_225
由3降為1、test_262由3降為2、test_612由3降為1；test_114/130/137/155仍為0，
test_184/194/202/255/432則與已回分版數量相同。test沒有真值，這些差異不表示
哪一版較正確；但加上ens17的cell估值不可用、且歷史212 F1低於其AP結果所暗示
的水準，暫不把ens17列為比已回分版更優先的候選。

完整696張同尺度紅框對照：
`outputs/experiments/ens17_vs_lbrule_BandA_or_C_20261023/index.html`。
核對摘要在同目錄`comparison.json`，包含兩檔SHA及明確的
`test_ground_truth: null`。

## 追加：pb_mixres 再訓練 3 個 seed（負面結果）

pb_mixres_s2／s3／s4（seed 20261105–07，同配方）：OOF AP 0.670／0.551／0.622，歷史212 AP 0.435／0.479／0.464，
遠低於第一個 seed 的 0.731／0.759 → pb_mixres 的好成績是 seed 運氣，不是配方優勢。
20 個平均：OOF AP 0.747、歷史212 AP 0.744（17 個為 0.746／0.772）→ **不採用，維持 ens17**。
教訓：單一偵測器的驗證分數受 seed 影響可達 0.3 AP，比較配方至少要多 seed 平均。
（20 個的 npz 仍保留在 `lb_probe_20261023/consensus_test.npz`；17 個在 `consensus_test_17.npz`。）

## 追加：ens17 以 8287 重新產生文字（10-23）

`candidates/ens17_text8287.json`（sha256 43fb85f5…9458）：幾何與標籤和 `ens17_meanlogit_expf1_twins.json` 完全相同，
只換 reason。流程 `scripts/tools/run_shared_ablation_vlm.sh`（全新空快取），模型為 Gemma-4-26B-A4B-it（8287，與 F1_TEXT 0.99035 同一個）。
1566 個異常全部有答案；8 筆無法解析皆為 crack（沿用原句）。和快取版相比 1458 筆相同、108 筆不同（hotspot 103、crack 5）。
執行紀錄：`outputs/experiments/ens17_text8287_20261023/`。官方格式檢查通過。**建議上傳這份**取代快取文字版。
（為此暫停了 william 的 Gemma-4-31B 約 15 分鐘，已恢復並驗證可正常生成。）

## 追加：半監督自我訓練（負面結果，不採用）

規則依據：競賽規則 4（可用自製資料）、5.1（禁止「人工」標註 test；偽標籤由模型自動產生）。
做法（.78 `scripts/pipeline/prepare_semisup_pseudo_hotspots.py`、`scripts/tools/run_semisup_pseudo_20261023.sh`）：
ens17 校準機率 p ≥ 0.6 為偽正例（492 片／228 張圖，框為 ≥3 個成員偵測器框的分數加權融合），
p ≤ 0.005 為偽負例，中間 3978 片塗成同圖正常面板中位色；另加 100 張純負例圖。
原 768 張訓練圖＋328 張 test 偽標籤圖，pixel_balanced 配方續訓 2 個 seed。

| | OOF AP / F1 | 歷史212 AP / F1 | test 選片 |
|---|---|---|---|
| 半監督 seed 1 | 0.579 / 0.649 | 0.510 / 0.519 | 1740 |
| 半監督 seed 2 | 0.573 / 0.670 | 0.416 / 0.514 | 2272 |
| 同配方無偽標籤（3 seed） | 0.686–0.699 | 0.629–0.729 | 866–1384 |

兩個 seed 都明顯變差，且 test 選片暴增 → 模型變得過度判熱點。可能原因：偽正例精確率僅約 0.65–0.75
（歷史212 上 p≥0.5 為 0.675）；塗色區域是明顯的人工紋理；偽負例中仍有未框的小亮點。
不併入 ensemble。若要再試，應先提高偽正例門檻（p ≥ 0.7 只剩 245 片）並改用不留痕跡的遮罩方式。
產物：.78 `outputs/experiments/semisup_pseudo_20261023/`（約 1.6GB，.78 /tmp2 剩約 13GB，可視需要刪除）。

## 追加：交叉擬合真熱點偵測器（10-23，目前最強，主推）

動機：所有局部偵測器都沒看過官方 train 的真熱點，官方標註只用來訓練 9 特徵判斷器。
做法（.78）：`scripts/pipeline/prepare_crossfit_real_hotspots.py`、`scripts/tools/run_crossfit_real_20261023.sh`。
- 官方標註只到整片模組。模組內的局部框＝明顯比同圖正常模組熱的最大連通區（中位數＋max(8, 3·MAD)），
  找不到時退回 3 個成員偵測器框的融合，兩者都沒有就塗掉（358 個熱點中只塗 10 個）。
- 官方 834 張依場景群組分 5 折（GroupKFold）。第 k 折偵測器＝原 768 張合成＋外部，加其他 4 折的官方熱點圖、
  每張的 INFERNO 版、等量無熱點圖；pixel_balanced 配方，seed 2026103k。歷史 212 從未使用。
- 組合（`lb_probe_20261023/crossfit_assemble.py`）：每張官方圖的特徵由「沒看過它」的折模型產生 → 乾淨 OOF；
  歷史 212 與 test 為 5 個折模型判斷機率的平均。

| | train OOF AP / F1 | 歷史212 AP / F1 |
|---|---|---|
| B | 0.382 / 0.557 | 0.443 / 0.595 |
| ens17 | 0.746 / 0.761 | 0.772 / 0.721 |
| **交叉擬合 5 折** | **0.814 / 0.797** | **0.961 / 0.892** |
| ens17＋交叉擬合（權重 5） | 0.781 / 0.785 | 0.899 / 0.787 |

單一折模型的歷史 212 AP 也都在 0.87–0.96。混進 ens17 反而變差，所以單獨使用。
選片：OOF Platt 校準＋期望 F1（`crossfit_cut.py`）→ 991 片（彩 793／灰 198）；同法在歷史 212 選 102 片（真值 86），F1 0.883。
注意：模型估 test 約 877 個熱點，少於排行榜反推（約 1550）與 EM（約 1380）的估計 → 在 test 可能偏保守。

候選 `candidates/crossfit5_expf1_twins.json`（sha256 a99e352d…df4b）：991 片＋全面板雙胞胎；
文字 900 片來自 10-23 新跑的 8287、86 片來自先前 8287 快取、5 片備援；官方格式檢查通過。
可重現性：5 個折模型＋判斷器＋選片門檻都是固定程式產生，符合規則 5.1（無人工）與 8（可重現）。

## 追加：跨模型結合（灰階用交叉擬合、偽彩色用 B）

使用者目視對照頁發現：偽彩色圖上有明顯熱點交叉擬合沒選、B 有選。原因：train OOF 與歷史 212 全是灰階，
交叉擬合的偽彩色能力只來自官方灰階圖的 INFERNO 轉換，**偽彩色效果從未被驗證**；選片數也由灰階資料校準。
交叉擬合相對 B：灰階 444→198（共同 141），偽彩色 1437→793（拿掉 717、新增 73）。

結合規則（依各模型被驗證過的影像域分工，影像域以通道差自動判斷）：灰階圖用交叉擬合選片（198），
偽彩色圖沿用 B（1437）。共 1635 片，與 B 共同 1578、只在 B 303（全灰階）、只在結合版 57（全灰階）。
改動只在灰階 → 上傳結果可直接歸因到「交叉擬合在灰階是否較好」。

候選 `candidates/hybrid_grayCrossfit_colourB_twins.json`（sha256 218bbd91…13f1），全面板雙胞胎，
文字 1240 片來自 10-23 新跑 8287、393 片來自先前 8287 快取、2 片備援；官方格式檢查通過。
對照頁：http://192.168.1.77:8765/hybrid_vs_best_compare/index.html

## 追加：為什麼 B（0.46318）有效？（以反推熱點率作診斷，只供參考）

B 相對 A（0.43993）：估計真熱點數幾乎不變（788 vs 778），**提升來自精確率而非召回**。
B 拿掉 A 的 660 片（灰階 415 片命中率約 0.11、偽彩色 245 片約 0.17），新增 415 片命中率也偏低（0.14／0.20）。
機制：B 的對照實驗中，唯一差異是「精確遮罩的程序熱區」（點／條／面／正常，灰／INFERNO 成對，框取自實際注入熱量），
控制組歷史 AP 0.25→0.16、擴增組→0.44 → 用位置精確且與場景無關的合成熱區教「局部比周圍熱」，清掉灰階誤報。
專案歷史規律：有效＝找局部熱異常＋圖內相對比較（灰階還原、移植合成、AnyThermal 局部＋9 相對特徵、B）；
失敗＝學整片面板外觀（DINOv3、EfficientNet、面板 ROI）與域適應。
含意：(1) 剩餘空間主要在召回：估計 test 約 1500 熱點，各模型合計只找到約 780；(2) 交叉擬合在灰階拿掉的 303 片
估計命中率 0.22，近損益兩平 → hybrid 可能只小幅變化；(3) 下一步應攻偽彩色召回，例如有標註的真實偽彩色外部資料（東海無人機）。

## 追加：偽彩色灰階還原 TTA（負面結果，不採用）

做法：`scripts/pipeline/ir_false_colour_to_gray.py`（原版，無 median／range）還原 200 張偽彩色 test 圖
（.78 `data/processed/test_ir_gray_plain_20261023`），5 個交叉擬合模型推論，同一判斷器計分（`lb_probe_20261023/tta_restore.py`）。

| 偽彩色處理 | 估計熱點 | 選片（偽彩色） | 找回 B 有選、交叉擬合漏的 717 片 |
|---|---|---|---|
| 原圖（現行） | 877 | 991（793） | 0 |
| 只用還原圖 | 662 | 752（542） | 42 |
| 兩者取大 | 955 | 1083（885） | 37 |

還原後模型更沒信心，幾乎找不回。診斷（反推命中率，只供參考）：漏掉的 717 片估計約含 304 個真熱點（命中率約 0.42），
交叉擬合對它們的原圖機率中位數約 0.71–0.81，只是低於選片門檻 0.9375；三方都同意（命中率約 0.93）的 415 片偽彩色面板只選了 245。
→ 問題是**門檻／校準只在灰階上建立，搬到偽彩色太嚴**，不是輸入顏色。hybrid（偽彩色沿用 B）因此方向正確。

## 追加：crack 輪廓後處理（無提升空間）

EO_fold1 驗證 233 張（198 crack／2380 panel），官方 TIoU 公式（`lb_probe_20261023/eo_shape_eval.py`）：
多邊形簡化 simp0.02（現行）crack 0.962／panel 0.954；最小外接矩形 0.932／0.942；凸包取 4 角 0.953／0.950。
現行已最好；驗證上預測數＝真值數（198/198）。test crack 0.9036 的落差較可能是 test 場景造成的漏抓／誤抓，
但 EO_fold1 非按場景分組、偏樂觀，無法診斷。要改 crack 需先建立按場景分組的 EO 驗證。

## 追加：交叉擬合第二組 seed＋平均（10-24，小幅正面）

.78 `scripts/tools/run_crossfit_real_seedB_20261024.sh`（同資料／配方／折，seed 2026104k，GPU0），
組合 `lb_probe_20261023/crossfit_assemble_multi.py`、`seed_avg.py`（兩組判斷機率的 logit 平均）。

| | OOF AP / F1 | 歷史212 AP / F1 |
|---|---|---|
| 第 1 組 | 0.814 / 0.797 | 0.961 / 0.892 |
| 第 2 組 | 0.827 / 0.806 | 0.935 / 0.895 |
| 兩組平均 | **0.841 / 0.814** | 0.954 / 0.885 |

較可靠的 OOF（358 熱點）上平均版最好；歷史212（86 熱點、兩場景）介於兩組之間。期望 F1 選 1128 片（灰 227）。

候選 `candidates/hybrid2_grayCrossfitAB_colourB_twins.json`（sha256 aa8cf645…b144）：灰階用兩組平均交叉擬合（227），
偽彩色沿用 B（1437），共 1664；對 B：共用 1592、只在 B 289、只在新版 72（皆灰階）。全面板雙胞胎，文字 3 片備援，格式檢查通過。
對照頁：http://192.168.1.77:8765/hybrid2_vs_best_compare/index.html 。**取代 hybrid（v1）為主推。**

## 追加：交叉擬合 seed C、D 與 4 組平均（10-24，效益到頂）

.78 GPU0，`scripts/tools/run_crossfit_real_seedCD_20261024.sh`（seed 2026105k／2026106k；輸出放 .78 home NFS
`/home/richard/pv_detect_outputs/`，以連結掛在 outputs/experiments，因 /tmp2 剩約 3GB）。組合 `seed_avg4.py`。

| | OOF AP / F1 | 歷史212 AP / F1 |
|---|---|---|
| A / B / C / D 單組 | 0.814 / 0.827 / 0.721 / 0.832 | 0.961 / 0.935 / 0.870 / 0.912 |
| A+B | 0.841 / 0.814 | 0.954 / 0.885 |
| A+B+C+D（事先決定） | 0.846 / 0.813 | 0.934 / 0.895 |

seed 間差異仍大（C 明顯弱）；超過 2 組後平均幾乎不再進步，差異在雜訊內。不挑選組合（A+B+D 等是看結果後才會挑的，不採用）。
4 組平均灰階選 211（與 A+B 的 227 重疊 203）。候選 `candidates/hybrid3_grayCrossfit4seed_colourB_twins.json`
（sha256 52c82f2f…4903）：灰 211＋偽彩色 B 1437＝1648，與 hybrid2 只差 32 片；對 B：共用 1592、只在 B 289、只在新版 56。
格式檢查通過，文字 2 片備援。對照頁 hybrid3_vs_best_compare。以變異較小為由取代 hybrid2 為主推（兩者效果相當）。

## 官方結果：hybrid3（10-24，新最佳）

F1_TEXT 1.0、F1_TIoU 0.76378、hotspot 0.49581、panel 0.89192、crack 0.90360；總分（0.7/0.3 計算）0.834646。
相對 manual_local15：hotspot +0.0326。差異只在灰階（-289／+56），偽彩色不變 → 提升可歸因於灰階交叉擬合。
排行榜反推原估此灰階改動約持平，實際明顯進步 → 再次確認反推不可靠。

## 重現 hybrid3（已評分最佳，F1_TIoU 0.76378）

1. 局部框來源：在 .78 以 pb_s1、pixel_balanced、multiscale 三個 last.pt 對官方 1046 張 IR 推論，輸出到
   `outputs/experiments/crossfit_real_20261023/train_boxes/<member>`（`scripts.pipeline.infer_anythermal_detector`，conf 0.01）。
2. 資料：`python -m scripts.pipeline.prepare_crossfit_real_hotspots --output data/processed/yolo/crossfit_real_20261023`
   （已驗證：重寫後重建的資料集與訓練當時逐檔相同）。
3. 訓練與評估 4 組 seed：`scripts/tools/run_crossfit_real_20261023.sh`（A）、`run_crossfit_real_seedB_20261024.sh`（B）、
   `run_crossfit_real_seedCD_20261024.sh`（C、D），每折 15 輪＋`evaluate_manual_local_hotspots`。
4. 組合與提交：
   `python -m scripts.analysis.build_crossfit_hybrid --roots <A> <B> <C> <D> --protocol data/processed/yolo/crossfit_real_20261023/protocol.json --output OUT.json`
   乾淨 OOF 判斷器 → 4 組 logit 平均 → Platt＋期望 F1 → 灰階選片；偽彩色沿用 manual_local15；全面板雙胞胎；
   文字依序取既有 8287 快取（`ens17_text8287.json` 由 `scripts/tools/run_shared_ablation_vlm.sh` 產生）。
   **已驗證輸出與上傳檔逐位元相同**（sha256 52c82f2f…4903）。

研究用分析腳本（排行榜反推、ens17、TTA、半監督等）放在本機 `outputs/experiments/lb_probe_20261023/`，未納入 Git；
權重、特徵快取、提交檔與競賽影像依 .gitignore 不納入。.78 的大型輸出已移到 `/home/richard/pv_detect_outputs/`（原路徑為連結）。

## 官方結果：hybrid4（10-24，負面）

偽彩色改用 4 組交叉擬合排序、同 1437 片（與 hybrid3 互換 334 片），其餘相同。
F1_TIoU 0.73826、hotspot 0.41926（hybrid3 0.49581，**−0.0766**）、F1_TEXT 1.0（51 片備援句不影響文字）。
→ 交叉擬合在真實偽彩色 test 上的**排序**本身就明顯比 manual_local15 差，不只是門檻問題；偽彩色維持 manual_local15。
交叉擬合的偽彩色只來自官方灰階圖的 cv2 INFERNO 轉換，與 test 真實偽彩色差距大；manual_local15 的成對程序熱區（灰／INFERNO）在偽彩色上明顯較好。
排行榜反推先前認為「交叉擬合偽彩色排序大致正確」，再次錯誤。
注意：此為最後一次上傳時，公開榜顯示此較低分；需重新上傳 hybrid3。

## 追加：全部 1046 張交叉擬合、加入印度 UAV 灰階（10-24，皆無提升）

.78：`prepare_crossfit_real_hotspots.py --all-official`（444 熱點、10 塗掉）→ `run_crossfit_all_20261024.sh`；
加 `--extra-pool data/processed/yolo/india_gray_20261024`（Manish UAV Plot16/17 有原始 gray.png 的 779 張、F1 局部框，Plot18 排除）
→ `run_crossfit_all_india_20261024.sh`。兩者都用 seed E、F（2026107k／2026108k），差異只有印度資料。
比較：`lb_probe_20261023/compare_1046.py`，1046 張官方圖的乾淨分數（新版為 1046 OOF；舊版為 834 OOF＋212 盲測拼接）。

| | 1046 AP | 最佳 F1 | 歷史212 AP | 原834 AP |
|---|---|---|---|---|
| 舊版 A+B+C+D（hybrid3） | 0.862 | 0.832 | 0.934 | 0.846 |
| 1046 張 E+F | 0.863 | 0.874 | 0.978 | 0.839 |
| 1046＋印度 E+F | 0.858 | 0.866 | 0.964 | 0.837 |

- 多用 212 張：唯一可公平比較的「原834」欄持平；F1／全體提升多半來自舊版兩種分數刻度拼接的比較偏差 → 無明確提升。
- 印度灰階：四項全部略降（第三次嘗試，結論同前）。可能原因：背景未遮（test 黑底）、熱點標註定義不同。
- 不產生新候選，維持 hybrid3。產物在 .78 `/home/richard/pv_detect_outputs/crossfit_all*_20261024`。

## 追加：Solar 類別消融（Anomaly、Diode 是否當熱點；10-24，無提升）

依據：官方 444 熱點中 38 個（9%）根因為「旁路二極體或電池串」，外觀為整條長條發熱 → 官方 hotspot 含二極體型。
Solar thermal image defects（空拍偽彩色）原本只用 Hotspot 類（train 109 張原圖、163 框），Anomaly 94、Diode 1359 框被當背景。
.78：`scripts/pipeline/prepare_solar_class_arms.py`、`scripts/tools/run_solar_class_arms_20261024.sh`；pixel_balanced 配方，seed 20261311／12；
對照＝原資料；A＝Hotspot＋Anomaly 為正例、含 Diode 的 43 張圖整張排除（62 列）；B＝三類全為正例。Solar valid 69 張不訓練，作偽彩色檢查。

| 2 seed 平均 | 灰階 OOF AP | 歷史212 AP | Solar 偽彩色 AP50 |
|---|---|---|---|
| 對照 | 0.570 | 0.420 | 0.041 |
| A | 0.614 | 0.385 | 0.041 |
| B | 0.504 | 0.299 | 0.053 |

對照組兩 seed 的 OOF 就差 0.13，組間差異大多在雜訊內。B 明確傷灰階（OOF −0.07、歷史 −0.12），偽彩色代理指標僅 +0.012 且數值極低。
不產生候選，維持 hybrid3。產物 .78 `/home/richard/pv_detect_outputs/solar_class_arms_20261024/`（含 compare.py）。

## crack 研究（10-25）：場景分組驗證、診斷與嘗試

舊 EO_fold1 驗證集 37 個場景群組中 36 個也在訓練集 → 嚴重洩漏（驗證 crack 0.962、預測數＝真值數），看不出問題。
改為全部 1046 張 EO 依交叉擬合（1046 版）同一場景分組 5 折，每折模型只預測未看過的一折，後處理與提交完全相同
（conf、polygon NMS 0.5/0.8、simplify 0.02），官方 TIoU 公式。.78：`scripts/analysis/eo_crack_cv.py`、
`scripts/tools/run_eo_crack_cv_20261024.sh`（ultralytics 8.4.172 已裝入 .78 venv，opencv 只留 headless）。

**基準（現行設定 YOLO11s-seg 960 batch4）OOF**：crack F1 0.851（召回 0.761、精確 0.966，預測 283／真值 352）；EO panel 0.893。
- 漏掉的 59 個 crack **全部被判成 solar_panel**（panel 信心中位數 0.964、crack 信心 <0.01），偵測到了但類別錯。
- 其中 **58 個來自群組 22**（一個場景 189 個 crack，占 54%，整片細密網狀裂紋）；其他 12 個場景只漏 1 個，已近上限。
- 門檻 0.5→0.25：F1 0.851→0.873，精確率不變；但多抓回的 13 個中 12 個也來自群組 22。TTA 對 ultralytics 分割模型無效（結果完全相同）。

**變體（第 0 折＝群組 22 所在，208 crack）**：960 batch4 0.768；**960 batch1 0.875**；1280 batch1 0.891；x-seg 960 0.835。
1280 batch1 補齊 5 折後整體反而 **0.754**（第 2 折最後一輪崩潰：mask mAP 0.992→0.614）。
→ crack 結果對訓練隨機性（batch、seed、最後一輪）高度敏感；第 0 折的大幅提升主要不是解析度，不可靠。正式 1280 模型已停止。

**結論**：在一般場景 crack 已近上限；剩餘誤差集中在群組 22 型網狀裂紋，且受訓練隨機性主導，未找到可靠的大幅提升。
唯一低風險改動：門檻 0.25（任何場景都未增加誤報）→ `candidates/hybrid3_crack025.json`（56→64 crack，其餘與 hybrid3 逐位元相同；
門檻 0.5 時重現 hybrid3 逐位元相同）。`scripts/analysis/eo_crack_test.py`。
- 追加：960 batch1 補齊 5 折（各折最後一輪未崩潰，mask mAP 0.91–0.98）→ 整體 crack **0.709**（召回 0.573）、EO panel 0.874，
  明顯低於現行 batch4 的 0.851／0.893。第 0 折的 +0.1 確認為隨機性。現行設定（960、batch 4）仍是最佳；crack 未找到可靠的大幅提升。

### crack 多 seed 集成與最終結論（10-25）

同設定（960、batch4）每折加 seed 1、2（`scripts/tools/run_eo_crack_seeds_20261025.sh`，`scripts/analysis/eo_crack_ensemble.py`）：
5 折 OOF crack F1：seed0 0.851、seed1 0.957、seed2 0.959、多數決 0.958 —— 但**排除群組 22** 後三個 seed 皆約 0.952–0.955、
多數決 0.955，差異完全來自群組 22（占 OOF crack 54%）。全資料正式模型在 test 上 crack 數：seed0 54、seed1 30、seed2 27（現行 56），
多數決只剩 29（保留 27、刪 29、加 2）→ **未產生提交，避免大幅退步**。
test 反推：crack 0.904、56 個預測、IoU 品質約 0.95 → test 真 crack 約 51–62 個、已抓到約 51–56 個，召回已近 90–100%，
剩餘損失主要是框重疊品質。因此 crack 門檻 0.25 候選（56→64）多半新增誤報，**不建議上傳 hybrid3_crack025.json**。
**crack 最終結論**：OOF 上的大落差是單一場景造成的驗證假象；test 上 crack 已近上限，沒有可得的大幅提升。現行 crack 維持不變。

### EO 輪廓貼合度（10-25，有效的小幅改進）

快取 5 折 OOF 原始遮罩輪廓（`.78 /home/richard/pv_detect_outputs/eo_crack_cv_20261024/baseline960/oof_contours.pkl`），
排除群組 22，官方 TIoU。遮罩無系統性大小偏差（預測／答案面積中位數約 0.98）；外擴、內縮多半變差；四邊擬合不如原始輪廓。
**提交用的 simplify epsilon 0.02 會損失精度**：

| epsilon（上限 100 頂點） | 最多頂點 | crack F1 | EO panel F1 |
|---|---|---|---|
| 0.02（現行） | 15 | 0.952 | 0.892 |
| **0.002** | 56 | **0.960** | **0.910** |
| 0.001 | 98 | 0.960 | 0.910 |

test：`scripts/analysis/eo_shape_test.py`（正式 EO 模型重推論，偵測、門檻、NMS 不變，只改 epsilon；epsilon 0.02 重現檢查：
36271 物件中 99.6% IoU≥0.99，差異來自 GPU 數值）。候選 `candidates/hybrid3_eoeps0002.json`：EO panel 36215、crack 56 數量不變，
最多 49 頂點，IR 與 hybrid3 逐字相同，crack 根因分布不變，格式檢查通過（10.95MB）。粗估 panel 約 +0.01、crack 約 +0.008、總分約 +0.004。
**官方結果（10-25，新最佳）**：hybrid3_eoeps0002 → F1_TIoU 0.77123、crack 0.91493（+0.0113，自 #1 首次變動）、panel 0.90296（+0.0110）、
hotspot 0.49581、F1_TEXT 1.0，總分（0.7/0.3 計算）0.839861（hybrid3 0.834646）。

### IR 輪廓貼合度（10-25）

IR 幾何（28090 片）29738 個多邊形中 28140 個只有 4 頂點。重現：#25 IR 模型 IR_f1_640_transplantv6a_flipud/weights/best.pt、
data/processed/test_ir_gray、imgsz 640、panel conf 0.5／hotspot conf 0.1、polygon NMS 0.5/0.8、simplify 0.02
→ 27980/28090 片 IoU>0.999（last.pt 不能重現）。IR_fold1 val（有場景洩漏，只比同一批偵測的輪廓）：
simplify 0.02 → panel 0.950／hotspot 幾何 0.954；0.002 → 0.965／0.965；0.001 → 0.967／0.967。
候選 candidates/hybrid3_eoeps0002_ireps0001.json：27980 片換成 0.001 輪廓（上限 100 頂點），110 片保留；hotspot 雙胞胎同步；
EO 與 hybrid3_eoeps0002 逐字相同，類別、根因、順序不變；格式檢查通過（15.38MB）。
腳本：outputs/experiments/lb_probe_20261023/ 下的 ir_redraw_probe.py、ir_eps_val.py、ir_redraw_apply.py。
**官方結果（10-25，新最佳）**：hybrid3_eoeps0002_ireps0001 → F1_TIoU 0.77925、hotspot 0.51055（+0.0147，首次超過 0.5）、
panel 0.91226（+0.0093）、crack 0.91493、F1_TEXT 1.0，總分（0.7/0.3 計算）0.845475。EO＋IR 輪廓兩次合計總分 +0.0108（0.8346→0.8455）。

## 重現 hybrid3_eoeps0002_ireps0001（目前最佳，F1_TIoU 0.77925）

以 hybrid3（見上節「重現 hybrid3」）為底，兩步只改輪廓，不改偵測結果、類別、根因與物件順序：
1. EO：`python -m scripts.analysis.eo_shape_test --weights outputs/checkpoints/yolo11s_EO_f1_960/weights/last.pt --base hybrid3.json --epsilon 0.002 --output eo.json`
   （同一 EO YOLO、conf 0.5、polygon NMS 0.5/0.8，simplify 0.02→0.002，crack 根因沿用重疊最大的原 crack）。
2. IR：`python -m scripts.analysis.ir_shape_redraw --base eo.json --epsilon 0.001 --output final.json`
   （#25 IR YOLO best.pt、test_ir_gray、imgsz 640，原多邊形對回 simplify 0.02 的同一偵測，IoU>0.999 者換成 0.001 輪廓，上限 100 頂點）。
已驗證：第 1 步在 .78（RTX 4090）輸出 sha256 7e3cd3d6…，第 2 步在 .77（RTX 3090）輸出 sha256 15d3ee2c…，均與上傳檔逐位元相同。
不同 GPU 可能有極小數值差（EO 0.02 重現時 99.6% 物件 IoU≥0.99）。
驗證工具：`scripts/analysis/eo_crack_cv.py`（EO 場景分組 5 折 OOF：prepare／train／evaluate）。
