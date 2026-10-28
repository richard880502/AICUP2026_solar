# scripts/ 索引

用法：從專案根目錄執行（`python scripts/<資料夾>/<檔名>.py`，需要時設 `PYTHONPATH=.:scripts/pipeline:scripts/analysis`）。
狀態：**主線** = 產生目前最佳提交所需；**實驗** = 做過、結果有記錄（成功或失敗）；**封存** = 早期方法，已證實無效，只留作紀錄（結論見 `docs/REMOVED_METHODS.md`、`docs/EXPERIMENT_LOG.md`）。
目前最佳 = manual_local15_text8287.json（2026-10-22，hotspot .46318、
TIoU .75184、TEXT .99035）。定位為純模型，VLM只選成因。
主流程：prepare_manual_local_hotspots → train_manual_local_hotspots →
evaluate_manual_local_hotspots；已凍結文字可用scripts/text/replay_cached_text.py
精確重播。前置資料、命令與限制見docs/MANUAL_LOCAL_REPRODUCIBILITY_20261022.md。

## pipeline/（資料、訓練、推論）

| 檔案 | 用途 | 狀態 |
|---|---|---|
| `make_splits.py`、`make_splits_strict.py` | 近重複分組的 fold／嚴格場址分組 | 主線 |
| `to_yolo.py` | 標註 → YOLO-seg 資料集 | 主線 |
| `ir_false_colour_to_gray.py` | 200 張偽彩色 test 轉灰階（INFERNO 反查表） | 主線 |
| `make_transplant.py` | 跨圖移植合成（插入／移除／誘餌、平衡素材、area-preserve、程式化熱點 `--n-procedural`） | 主線（最大單一增益） |
| `make_panel_shuffle.py` | 影像內面板交換 | 實驗（#20） |
| `train_yolo.py` | YOLO 訓練（`--flipud`、`--save-period`、`--resume`；預訓練權重放 `weights/`） | 主線 |
| `predict_test.py`、`finalize_submission.py` | 推論與提交檔格式化／官方檢查 | 主線 |
| `consistency_filter.py` | `detect()`：多邊形 NMS 後的偵測，其他腳本共用 | 主線（被 10 個腳本引用） |
| `panel_roi.py` | `quad_of()` 等面板四邊形工具 | 主線（被 12 個腳本引用） |
| `make_geo_aug.py` | v9 幾何增強（縮小拼圖、90° 旋轉、偽彩色往返） | 實驗（#27，有害） |
| `panel_crops.py`、`panel_cls.py` | 第二階段：拉正面板小圖 + 鄰居中位數 → 面板分類器 | 實驗（未上傳） |
| `make_det_dataset.py` | 方框 detection 版資料集（`--mode panel｜spot`） | 實驗（結果待上傳驗證） |
| `make_pvhsd_dataset.py`、`pvhsd_extract.py` | PV-HSD-2025 外部資料：取 R-JPEG 原始 16-bit、轉成面板標籤資料集 | 實驗（v8pv，無效） |
| `union_hotspot_submissions.py`、`cross_modal_hotspot_fusion.py` | 提交聯集／EO-IR 融合 | 實驗（#15–#17，失敗） |
| `dino_seg.py`、`dino_panel_*.py`、`panel_set_*.py`、`effnet_*.py`、`panel_roi_test.py`、`panel_roi_variants.py`、`topk_hotspot.py`、`peer_template_hotspot.py`、`hotspot_from_crack.py`、`unet_hotspot.py`、`build_rank_normalized_ir.py`、`build_target_style_yolo.py`、`make_composites.py`、`make_test_colour.py`、`eval_*.py`、`vlm_verify.py` | 早期面板分類／亮度正規化／其他方法 | 封存（#6–#17 時期，皆失敗；`dino_seg.py` 仍被其他腳本引用，勿移動） |

## analysis/（評估、診斷、候選檔）

| 檔案 | 用途 | 狀態 |
|---|---|---|
| `flip_model_check.py` | 對 test 預測並產生候選檔（`--conf`）、翻轉保留率等無標註檢查 | 主線 |
| `topn_candidate.py` | 固定熱點數（取信心前 N 個）的候選檔 | 主線 |
| `epoch_count_scan.py` | 同一次訓練各輪權重在 test 上的預測數 | 主線（快照預測數差很多） |
| `compare_models_test.py`、`visualize_test_ir.py` | 固定 10 張 test 圖的多欄預測對照圖／全部 test 圖 | 主線 |
| `vlm_pool.py`、`vlm_tiles.py`、`vlm_assemble.py`、`vlm_repeat.py` | Claude 目視判斷流程：候選池 → 小圖拼貼 → 組裝提交檔 | 主線（#29） |
| `vlm_assemble2.py` | #29 ＋ 盲區面板（0–1 票、規則分數 >30）的判斷 → 擴大版候選檔 | 實驗（待上傳驗證） |
| `vlm_retest.py`、`vlm_distill.py` | #29 的可複現性：重判一致性、規則提煉 | 實驗 |
| `rule_features_train.py`、`rule_test_eval.py`、`rule_candidate.py` | 零參數的「局部異常」規則（面板減鄰居中位數、再減大範圍低頻）：在 train 全部面板上評估、在 test 上對照 #29、與模型共識相乘產生確定性候選檔 | 實驗（無標籤、可複現；候選待上傳驗證） |
| `vlm_auto.py` | 用開源 VLM（本地 Qwen2.5-VL 3B；vLLM 容器 Qwen3-VL-30B）自動判斷面板小圖 | 實驗（3B 零樣本 AUROC 0.81，不足；30B 因顯卡被佔用尚未能測） |
| `fuse_hotspots.py` | 兩個模型的熱點聯集／合議 | 實驗（#28，無益） |
| `dedup_same_label.py` | 刪除同類幾乎完全重疊（IoU≥0.9）的 IR 物件，保留熱點／面板雙胞胎 | **主線**（+0.008 F1_TIoU，官方一對一配對） |
| `vlm_pool_newmodel.py` | 新模型抓到、但 #29 沒看過的面板 → 判斷池 | 實驗（741 片已判斷，未組成候選） |
| `polygon_fit_eval.py` | 保留集上面板多邊形與 GT 的 IoU（多種形狀） | 實驗（IoU 已 0.97，無改進空間） |
| `panel_cls_candidates.py`、`panel_cls_candidate.py` | 用面板分類器分數重新標籤 #25 的面板（兩個檔案內容相近，後者非本次對話所寫，已保留） | 實驗 |
| `det_relabel_candidate.py` | detection 偵測框對應回 #25 面板 → 候選檔 | 實驗（待驗證） |
| `panel_feature_space.py` | 面板 DINOv3／手工特徵 + UMAP（train vs test 域差異） | 實驗（發現偽彩色是另一個域） |
| `fc_sim_stress.py`、`fc_sim_scale.py`、`fc_stress_sets.py`、`roundtrip_stress.py` | 偽彩色流程／縮小拼圖壓力集 | 實驗（壓力集不能預測排行榜） |
| `pvhsd_eval.py`、`imagebind_thermal_probe.py`、`sam3_panel_eval.py`、`sam3_test_vis.py` | 外部資料、ImageBind、SAM 3 的探路 | 實驗（皆不採用） |
| `collect_results.py`、`eda.py`、`domain_shift.py`、`panel_embedding_shift.py`、`test_shift_examples.py`、`dino_test_compare.py`、`crack_to_hotspot_val.py`、`roi_hotspot_eval.py`、`fp_inspect.py`、`quad_fit_check.py` | 早期 EDA／診斷 | 封存 |

## text/、tools/
`text/`：F1_TEXT 的原因說明。

| 檔案 | 用途 | 狀態 |
|---|---|---|
| `vlm_zeroshot_eval.py` | 視覺語言模型零樣本看圖選成因群組；訓練集代理評估 | **主線**（總分最佳的文字方法，F1_TEXT 0.8795） |
| `text_candidate.py` | 只改提交檔的 `reason`（`--mode vlm`／`rule_hot`／`rule_all`／`gbm`），框逐物件不變並跑官方檢查 | **主線** |
| `fewshot_eval.py` | 選句策略離線比較（固定句／規則／梯度提升／few-shot），官方 F1_TEXT 規則的代理分數；`features()` 被 `text_candidate.py` 共用 | 實驗 |
| `crossmodal_rule_eval.py` | 跨模態規則的早期代理估算（`--rescale` 為官方設定） | 封存 |
| `text_baseline.py`、`text_knn_choice.py`、`text_taxonomy.py`、`make_text_choice.py` | 早期固定句、CLIP kNN、分群與 VLM 選句 | 封存 |

`tools/hf_download.py`：下載外部資料／權重。

## 目錄約定（不在 git）
`data/raw`（比賽原始資料）、`data/processed`（YOLO 資料集、灰階 test）、`data/cache`（可重建的快取）、`data/external`（PV-HSD）、`weights/`（預訓練權重）、`outputs/checkpoints`（訓練結果）、`outputs/submissions/{uploaded,candidates}`（上傳過／候選提交檔）、`outputs/predictions`（偵測原始輸出）。
