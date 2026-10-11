# Set-wise 與跨模態 hotspot 實驗（2026-10-10）

## 結論

本輪不再更換 YOLO backbone，而是測試兩個不同的問題定義：

1. 把 hotspot 改成「同一張圖的所有面板共同競爭一個 hotspot／無
   hotspot」的 list-wise ranking。
2. 把 EO crack 當成獨立證據，透過 panel layout 映射到 IR，再與 IR
   候選融合。

Set-wise objective 能控制誤報數，但手工 thermal features 無法跨越所有
場景；跨模態融合則產生 54 個與目前 IR 候選完全不重疊的候選，值得優先
上傳驗證。

## Set-wise ranker

程式：`scripts/pipeline/panel_set_ranker.py`

- 每張影像是一個 set，使用全部面板，不抽樣 normal panel。
- panel logits 與一個可學習的 `no hotspot` logit 共同做 list-wise loss。
- 不使用絕對座標，避免位置捷徑。
- 輸入包含 panel 內局部熱異常及相對同圖其他 panel 的 robust statistics。
- clean 與 INFERNO/JPEG round-trip stress 同時訓練，另加相對 logits
  consistency loss。
- 使用 strict scene-group 5-fold，而不是隨機影像切分。

25 epochs、加入 consistency 前的 pooled strict-CV：

| 輸入 | Top-1 | Precision | Recall | Decision F1 |
|---|---:|---:|---:|---:|
| clean | 0.722 | 0.787 | 0.423 | 0.550 |
| round-trip stress | 0.708 | 0.892 | 0.519 | 0.656 |

主要反證：fold 0 的 clean/stress top-1 只有 0.367/0.300；加入 consistency
後為 0.358/0.358，仍未解決。其他 folds 可達約 0.80–0.95。這表示
list-wise loss 有效控制 cardinality，但手工 thermal features 沒有足夠的
跨場景辨識力。因此不建議直接將此模型送 leaderboard，也不應以其他四折
的高分掩蓋 fold 0。

### DINOv3 panel embedding

將同一個 set-wise objective 的輸入換成 rectified panel 的 DINOv3
mean+max embedding 後，strict scene-group 5-fold pooled 結果為：

| Top-1 | Precision | Recall | Decision F1 |
|---:|---:|---:|---:|
| 0.977 | 0.970 | 0.914 | 0.941 |

五折 F1 為 0.915、0.970、0.996、0.961、0.816。這證明 DINO embedding
加 set-wise loss 能解決 labelled train 的跨場景辨識，但仍不能證明 test
hotspot 與 train 同分布。

為了移除整張圖共同的相機、場景及色盤捷徑，後續改用
`cosine_center`：每片 panel embedding 先做 L2 normalization，再扣掉同圖
所有 panel embedding 的平均。模型因此只能學 panel 相對於同圖其他 panel
的方向差異。相同 25 epochs、相同 strict folds 的 pooled 結果為：

| 輸入 | Top-1 | Precision | Recall | Decision F1 |
|---|---:|---:|---:|---:|
| raw DINO | 0.977 | 0.970 | 0.914 | 0.941 |
| cosine-centered DINO | **0.984** | **0.978** | **0.951** | **0.964** |

最弱 fold 4 的 F1 從 0.816 提升到 0.945、recall 從 0.689 提升到
0.984。單純在 raw embedding 上扣平均的 50-epoch fold-0 F1 只有 0.904，
而相同條件的 raw/cosine-centered 為 0.923/0.930，顯示改善不是任意
centering 或 epoch 數造成。

額外消融排除了兩個更簡單的解釋：

- 完全不學 hotspot、只選同圖 cosine/L2/kNN 最離群 panel，在 428 張
  positive train images 的 top-1 只有 9–12%。Hotspot 並不是一般意義的
  最亮或最離群 panel，純 one-class anomaly detection 不成立。
- Cosine-centered 線性 head 在 fold 4 可達 F1 0.958，但 fold 0 只有
  0.306；單一線性方向無法描述所有場景。hidden=16 的 pooled F1 0.951，
  仍低於 hidden=64 的 0.964。最佳組合因此是「移除同圖共同 domain
  component，再保留小型非線性 head」，不是單純降低模型容量。

全資料模型在 696 張 test 中直接選出 173 個 hotspot，低於 train 的
428/1046 positive-image prior；另產生固定先驗的 top-286 候選。兩份皆通過
官方格式檢查，但在確認 test domain 問題前不應把 CV 分數直接當成
leaderboard 預期。

Cosine-centered 全資料模型直接選出 165 個 hotspot；其 test 候選的
`hot_similarity - normal_similarity` 中位數由 raw 模型的 -0.0035 改善至
接近 0，但仍未達 train hotspot 的 +0.0156。新舊 direct 候選只重疊 28 個，
因此 leaderboard 是必要驗證，不能由離線 CV 宣稱問題已完全解決。

結果：

- `outputs/experiments/panel_set_ranker_strict_cv.json`
- `outputs/experiments/panel_set_ranker_fold0_consistency.json`
- `outputs/experiments/panel_set_ranker_features.npz`
- `outputs/experiments/panel_set_ranker_dino_strict_cv.json`
- `outputs/checkpoints/panel_set_ranker_dino_all.pt`
- `outputs/checkpoints/panel_set_ranker_dino_cosine_center_all.pt`
- `outputs/experiments/panel_embedding_shift_cosine_center.json`
- `outputs/submissions/candidates/final_official_panel_set_dino_cosine_center_direct.json`
- `outputs/submissions/candidates/final_official_panel_set_dino_cosine_center_top286.json`

## Test hotspot 外觀與 panel-level domain shift

Test 沒有標註，所以無法由影像本身直接確認「真 test hotspot 長什麼樣」。
可檢查的是 test 候選是否獲得 labelled train hotspot 的 representation
support。`scripts/analysis/panel_embedding_shift.py` 使用同一份 rectified
DINO embedding，並以不同 strict scene fold 的最近鄰校準，避免同場景
近重複影像高估相似度。

主要結果：

- train hotspot 的 `hot_similarity - normal_similarity` 中位數為 +0.0156，
  p10 為 +0.0046。
- set-wise top-286 test 候選的中位數為 -0.0025；直接 null decision 選出的
  173 個中位數也只有 -0.0035。典型 test 候選在 DINO 空間中反而更接近
  train normal panel。
- 原生灰階 test 全 panel 的差值中位數為 -0.0240；偽彩色還原 test 為
  -0.0179。問題同時存在於兩群，不能只歸因於 INFERNO 反轉。
- 視覺對照顯示許多最高分 test 候選是 panel 邊界的局部亮斑、反光或被
  crop 截斷的高亮區；最近的 train hotspot 常是整片較均勻的 panel 或緩慢
  熱梯度。這支持「模型在 test 抓到的 cue 與 train 標註 hotspot cue 不同」。

這項分析不能區分兩個仍可能同時存在的原因：(1) test 真 hotspot 比例較低；
(2) test 的 hotspot 外觀或標註準則不同。要識別因果，仍需要 leaderboard
的分域 probe、少量 test 標註，或主辦方提供標註定義／原始溫度資料。

產物：

- `outputs/experiments/panel_embedding_shift.json`
- `outputs/experiments/panel_hotspot_nearest_pairs.jpg`
- `outputs/experiments/panel_hotspot_nearest_pairs_rectified.jpg`
- `outputs/submissions/candidates/final_official_panel_set_dino_direct.json`
- `outputs/submissions/candidates/final_official_panel_set_dino_top286.json`

## EO crack → IR hotspot 跨模態融合

程式：`scripts/pipeline/cross_modal_hotspot_fusion.py`

已知 labelled validation 上 EO crack 映射至 IR panel 約為 precision 0.48、
recall 0.82；EO crack 排行榜分數為 0.9036。以
`consistency_ratematch_votes111` 的 386 個 IR hotspot 為 base：

- 映射出 54 個 EO-supported IR panels。
- 54 個與 base hotspot 完全零重疊，證明是獨立訊號。
- fixed-count 版本替換 51 個灰階、3 個偽彩色最低分 IR candidates。
- 替換後仍為灰階 275、偽彩色 111，總計 386 個 IR hotspot。
- union 版本為灰階 326、偽彩色 114，總計 440 個 IR hotspot。
- 兩版均通過官方 `make_submission.py --check`。

候選：

1. `outputs/submissions/candidates/final_official_cross_modal_replace.json`
2. `outputs/submissions/candidates/final_official_cross_modal_union.json`

建議先上傳 fixed-count replace。它保留已校準的類別數量與兩個 IR domain
配額，只測試「EO 映射候選是否比 IR 尾端候選更準」這一個變因。第二個
額度再上傳 union，可判斷 mapped panels 是否應全部保留。

## 下一步

若 fixed-count 提升，下一版應把 IR score、EO mapped distance、layout
inlier ratio 與 image-level null choice 一起放入 set-wise fusion model；若兩版
都下降，則 EO/IR 的 test pairing 或共同缺陷比例與 training 不同，停止投入
跨模態路線。視覺 encoder 的下一個合理實驗是保留本輪 list-wise loss，將
手工 features 換成預訓練 embedding，而不是再做獨立 panel BCE。

## 排行榜結果（2026-10-10）

| 上傳 | 檔案 | hotspot | F1_TIoU | F1_TEXT |
|---|---|---:|---:|---:|
| #15 | `final_official_panel_set_dino_cosine_center_top286.json` | 0.0340 | 0.6079 | 0.0 |
| #16 | `final_official_consistency_ratematch_votes111.json`（fusion 的 base） | 0.1306 | 0.6407 | 0.6931 |
| #17 | `final_official_cross_modal_replace.json` | 0.1242 | 0.6384 | 0.6931 |

- Set-wise DINOv3：strict CV F1 0.964 在 test 只剩 0.034，與 embedding shift 分析（test 候選缺乏 train hotspot 的 representation support）一致。
- 跨模態：#17 對 #16 是單一變因（54 個交換），分數下降，依本文件「下一步」的規則停止跨模態路線。
- #15 的 F1_TEXT 為 0（異常 342），推翻「異常數 ≥338 就有文字分」的規則；原因不明。
