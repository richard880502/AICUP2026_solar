# 外部資料與下一輪實驗（2026-10-17，台北時間）

目標：突破 #29 的 hotspot 0.42953，而非只增加與 #29 的一致率。

## 已確認的限制

- 基本 DANN 已做過：凍結 AnyThermal 特徵的小網路沒有消除偽彩色域差異；加一致性／熵最小化造成正例預測萎縮。不要把同一實驗重跑當作新方向。
- #29 的判斷可作診斷，不能當 test 真值或用來訓練；與 #29 重疊低不足以否定新模型。
- 移植增加背景及位置多樣性，沒有增加獨立真實缺陷的形態多樣性。

## 新取得的資料

### ThermoSolar-PV

- 原作者程式庫：https://github.com/P-Darabi/SolarPanelsDefectDetector
- 資料：https://www.kaggle.com/datasets/pkdarabi/solarpanel
- 已下載壓縮檔：`data/external/research_20261017/thermosolar_pv.zip`。
- 原作者說明：2723 張原始灰階影像，8 類異常；包含單／多熱點、二極體、旁路子串與整串故障。
- 解壓內 README 宣稱 7339 張增強影像；實際數量及分割需另查核。
- 授權需區別：Kaggle metadata 為 CC BY-NC 4.0，程式庫 MIT；內附舊 Roboflow YAML 還標為 Private，需保留此差異，不把 MIT 當作資料授權。
- 潛在用途：以外部真實標註學習多類缺陷，對官方面板多邊形做獨立評分；不要把所有未標註外部面板直接視為可靠正常樣本。
- 必查：原始檔名前綴跨 split 的重複、標註範圍是熱點或全片面板、類別到官方 hotspot 的定義差異。

### Tunghai University Drone

- 使用者指定優先研究此來源；ThermoSolar 首輪保留作比較。
- https://universe.roboflow.com/tunghai-university-cqfqx/drone-du48e
- 頁面目前顯示 4252 張原始影像；版本 8 顯示 11607 張，不能當成獨立場景數。
- 授權 CC BY 4.0。已取得示例：`data/external/research_20261017/drone_sample.jpg`。
- 目視示例為偽彩色近距離面板，附 FLIR 溫標；尚不能推論整體與官方 test 相似。
- 未帶金鑰的公開 API 回覆需要 API key；完整標註尚未取得。
- 使用者後續指定以東海作增量訓練。重新查核 v7（`/dataset/7`）為 4252 張、640x640、無離線增強，train 3678 / valid 339 / test 235，優先取得此版 YOLOv8 匯出以減少重複增強。v8 的 11607 張不當成獨立來源數。
- 本地目前只有 drone_sample.jpg，沒有完整東海 ZIP。取得後先審核 0/1/2/fault/hotspot 的實際標註定義，再從現有官方模型小學習率微調並混入官方訓練資料；保留官方場景驗證，避免用已見過保留圖的權重來聲稱嚴格泛化結果。最終須產出固定幾何候選及官方格式檢查。

### Tunghai Drone 2 補查

- 使用者另提供 https://universe.roboflow.com/tunghai-university-cqfqx/drone-2-bpoq0 。公開頁標 CC BY 4.0、4252 張、相同五類 0/1/2/fault/hotspot，但 dataset versions 為 0，Dataset 連結回傳 404；目前無可確認的完整匯出版本。
- Drone 與 Drone 2 第一張公開示例連結完全相同：`https://source.roboflow.com/YzsiQ9MYIKV10IaWgUWuDS7TdFr1/00aTDssdi8yC9L4TnueO/thumb.jpg`。證明至少共用此示例，不足以證明全量相同；不可先計作額外 4252 張獨立資料。
- 優先取得 Drone v7 的完整標註匯出；Drone 2 待可匯出後用原圖名稱／內容及標註差異去重。兩者類名本身不足以確定 0/1/2 的語意，也不把 fault 一律視為官方 hotspot。

### CSD

- https://universe.roboflow.com/internship-rm8ws/csd-ec2ty
- 頁面目前 580 張影像；版本 1 顯示 1514 張。先前記為「包含增強」缺乏足夠證據：重新查核 v1 頁面反而標示 No augmentations、Grayscale applied，版本間數量差異待實際檔案核對。
- 頁面 MIT；三類 diode / hotspot / hotspots。
- 已取得示例：`data/external/research_20261017/csd_sample.jpg`，為灰階航拍。
- 使用者指定優先研究 CSD。新查核 v2 https://universe.roboflow.com/internship-rm8ws/csd-ec2ty/dataset/2 ：580 張、640x640、無離線增強，但全部在 train，valid/test 均 0。優先取得 v2 YOLOv8 匯出，依場景去重並自行保留驗證，不能直接照原切分報泛化分數。
- 三類 diode / hotspot / hotspots 須先看實際框選範圍：局部熱區、單片面板與多片群組不能不經核對直接合併。計畫先以既有權重在 CSD 做零微調外部評估，確認缺陷語意與遷移缺口，再用官方資料回放的小學習率增量微調作對照。未取得完整 ZIP 前不宣稱已訓練或可提升官方分數。

## 實驗原則

1. 外部資料先檢查真實標註與獨立來源數，分割必須先於增強。
2. 保留完整來源或場景作跨域驗證；不以隨機影像切分的高分選模。
3. 先建立外部資料獨立訓練基線，再比較加入競賽 train 或成像增強；避免一次混入多種改動。
4. 固定官方面板幾何，將缺陷分類與面板定位分開比較。
5. 新候選可對照 #29 觀察差異，但成績提升仍須官方評分證明。

## 實際資料稽核與首輪基線

- 壓縮檔實際包含 train 6924、valid 400、test 15 張影像。
- 去掉 `.rf.` 渲染 hash 後，train / valid 共享 47 個原始名稱，train / test 共享 5 個，valid / test 共享 1 個。
- train 標註中有 156 行多邊形，其餘為方框；不可直接假定全檔同格式。
- `scripts/pipeline/prepare_thermosolar.py` 保留 test 名稱優先、再 valid、再 train；每個原始名稱只選一個既有渲染，將多邊形轉外接框。
- 產物 `data/processed/yolo/thermosolar_original_disjoint_v2`：train 2030、valid 386、test 15；實測三組兩兩原始名稱交集均為 0，圖片連結有效，所有產出標註均為五欄。
- 這是原始名稱不重疊，**不是場址獨立驗證**；同航次其他畫面仍可能跨 split。test 僅 15 張，不適合作為主要模型選擇依據。
- 首輪：YOLO11s detection、COCO 起點、僅外部八類標註、640、30 epochs、batch 16、seed 0、flipud 0.5、GPU 0；名稱 `thermosolar_original_disjoint_v2`。
- 日誌 `outputs/experiments/logs/train_thermosolar_original_disjoint_v2.log`；記憶體 watchdog 下限 4000 MiB。
- 新腳本檢查：`pylint scripts/pipeline/prepare_thermosolar.py` 10.00/10；`mypy scripts/pipeline/prepare_thermosolar.py` 無問題。尚未 commit。
- 狀態：已啟動訓練；尚無官方成績，不能宣稱改善。
- 已接續 `scripts/tools/finish_thermosolar_baseline.sh <training_pid>`：等待指定訓練程序退出，確認 results.csv 已完成 30 輪，才用 best.pt 推論 696 張灰階還原後的官方 IR 影像。
- 推論保留八類分數，以 `scripts/analysis/map_external_boxes.py` 將 box 中心映射到 #25 的固定面板多邊形，輸出 `outputs/predictions/thermosolar_original_disjoint_v2_panel_scores.json`；不更動 EO 或面板幾何。
- 映射工具檢查：矩形內／外／邊界、兩個缺陷類別獨立分數、缺少 confidence 時拒絕；全部通過。兩個新增 Python 腳本一起執行 pylint 10.00/10、mypy 無問題；後續 shell 經 bash -n 通過。

## 推論比例比較與補充資料

- 實際抽查外部 train 102 張、valid 20 張皆為 640×640；官方 IR 696 張為 640×512。
- 標準 YOLO letterbox 與外部資料原先 Stretch 前處理不同。因此額外建立 640×640 拉伸輸入，和保留原比例的基線比較，不事先宣稱其中一種必然較好。
- 準備工具 `scripts/pipeline/prepare_square_ir.py` 使用 Pillow；pylint 10.00/10、mypy 通過。最初 OpenCV 版本遇到 pylint native extension 成員辨識問題，已改為可正常靜態檢查的 Pillow 實作，沒有加入 disable。
- `scripts/tools/finish_thermosolar_square.sh` 等待相同訓練完成後，確認 696 張輸入齊全，於 GPU 1 推論並映射分數。正規化框中心仍可用原影像 640×512 尺寸還原。
- 另已下載 RaptorMaps 原始 `infrared_solar_modules.zip`（約 14.8 MiB），來源 https://github.com/RaptorMaps/InfraredSolarModules 。實讀 metadata 20000 筆，正常 10000；Cell 1877、Cell-Multi 1288、Hot-Spot 249、Hot-Spot-Multi 246，另有 diode、offline、shadowing 等類別。這是影像數，不代表獨立場址數。
- 原始 metadata 部分類別數與 README 表格略有出入，後續以實際 metadata 為準；目前尚未把這批資料加入訓練。
- 早期診斷：訓練持續時另存當下 best.pt 為 `weights/early_probe.pt`，對 10 張指定官方影像推論；這不是最終模型。test_293 出現 61 個 SingleByPassed、14 個 MultiDiode，目視大量覆蓋正常外觀面板，提示不可將八類直接合併為官方 hotspot；是否改善需後續成熟權重驗證。
- 早期推論發現本版 YOLO CLI 將相對 project 路徑加上 runs/detect 前綴；兩份後續腳本已改為絕對 project 路徑，重新通過 bash -n，僅重啟等待腳本，訓練程序未重啟。
- 同一早期權重的 8 張原比例／拉伸比較（conf 0.1，僅計 class 2/5）：001 4/7、065 6/5、075 1/1、293 8/8、370 0/0、432 0/0、595 1/0、611 0/0。拉伸沒有一致改善，還增加某些圖的旁路類預測；這只診斷輸出差異，不是準確率比較，完整模型仍保留兩路推論。

## 固定幾何候選產生器

`scripts/analysis/external_score_candidate.py` 讀取每片面板的各類分數，保留 EO 與所有多邊形座標。預設僅使用外部 class 2 / 5（MultiHotSpot / SingleHotSpot），其他類別需明確指定，避免把陰影或整串異常的定義直接混同官方 hotspot。

- 只有分數達正值門檻的面板會被選入；`--top-n` 是上限，不會從零分面板湊滿數量。
- 分數覆蓋必須與基底 IR 面板完整對應；缺漏、重複、額外面板及非法 confidence 會拒絕。
- 實測 EO 保留、輸入不被修改、幾何保留、零分排除與覆蓋檢查全部通過。
- `pylint scripts/analysis/external_score_candidate.py` 10.00/10，`mypy scripts/analysis/external_score_candidate.py` 無問題。
- 產物仍需經 `scripts/pipeline/finalize_submission.py` 的官方格式檢查；未上傳前不可宣稱成績提升。
- 已以真實基底幾何及人造單一正例分數做端到端格式測試：官方 `make_submission.py --check` exit 0，1392/1392 影像、65623 物件；這是暫存目錄中的格式測試，**不是新模型預測，也不是上傳候選**。

## 用真實 train 標註檢查類別轉移

- 抽查四張外部測試圖，class 2 多熱點通常框整片面板，class 3 旁路可能只框子串；這是有限抽查，不能代表所有標註。
- 新增 `scripts/analysis/evaluate_external_source.py`：外部模型輸出映射到競賽 train 的真實面板多邊形，逐類別及預先定義的組合計算 tie-aware AUROC。這只是向競賽 train 域的遷移診斷，不是 test 準確率或排行榜估計。
- 類別組合：hotspot_only = 2/5；hotspot_and_diode = 1/2/4/5；all_classes = 0–7。判讀時不使用 #29 判斷來選外部分類標籤。
- `scripts/tools/finish_thermosolar_source_eval.sh` 已排定於 30 輪完成後自動推論競賽 train，再產生 `outputs/predictions/thermosolar_source_eval_metrics.json`。
- 檢查：以 `PYTHONPATH="$PWD" pylint` 檢查新評估工具及兩個本輪修改的相關工具，10.00/10；mypy 三檔通過。AUROC 已檢查完美／反向／全同分／部分同分四個例子。
- 另以 20 組包含同分的隨機案例對照 sklearn AUROC，全部一致。

### 中期權重的實際轉移診斷

主訓練進行約第 10 輪時，複製當時 best.pt 為 `weights/mid_probe.pt`；未停止訓練。外部資料獨立訓練的模型推論競賽 train 全部 1046 張影像，1015 張有至少一個 conf≥0.01 的框。對全部 26701 個已標註面板（444 熱點）以中心點映射評估：

| 外部類別分數 | AUROC |
|---|---:|
| MultiDiode（1） | 0.6152 |
| MultiHotSpot（2） | 0.8742 |
| SingleByPassed（3） | 0.5144 |
| SingleDiode（4） | 0.7435 |
| SingleHotSpot（5） | 0.6352 |
| 2/5 取最大值 | 0.9511 |
| 1/2/4/5 取最大值 | 0.9523 |
| 全八類取最大值 | 0.9496 |

這支持先用 2/5 作簡單基線；加入其他類別沒有明顯 train 域優勢。它不代表 test AP 或官方 F1，也尚未排查外部來源與競賽來源是否有實體場景重複。接續對相同中期權重做完整 test 推論，避免等到 30 輪才發現映射或輸出問題。

### ThermoSolar 30 輪與完整後續結果

30 輪正常完成，最後一輪來源 valid mAP50 0.69245、mAP50–95 0.45305。原比例、方形拉伸推論及競賽 train 真實標註評估三個後續程序皆正常完成。

| 完整模型純熱點類輸入 | 門檻 0.10 預測數 | 門檻 0.25 | 門檻 0.50 | 前746 偽彩色／灰階 | 與 #29 重疊 |
|---|---:|---:|---:|---|---:|
| 原比例 | 1876 | 1186 | 479 | 389／357 | 183 |
| 方形拉伸 | 1957 | 1230 | 507 | 433／313 | 191 |

完整模型在競賽 train 26701 面板／444 熱點上的 AUROC：純熱點 2/5 **0.8994**、熱點加二極體 0.9097、全部類別 0.9382。中期純熱點曾為 0.9511；因此更高的來源驗證成績沒有保證向官方 train 域的遷移，更不能保證 test 成績。尚不能僅從此判定原因是特徵過擬合或標註定義差異。

已產生 `final_official_thermosolar_original_disjoint_v2_hot_top746.json`、`final_official_thermosolar_square_hot_top746.json`，位於 candidates，兩份皆經官方格式檢查 exit 0；未上傳、未宣稱成績提升。方形拉伸沒有消除排序差異，後續以混合真實官方標註的微調作為待驗證方向。

### 中期權重的完整 test 輸出

696 張完成推論，677 張至少有一個 conf≥0.01 的外部異常框；映射到 #25 的全部 29352 個 IR 面板。此數包含小面板，因此略多於先前分類器快取的 29304 片，不能直接依快取陣列位置對齊，須用 key / object index。

| 純熱點類門檻 | 預測面板 | 偽彩色 | 灰階 |
|---|---:|---:|---:|
| 0.01 | 6880 | 3184 | 3696 |
| 0.10 | 1953 | 1012 | 941 |
| 0.25 | 785 | 386 | 399 |
| 0.50 | 129 | 77 | 52 |

前 746 片門檻為 0.256451，偽彩色 366／灰階 380，與 #29 重疊 186。這是分布差異診斷，不是準確率；不能僅憑重疊低就判失敗，也不能用 train 高 AUROC 宣稱突破。中期候選為 `outputs/submissions/candidates/final_official_thermosolar_mid_hot_top746.json`；正式 30 輪仍持續訓練，尚未上傳。

## 第二輪資料搜尋：可直接取得的偽彩色影像

### Solar Panel Hotspot（pythonafroz）

- https://www.kaggle.com/datasets/pythonafroz/solarpanelhotspotimage
- 已下載 `data/external/research_20261017/pythonafroz_hotspot.zip`，約 38.6 MiB。Kaggle metadata license 為 Unknown，未找到原始發布來源；不把它當作已確認可再散布的資料。
- 實際 train 769／valid 289／test 88 張，CSV 標註單一 `Fault` 類；框數 3959／1721／324。
- 只有 373 個原始名稱：235 個 frame 命名、137 個 image_0 命名及 1 張其他命名。影像數不等於獨立缺陷數。
- 原始切分的原圖名稱交集：train/valid 169、train/test 72、valid/test 32，**原切分不可用於可信驗證**。
- 已產生兩張各 20 圖的標註審查拼貼：`afroz_frame_audit.jpg`、`afroz_image__audit.jpg`（同上資料夾）。frame 群混有近距離熱面板、大範圍航拍與無框畫面；image_0 群主要是同一屋頂陣列不同角度的局部熱點。有限來源的重複仍嚴重，但偽彩色外觀值得作獨立來源基線。
- 優先下一步：合併原 split 後依原圖去重，分開記錄 frame / image_0 來源，檢查標註粒度，再做 source-only 推論；不要直接把數千增強框當作數千獨立缺陷。
- 已以 `scripts/pipeline/prepare_afroz.py` 合併各原 split，按原圖名稱只保留一個渲染，再以名稱 SHA256 固定切分，得到 train 294／valid 79，兩者原圖交集為 0。保留原始偽彩色，唯一輸出類別仍命名 fault，不擅自改寫外部標註定義。
- 這仍可能讓鄰近影格／相同實體缺陷跨 split，因此 valid 僅監測訓練，不能證明新場址泛化。manifest 保存每個原圖與選用渲染，可重建來源群組。
- 新腳本 `pylint --max-line-length=80 scripts/pipeline/prepare_afroz.py` 10.00/10；`mypy scripts/pipeline/prepare_afroz.py` 通過；實際資料檢查 373 原圖唯一、標註皆為五欄 class 0、圖片標註配對通過。
- 已啟動 `afroz_raw_external`：YOLO11s COCO 起點、40 輪、batch 16、640、GPU 1、workers 2、RAM cache、flipud 0.5、scale 0.5。只使用新外部標註，不使用官方 test 偽標籤。
- 已接續 `scripts/tools/finish_afroz_baseline.sh`，完成 40 輪後比較原始 test 與灰階還原 test，保留 #25 面板幾何，用 class 0 前 746 個非零分數產生候選，再跑官方格式檢查。shell 通過 bash -n；尚無模型成績。
- 框架實際掃描 train 294 張（31 張無框）、valid 79 張（4 張無框），均為 0 corrupt；RAM cache 有框架提示的非位元組級確定性限制。
- 第 2–3 輪曾出現很高的驗證分類損失（55580／7098），第 4–6 輪恢復，未重啟或更改超參數。第 10 輪外部 valid mAP50 0.7204、mAP50–95 0.3126；因相同場景仍跨 split，這僅證明能學習該來源，不能作競賽提升證據。
- 40 輪資料已寫入 results.csv：最後一輪 mAP50 0.8898、mAP50–95 0.4468，best.pt 依來源驗證選取；等待程序完成最後驗證後自動做兩路競賽推論。
- 另外做 373 張外部原圖對競賽 train 1046／test 696 張的 8 方位 dHash 粗篩，距離≤4 有 20／8 組候選。已目視最近的一組 train 與最近兩組 test 配對，均不是相同畫面，屬低頻明暗分布的誤匹配。結果保存在 `data/cache/afroz_perceptual_overlap.json`；這不是完整來源去重，也不能證明不同場址，未依粗篩結果任意刪除訓練資料。

### Afroz 完整訓練與兩路推論結果

- 40 輪正常結束，best.pt 最後重驗 mAP50 0.906、mAP50–95 0.452（同來源驗證限制如上）。
- 原始競賽 IR 651／696 張有 conf≥0.01 的框，灰階版本 644／696；兩路皆完成面板映射及官方格式驗證（exit 0，1392 影像、65623 物件）。

| 輸入 | 門檻 | 面板總數 | 偽彩色域 | 原生灰階域 |
|---|---:|---:|---:|---:|
| 原始 | 0.10 | 4517 | 1833 | 2684 |
| 原始 | 0.25 | 2576 | 863 | 1713 |
| 原始 | 0.50 | 755 | 201 | 554 |
| 灰階還原 | 0.10 | 3126 | 444 | 2682 |
| 灰階還原 | 0.25 | 1913 | 195 | 1718 |
| 灰階還原 | 0.50 | 589 | 32 | 557 |

前 746：原始輸入偽彩色 201／灰階 545（門檻 0.501154，與 #29 重疊 70）；灰階還原偽彩色 53／灰階 693（門檻 0.469677，與 #29 重疊 36）。重疊仍只作診斷，不是正確率。

候選 `final_official_afroz_raw_top746.json`、`final_official_afroz_gray_top746.json` 已在 `outputs/submissions/candidates/`，未上傳。已目視原始輸入候選中預測數最多的六張圖（`outputs/experiments/score_vis/afroz_raw_top746_largest.jpg`）：常把同一陣列中多片面板重複出現的下緣亮點一起選入，與先前灰階接線盒疑似誤報模式相似；這不是官方標註，不能量化其 precision。

下一個可驗證假設：外部偽彩色正例提供新缺陷樣貌，但缺少競賽域正常亮點的對照。以競賽 train 的真實正常面板及熱點標註做混合訓練，保留灰階正例以避免「灰階=正常」捷徑；不把 test 的人工判斷轉作訓練標籤。來源單獨訓練的兩份候選目前不宜直接取代 #29。

### Afroz + 官方真實標註混合微調

- 新增 `scripts/pipeline/prepare_external_mix.py`，官方資料依現有 IR_fold1 分割：訓練 813 張、驗證 233 張。只將真實 hotspot 多邊形轉成 class-0 外接框，solar_panel 當背景；不引入 test 判斷。
- 合併外部去重資料後 train 1107／valid 312。訓練來源組成：官方熱點圖 319、官方無熱點圖 494、外部有框圖 263、外部無框圖 31；驗證對應 109／124／75／4。
- 實際檢查原始影像路徑在 train / valid 間無交集，輸出全為 class-0 五欄框；矩形多邊形轉框及正常面板排除的案例通過。它仍不是實體缺陷／場址獨立切分。
- 新腳本 `pylint --max-line-length=80 scripts/pipeline/prepare_external_mix.py` 10.00/10、`mypy scripts/pipeline/prepare_external_mix.py` 通過。
- 訓練 `afroz_official_mix_ft`：從外部模型 best.pt 微調、20 輪、AdamW lr0 0.0003、batch 16、640、GPU 1、flipud 0.5、scale 0.65、close_mosaic 5、RAM cache。這是整體微調實驗，不是單變因因果比較。
- 外部框可能標局部熱區，官方框標整片面板；這項標註粒度差異仍存在，是此簡單混合基線的限制，推論一律映射回固定面板幾何比較。
- 通用化後續腳本參數（預設行為不變）：`finish_afroz_baseline.sh <pid> [checkpoint_name] [required_epochs] [run_prefix]`；混合微調完成後自動產生 raw / gray 兩路候選並驗證。bash -n 通過；記憶體 watchdog 下限 4000 MiB。
- 增加分來源驗證：`data_official.yaml` 僅包含原先保留的官方 233 張，`data_afroz.yaml` 僅含外部 79 張；不改訓練分割。`scripts/tools/evaluate_mix_domains.sh` 於完成後用 source-only 與混合權重在相同子集分別跑 YOLO val（GPU 0，plots=False），bash -n 通過。
- 分來源 mAP 同時受定位及標註粒度影響，不能將其差異全解釋成分類能力或 test 效果；最後仍依固定面板映射與官方成績判讀。

### 混合微調完成與驗證可信度補查

- `afroz_official_mix_ft` 20 輪完成，最佳權重重驗整體 mAP50 0.935、mAP50–95 0.562。
- 相同官方驗證子集上，Afroz 單來源 mAP50 0.00107，混合微調 0.981；外部子集分別 0.902、0.910。這不是官方 test 分數。
- raw / gray 候選皆通過官方格式檢查。raw 前 746 片為偽彩色 690、灰階 56；gray 為 564、182。數量與 #29 重疊只能作分布診斷。
- raw 候選已確認影像鍵、物件數、全部座標與 EO 內容皆與 #29 相同。目視六張高預測數影像，有明顯局部熱點也有可疑區域，不能據此量化 precision。
- 新增實際分群交集檢查結果 `outputs/experiments/mix_validation_group_audit.json`：原 splits.json 分群無交集；但依現有 splits_strict.json 較粗場景分群，233 張驗證中 229 張的群組在訓練出現。群組是影像相似度近似，不是實體場址真值。
- 因此不把 0.981 解讀為跨場景泛化。建立 `strict40_official`（834 train／212 valid）及 `strict40_afroz_mix`（1128 train／相同 212 valid），依 splits_strict.json fold 1 保留官方驗證，官方群組交集為零。混合版僅加入 Afroz train 294 張，不用 Afroz valid 選模型。
- 啟動 `strict40_official_coco`、`strict40_afroz_mix_coco`：同一 `weights/yolo11s.pt` 起點，30 輪、AdamW lr0 0.001、batch 16、640、seed 0、scale 0.65、flipud 0.5、close_mosaic 5，分別 GPU 0 / 1。原始高分混合權重不作這輪起點，因其已見過嚴格切分的保留圖。
- 比較固定輪數的資料加入效果；混合版每輪批次較多，總更新步數並不相同，因此仍非等算力因果實驗。兩輪均未使用 test 標註。尚待完成及官方評分。
- 實際標註統計：官方 train 834 張、343 張陽性、358 框；共同 valid 212 張、85 張陽性、86 框。外部新增 train 294 張、263 張陽性、1839 框，框數與粒度明顯不同。結果保存 `outputs/experiments/strict40_dataset_counts.json`。
- 建立 `data/cache/strict40_valid_official/`，只連結 212 張保留圖與真實 LabelMe 標註，保留原始 train_ 名稱以正確映射。新增 `scripts/tools/finish_strict40_panel_eval.sh`，各自等待本輪訓練 PID 結束並檢查 30 輪完成，再推論保留圖與計算 class 0 面板 AUROC；未使用 test 判斷。`bash -n scripts/tools/finish_strict40_panel_eval.sh` 通過。其餘類別報表是既有通用評估器輸出，這兩模型只判讀 class 0。
- 接續 `scripts/tools/finish_strict40_candidate.sh`，等待各自評估程序結束、要求 metrics 檔存在，才用最佳權重推論原始 test。以 #29 作 baseline，保持 EO／幾何，映射 class 0 並產出 `final_official_strict40_{official,afroz_mix}_coco_raw_top746.json`，再執行官方格式檢查。兩份待比較，非已推薦或已上傳；746 是與 #29 等數量的排序對照上限，不是已驗證最佳門檻。shell `bash -n` 通過。
- 增加受控色盤偏移檢查：同一 212 張保留圖讀為灰階，以 OpenCV INFERNO LUT 轉 PNG，保存 `data/cache/strict40_valid_inferno/image`。不改真實標註、不做 test 判斷或訓練；未正規化每圖亮度，因此只測特定固定色盤轉換，不能等同真實 test 域。
- `scripts/tools/finish_strict40_color_stress.sh` 等各自候選產生程序完成，再對上述 INFERNO 保留圖推論，沿用原始官方面板 truth，計算 class 0 AUROC。此流程排在同 GPU 原有作業後，避免並行爭用；`bash -n` 通過。目的是檢驗外部資料對色盤改變的適應，不能用合成域成績宣稱官方成績提升。

### 嚴格場景對照：官方模型完成

- `strict40_official_coco` 30 輪正常結束，best.pt 最後重驗 P 0.999、R 0.988、mAP50 0.994、mAP50–95 0.924。
- 原灰階保留集 7514 面板／86 熱點，class 0 面板 AUROC **0.9999859**；同一保留圖轉 INFERNO 後 AUROC **0.4945**。後者為固定合成色盤壓力測試，不是真實 test 精確率，但直接證明原灰階高分不代表色盤適應。
- 已產出 `final_official_strict40_official_coco_raw_top746.json`，官方格式檢查 exit 0：1392 keys、65623 objects、419 異常（363 hotspot + 56 crack）。top746 是上限，實際僅 363 個非零合格面板，沒有補入零分面板。
- 實際候選熱點分布為偽彩色 66、灰階 297；audit 確認與 #29 的 image keys、各圖物件數、全部 points、完整 EO 內容相同。證據 `outputs/experiments/strict40_official_candidate_audit.json`。
- 不優先推薦此官方單來源候選：色盤壓力測試崩壞，且沒有官方分數支持。等待混合模型完成相同評估後，選擇實際可送評分的候選；不把本地高分當作提升已證實。

### 嚴格場景對照完成：推薦官方評分的候選

- `strict40_afroz_mix_coco` 30 輪及後續流程正常結束，best.pt 官方保留集 mAP50 0.995、mAP50–95 0.929。
- 相同 212 張／7514 面板／86 熱點：官方單來源原灰階 AUROC 0.9999859、INFERNO 0.4944803；混合模型原灰階 1.0000000、INFERNO **0.9961225**。這支持外部資料增加對此合成色盤的適應；不是實際 test 改善證據，也不是等更新步數實驗。
- 推薦送官方評分：`outputs/submissions/candidates/final_official_strict40_afroz_mix_coco_raw_top746.json`。以嚴格保留集選出的混合模型權重對原始 test 推論，class-0 面板分數前 746，不含零分補位；使用 #29 EO／幾何，原因文字使用既有固定基線。
- 候選為 1392 影像、65623 物件、746 hotspot + 56 crack，官方格式檢查 exit 0。熱點偽彩色 687／灰階 59，與 #29 熱點重疊 314 僅作診斷；不得當成正確率。keys／每圖物件數／全部 points／完整 EO 一致，audit 保存 `outputs/experiments/strict40_mix_candidate_audit.json`。
- 此次優先推薦嚴格切分混合候選作新一次官方測試，而非官方單來源或先前較弱切分的混合微調；沒有官方新分數前仍不取代 #29 的最佳成績紀錄。746 仍是等數量對照，尚未證實是最佳 operating point。
- 執行檢查：三個新增 strict40 shell 腳本皆 `bash -n` 通過，兩個候選都執行官方 `make_submission.py --check` 通過。本輪未修改 Python 檔案，未 commit。完整訓練、推論及評估 log 在 `outputs/experiments/logs/`。

### 候選交付後的門檻診斷

- 保存 `outputs/experiments/strict40_mix_threshold_diagnostic.json`。只用原灰階／合成 INFERNO 保留集真實面板標註，掃描非零分數門檻；不使用 test 標籤。
- 同時最大化兩域較低 F1 的門檻為 0.600749：灰階 TP85/selected85、F1 0.99415；INFERNO TP64/selected66、F1 **0.84211**。此門檻已用同一壓力驗證集選擇，不是新的獨立測試成績。
- 推薦候選第 746 片分數 0.328954。將合成驗證最佳門檻直接套到 test 只留下 117 片，與官方歷史已確認「任意大砍偽彩色熱點會掉分」的證據衝突，不能據此將 746 改成 117。
- AUROC 表示排序能力，不表示任意 operating point 都有高 precision；高 AUROC 也不能證明 746 的選擇最佳。目前保持推薦候選內容不變，等待官方 F1_TIoU／hotspot／文字分數後再做有根據的下一次比較。東海完整資料尚未取得，亦無新增訓練。

### 2026-10-17 使用者回報官方評分：外部混合候選不採用

- 對應先前推薦 `final_official_strict40_afroz_mix_coco_raw_top746.json`；使用者回報 F1_TEXT 0.69311、F1_TIoU 0.67794、crack 0.90360、hotspot 0.24852、solar_panel 0.88171。官方提交編號未提供，不擅自編號。
- 對比 #29：F1_TIoU 0.73941 → 0.67794（−0.06147），hotspot 0.42953 → 0.24852（−0.18101）；crack 與文字未變。此次候選不採用，最佳仍為 #29。
- 此次固定幾何且同為 746 個熱點，顯示問題在熱點選擇結果，不能用總數不同或 EO 幾何變更解釋。solar_panel 分數也會因 IR 面板改標 hotspot 而改變，不能據其下降直接推論框線變了。
- 合成 INFERNO 面板 AUROC 0.9961 與灰階嚴格驗證高分仍未能預測官方表現；撤回將此模型視為 test 改善候選的推薦。此證據否定本次 Afroz 混合配方／權重／排序組合有效，不能直接否定尚未訓練的東海資料或全部外部資料方法。
- 尚無 test 逐片真值或官方評估套件，不能從單一 aggregate F1 精確拆出 TP／FP／FN，也不能直接判定是門檻、缺陷語意、場景內容或標註粒度中的哪一項造成。下一輪不能再單憑合成色盤分數決定送件。

### 外部 donor 探針明細

只取 Afroz train 中有框的 12 張（frame / image_0 命名各 6），以 Pillow 轉亮度灰階，用 #25 面板分割模型（conf 0.1）推論，未改訓練程式或使用 test 標籤。

- 保留 conf≥0.5 的幾何，僅涵蓋外部 GT 熱點中心 32／82；這是中心涵蓋率，不是分割 IoU。
- 抽查 `image_0_4796...` 的分割輸出，存在面板被分成片段及邊界不準的情形；高信心與中心落入都不足以保證能作完整面板 donor。
- 日誌 `outputs/experiments/logs/afroz_donor_geometry_probe.log`，圖與 segmentation label exports 在 `outputs/predictions/afroz_donor_geometry_probe/`。
- 不把這組自動遮罩直接加入移植來源，避免額外標註污染。這只否定此簡單灰階前處理與既有模型組合，並非否定所有外部 donor 方法；目前先完成混合微調的判讀。

### Rubel solar pv thermal images

- https://www.kaggle.com/datasets/rubelbiswash/solar-pv-thermal-images-dataset
- 已下載 `rubel_solar_thermal.zip`，約 56.8 MiB；內容是 TRSAI 的兩個增強版本，合計 1260 張圖。
- 內附 README / YAML 唯一類別是 `PV`，並非 hotspot；抽樣為帶相機 UI 的近距離偽彩色面板。
- 不可將 PV 框當作缺陷標籤混入熱點訓練，暫不採用。Kaggle 與內附 README 授權標示不同，需分開保留來源記錄。

### Solar thermal image defects（使用者指定）

- https://universe.roboflow.com/object-detection-coa6q/solar-thermal-image-defects/dataset/1 ，頁面 CC BY 4.0。專案 671 張、v1 1785 張（train1685 / valid100 / test0），訓練每例輸出3份、水平垂直翻轉及90度旋轉；1785不可當獨立場景數。
- 類別 Diode / Anomaly / Hotspot。三個公開示例已下載至 `data/external/research_20261017/solar_thermal_defects_samples/` 並目視確認為偽彩色航拍陣列，非灰階；有局部亮點、背景地面與多排面板。示例本身不含可檢查的框，尚未確認標註粒度。
- YOLOv8 匯出 API 實測仍要求 API key，完整標註未取得。列為與 CSD 一起審核的候選來源，未訓練、未證實能提升官方分數。
- 取得後先去除增強原圖重複、核對與 CSD／ThermoSolar／Afroz／東海的內容重複及三類語意；Anomaly 不直接全部合併官方 hotspot，先核對實際標註。
- 使用者已提供 `data/external/Solar thermal image defects.v1i.yolov11.zip`。初讀時檔案仍傳輸，11MiB持續增長至 91014154 bytes；待 ZIP 完整後 CRC testzip 通過才解壓至 `data/external/solar_thermal_defects_v1/`。
- 實際類別 0 Anomaly / 1 Diode / 2 Hotspot。1785張、10448行標註均為五欄 box、無缺標檔。train1685張對應162個 `.rf.` 前綴原始名稱，valid100張對應69個，交集53、全量聯集178；原切分存在已知增強來源洩漏。671頁面圖片數不能當成獨立原始場景數。
- 已產生標註拼貼 `outputs/experiments/score_vis/solar_thermal_defects_label_audit.jpg` 並目視：Hotspot 多為局部區域、Diode 狹長、Anomaly 亦有很小框；不等同競賽整片面板標註。抽樣為相似航拍陣列的多種翻轉旋轉，不保證場址多樣性。
- 與已下載 ThermoSolar 有8個原始名稱交集，並有 Drone_Solar_Sample1/2 等相同影片家族。名稱交集只作來源診斷，尚未完整像素去重。報表 `outputs/experiments/solar_thermal_defects_v1_inventory.json`、`solar_thermal_defects_thermosolar_overlap.json`。
- 建立 `data/processed/yolo/solar_thermal_defects_original_disjoint/`，valid優先保留69個名稱，每原始名稱選一個渲染，train剩109個；原始名稱交集0，但相鄰影格／同實體場景仍可跨切分。train框數 Anomaly94 / Diode1359 / Hotspot163，valid為30 / 11 / 187，類別比例顯著不同，必須分三類解讀。
- 啟動 `solar_thermal_defects_source` 三類 source-only 基線：COCO YOLO11s、30輪、640、batch16、GPU0、AdamW lr0 .001、seed0、flipud .5、close_mosaic5。保留原類別，不把 Diode／Anomaly 全轉 hotspot；本地驗證僅診斷，不宣稱新場址泛化。未改 Python 檔案、未 commit。
- 使用者後續指定僅需 hotspot：三類 run 已停止（PID1337408、exit143），建立 `solar_thermal_defects_hotspot_only`，原class2→唯一class0，其他標註移除但影像保留。train109張／61陽性／48背景／163框；valid69張／57陽性／12背景／187框。此處「背景」只指沒有所選 Hotspot 標註，不等於無任何熱異常。
- 使用者進一步要求連同官方資料及CSD混合：剛啟動的 hotspot-only source run 也已停止（PID1337967、exit143），不得宣稱已完成混合訓練。
- 已準備 `official_solar_defects_hotspot_mix`：沿用 strict40 官方保留群組，train官方834張358框＋新來源109張163框；valid官方212張86框＋新來源69張187框。輸出全class0，來源實際影像路徑train/valid交集0；外部原始名稱分離不代表實體場址分離。
- 本地檢查尚無 CSD ZIP或完整資料，僅有csd_sample.jpg；三來源混合訓練尚未啟動，等待使用者提供CSD匯出。CSD hotspot/hotspots先核對粒度才映射，diode排除。無 Python 檔案變更。
- 使用者進一步明確要求以「原本高分資料集」為基底，核對 #25 權重 args.yaml 與方法報告後確認應為 `IR_fold1_transplant_v6a`，不是官方834張strict40配方。#29是在#25幾何上目視挑選，沒有另一套#29監督訓練資料；不把#29 test判斷當訓練標籤。
- 新準備 `v6a_solar_defects_hotspot_mix_pending_csd`：v6a train2546張（官方1046＋跨圖移植1500）、1451 hotspot多邊形轉框；加入外部去重train109張163框，共2655張1614個hotspot。只保留Hotspot，全部class0；正常／其他類別標註不作正例。此版本為偵測框資料，不是完整保留v6a兩類分割任務。
- 保留的原v6a valid233張114框全出現在官方all-train中，不能作獨立驗證；另外外部valid69張187框只保證原始名稱分離。manifest與audit明確記錄233個resolved path重疊，不能用此val高分宣稱泛化。最終三來源模型尚未啟動，缺CSD完整檔案。

### 三來源 Hotspot 與 AnyThermal 對照（CSD 到位後）

- 使用者提供 `CSD.v2i.yolov11.zip`，傳輸完成後51955291 bytes、CRC通過，解壓`data/external/csd_v2`。實際v2 YAML只有class0 `hotspots`，先前網頁三類不適用此匯出。
- CSD580張／1228框，依`.rf.`前綴只有205原始名稱；與Solar原始名稱交集0，不等於已完成內容去重。按DJI檔號<100保留41張141框，其餘164張305框訓練，以區段取代逐張隨機切分，仍不證明實體場址獨立。標註拼貼`outputs/experiments/score_vis/csd_v2_label_audit.jpg`已目視，混有局部亮點與狹長熱區。
- 最終資料`data/processed/yolo/v6a_solar_csd_hotspot_mix`：train v6a2546張1451框＋Solar109張163框＋CSD164張305框＝2819張1919框，唯一class0 hotspot。v6a原valid233張與官方train重疊，不用來選權重；`val_external.txt`只包含Solar69張187框＋CSD41張141框，共110張328框。
- GPU0：`v6a_solar_csd_hotspot_yolo_ram_b32`，COCO YOLO11s detector、40輪、640、batch32、RAM cache、AdamW lr0 .001、seed0、scale .65、flipud .5、close_mosaic10。初始batch8/cacheFalse run在第一輪完成前停止，依使用者記憶體充足偏好調整；不是resume既有三類run。
- GPU1：新增`scripts/pipeline/train_anythermal_detector.py`。本地AnyThermal DINOv2 ViT-B/14骨幹，前10層凍結、末2層與layernorm微調，768→256 neck＋Faster R-CNN偵測頭；單一Hotspot，CLIP mean/std，輸入pad至14倍數，短邊448／長邊上限640。所有訓練框均來自上述三來源，不使用test判斷，不用DANN。
- AnyThermal encoder lr1e-5、heads lr1e-4、AdamW、15輪，RAM快取縮放影像，來源分開AP50並以兩外部來源macro AP50選權重。batch2實際反向顯存約1.6GiB，因此在第一輪完成前改為batch8，正式run為`anythermal_v6a_solar_csd_hotspot_b8`。與YOLO是實用架構對照，骨幹、head、解析度與輪數均不同，不能將全部差異作AnyThermal預訓練的單因素因果證據。
- AnyThermal初版兩步GPU前向／反向 smoke通過，loss有限；AP完美／高分誤報／空預測及一真值不能重複匹配的fixtures通過。新程式pylint使用`--max-line-length=80 --ignored-modules=torch,torchvision,transformers`（第三方動態成員不由pylint推導）10/10。最初mypy回報torchvision無stubs及Pillow ImageFile變數重用型別不符，後者已修正；`mypy --ignore-missing-imports scripts/pipeline/train_anythermal_detector.py`通過，torchvision API型別仍不由mypy驗證。原無ignored-modules的pylint在第三方推導耗時過長而終止，未使用程式內disable。
- YOLO後續`scripts/tools/finish_three_source_yolo.sh`已啟動等待訓練PID，要求40輪完成後才推論696張test，映射回#29固定IR框線、選class0最多746片非零分數，保留EO／文字，執行官方格式檢查。746是等數量對照，並非已驗證最佳門檻。shell通過`bash -n`。AnyThermal候選推論仍需接續實作，不宣稱已產出結果。
- 正式batch8 AnyThermal已實際訓練：step0 loss1.38134、step100 .09741、step200 .08972、step300 .04744，顯存約2.9GiB，沒有OOM；loss下降不是泛化證據。使用者授權兩卡並行，GPU0 YOLO batch32顯存約10GiB，GPU1 AnyThermal batch8；主機仍約42GiB MemAvailable，兩個PID均有memory watchdog（4GiB門檻）。未commit。
- 最終格式調整後再次執行pylint10/10、mypy（同上ignore-missing-imports）通過。AnyThermal第一輪完成：Solar外部AP50 .0001973、CSD .0018435、macro .0010204、train loss .0986559；已進入第二輪。新偵測頭早期驗證很低，不因loss下降宣稱有效，後續依完整曲線與實際官方結果判讀。

### 提交物件重複問題（使用者抽查 test_309 後修正）

- 使用者指出標示15片但肉眼僅9片。實際舊候選test_309含15筆hotspot物件：2組完全相同座標，其餘有幾乎重合的多邊形；IoU≥.9去重後為9個位置。先前將JSON物件筆數當作獨立面板數不正確。
- 原因：#25/#29幾何中既有重複面板物件，`map_external_boxes.py`會對每個包含偵測中心的物件計分；`external_score_candidate.py`只在同一物件上合併局部偵測，沒有跨重複物件合併。這不否定「小熱點→整片面板」的映射，但同一面板可能被重複提交。
- 新增`deduplicate_hotspots.py`，只對IR hotspot做IoU≥.9抑制，不依局部框大小刪除、不補入低分面板、不改EO及正常面板；存活多邊形座標及原因文字原樣保留。退化多邊形保留，無效面只修復IoU計算副本，不改提交座標。
- 新檔`final_official_v6a_solar_csd_hotspot_yolo_ram_b32_dedup.json`：746筆hotspot→562筆，test_309 15→9；官方格式exit0，1392影像65439物件（562 hotspot＋56 crack）。原746筆候選保留作紀錄，改用去重版；尚無官方分數證明去重提升。
- 回歸檢查通過：test_309為9、相鄰不同面板不被合併、EO及非hotspot物件未改、每個保留物件均完整存在原候選中。pylint `--max-line-length=80` 10/10，mypy `--ignore-missing-imports`通過（Shapely缺stubs）；shell `bash -n`通過，後續產檔已接去重步驟。
- 重新製作`outputs/experiments/score_vis/three_source_yolo_test/test_309_comparison_dedup.jpg`，右圖標示9個面板編號。歷史746等數量比較指JSON物件筆數，不能再當作獨立物理面板數；先前Afroz官方結果保持紀錄，不能僅憑此推論退步全部來自重複。

### 其他已核對來源

- https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images ：約 19.1 GB、22810 張影像、Apache-2.0；公開檔案為三個原始 ZIP，資料卡沒有對應缺陷標註。尚未下載整套，避免把大量未標註航次誤當可直接監督訓練資料。
- Kaggle multimodal-infrared-solar-pv-fault-dataset 明確表示衍生自 InfraredSolarModules；它是同資料的新表徵，不是額外獨立場址，暫不重複下載。

### 2026-10-18 新外部來源查核

- sUAS Infrared Image Dataset for Photovoltaic Module Fault Classification:
  https://zenodo.org/records/20860870 。原發布者單片面板8-bit灰階裁切，
  Cell249、Multi-Cell96、其他電氣故障495、Normal2835，共3675張。
  API授權CC BY4.0，ZIP3980731bytes已下載至data/external/suas_pv_faults/，
  MD5 9f8a4dc88a5e1474cdd30697079286bf一致，CRC通過、資料夾數量核對一致。
  尚未訓練、未完成內容去重或尺寸檢查。適合AnyThermal面板分類，
  不含整景定位框，且不能直接把全部電氣故障當官方hotspot。
- PV_Thermal_Defects_Dataset: https://zenodo.org/records/14644158 ，
  作者repo稱超過23000張，Zenodo顯示五來源合輯、ZIP1.4GB。
  目前未下載，標註格式、影像來源重複、授權仍需核對；不能當23000張獨立新增資料。
- Thermal PV Panel Detection Dataset: https://zenodo.org/records/16420123 ，
  可下載ZIP15.2MB；表格353張26678面板，文字351張，發布者數字有不一致。
  是面板定位候選，不宣稱已確認有hotspot類別；尚未下載或訓練。
- Mendeley https://data.mendeley.com/datasets/zn4gr8vyx3/1 ：
  Dhaka屋頂熱像融合與可見光影像，CC BY4.0；頁面未明示標註格式與數量，
  先保留待查，不當已可用定位資料。

- sUAS進一步audit：3675張解碼灰階影像SHA256唯一3675，無完全重複／跨類
  完全重複；常見尺寸36×60、35×60等，不是高解析度整景。
  來源為同一正射影像，無獨立場址資訊，不能隨機切分後宣稱跨場址泛化。
  保存data/external/suas_pv_faults/audit.json，尚未納入任何訓練。

### 2026-10-18 重新搜尋外部真實資料（使用者提出）

- 新增候選 MHHS： https://github.com/zss313/MHHS-Dataset 。作者稱約9148張
  640×512熱影像，涵蓋28/35/47/60m四高度，含正常與缺陷圖，LabelImg標註。
  頁面部分高度張數敘述與表格不一致，未取得原始檔，數量不能作已審核事實。
  取得需手簽申請、機構email寄作者；本次未寄信、未下載、未訓練。
  優先價值是拍攝尺度與真實熱點標註，尚無與test的實際特徵距離證據。
- 重新核對 Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images：
  https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images 。
  原作者說明為印度DJI太陽能場熱影像，附溫度解析與hotspot分析程式連結。
  完整人工hotspot標註仍未確認。其Hlimaaa副本明示由此複製，不能算新增來源。
  適合先取真實樣本、去重、以AnyThermal檢查與test分布接近度，再人工標註
  小批量；不將自動hotspot分析輸出直接當人工GT。
- PV_Thermal_Defects_Dataset（Zenodo14644158）仍為1.4GB、五來源合輯，
  不能當作全新場址，需先與Solar/CSD/既有外部圖去重及核對標註。
- sUAS3675張已下載且完成基本audit，尚未訓練；單片低解析裁切及同一正射
  場景限制仍在。希臘Zenodo16420123表格353/文字351，面板定位標註不代表
  已確認hotspot標註。Dhaka新資料文章說5000張來自50張原圖、兩個場址，
  不當成5000獨立場景；先前Mendeley來源仍需原始檔審核。
- 本次僅線上來源查核及文件更新，未新增訓練、未下載大型ZIP、未修改Python。
  決策方向：先找真實新場景，以AnyThermal選訓練資料，再做保留標註的擴增；
  embedding相似度不是分類標籤或泛化保證，推論仍保留已驗分0.74356基準。
