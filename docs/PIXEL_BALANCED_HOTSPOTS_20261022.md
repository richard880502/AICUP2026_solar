# 小點尺寸與形狀擴增

官方最高hotspot仍為.46318。本實驗針對小點與正常亮點混淆，未使用test
影像、人工test框或官方test答案產圖。

## 動機與介入

原多尺度訓練的48個點狀合成幾何，在原尺寸448/640偵測輸入下，僅4個
可見熱區框長邊<=8px。本方案保留相同來源背景、面板、中心位置、灰階與
INFERNO配對，改為三個可見熱區框尺寸組：3–5、6–8、9–16px，各16個幾何，
每組8個grid位置、8個既有亮點附近位置。<=8px樣本增為32/48。

也將點形從canonical面板座標的橢圓Gaussian改成來源影像座標的圓形
Gaussian，並以原canonical pattern的peak強度正規化。因此這是尺寸與形狀
聯合介入，不能單獨歸因於尺寸。新的精確scope寫在實驗plan.json；最初凍結
protocol的only-size簡稱不完整，應以本節與plan描述為準。

不畫指定大小的假標籤：每次render後，實際新增亮度>=max(2,20%peak)的
像素構成遮罩，取tight bbox；透過有限次bisection找出尺寸組內的可見熱區。
保留面板內clipping，不裁切或放大整張背景。極小Gaussian先除以自身peak再
乘強度，避免float32極小值導致正規化溢位。

384張合成fit影像中，只替換96張點狀灰階／彩色圖；其餘288張（含96張原
正常對照、96條狀／方塊與96整片）完全保留原record與像素，384真實外部
訓練圖、train順序與原valid清單也逐一確認完全相同。總訓練仍768視圖。
相同48個點背景的正常對照保留，既有正常亮點不自動標為異常。

## 檢查與資料

fit、calibration各384張，校準來源仍為原來8個排除的場景群。兩邊各48個
灰階點的mask-derived標籤，實際通過安裝版torchvision的
GeneralizedRCNNTransform(448,640)，確認目標尺寸與記錄相同（誤差<.0001）。
灰階與彩色尺寸組／位置的數量各通過檢查。全部實際影像為640×512；程式
拒絕超過loader640px上限的canvas，避免忽略thumbnail造成尺寸錯算。

資料位置：

- `data/processed/yolo/pixel_balanced_hotspots_20261023/`
- `data/processed/yolo/pixel_balanced_hotspots_calibration_20261023/`
- 私人產出：`outputs/experiments/position_hotspots_20261023/pixel_balanced/`

原始產圖版本快照保存為私人`generator_snapshot.py`，與pre-run bundle
source hash一致；後續公開程式僅補充形狀介入的metadata／說明。重現影像的
運算相同。初次float32失敗的未完成產圖目錄移至`*_failed_float32`，未作
訓練，亦沒有覆寫既有高分資料。

## 訓練與自動檢查

`run_pixel_balanced_hotspots_20261023.sh` 使用78的實體GPU0，凍結編碼器，
從官方高分手工局部偵測器相同parent重新初始化，15輪、batch8、seed20261022、
learning-rate-scale.25、內容尺度1/.75/.5、輸入448/640，與既有multiscale
對照相同。每輪96updates，固定取last，不以新增校準難例選epoch。

smoke通過：編碼器hash不變、neck更新，peak allocated顯存1148283392bytes。
遠端的所有train/valid實體檔案、manifest、父權重與主要腳本逐一SHA通過。

依序銜接三個背景unit：

1. 遠端`pv-pixel-balanced-hotspots-20261023.service`：smoke、訓練、原始834張
   scene-group5OOF九特徵分類器、212張歷史開發驗證與696張IR候選。
2. 遠端`pv-pixel-balanced-diagnostics-20261023.service`：先確認指定訓練unit
   終止且成功，再比較原尺寸／半尺寸×灰階／INFERNO，原校準尺度，以及新
   小點校準。既有multiscale也跑同一新校準，不能只看新模型自己的成績。
3. 本機`pv-pixel-balanced-sync-20261023.service`：等指定診斷unit成功，同步
   所有產出，驗證last.pt遠近SHA相同，將兩組校準的局部框轉為完整面板
   評估；分類器fold排除校準來源場景。

判讀同時看正確局部IoU命中、正常圖誤報、完整面板決策，以及既有真實資料
AP/F1。合成小點召回上升本身不足以升級，也不改test門檻或預測數。
與當前最佳的VLM文字處理分開；自動生成的是研究候選，原因文字尚未重跑。

## 重現

```bash
python -m scripts.pipeline.prepare_pixel_balanced_hotspots \
  --protocol data/processed/yolo/position_hotspots_20261023/protocol.json \
  --partition fit \
  --output data/processed/yolo/pixel_balanced_hotspots_20261023
python -m scripts.pipeline.prepare_pixel_balanced_hotspots \
  --protocol data/processed/yolo/position_hotspots_calibration_20261023/protocol.json \
  --partition calibration \
  --output data/processed/yolo/pixel_balanced_hotspots_calibration_20261023
```

output必須不存在。遠端傳送dataset時解參照symlink，保持原PNG/JPG bytes，
不重壓縮；新校準protocol僅改實體路徑，保留identity與像素SHA，每次推論前
驗證像素。`pylint` 10/10、`mypy`與三份Bash腳本語法檢查通過。
