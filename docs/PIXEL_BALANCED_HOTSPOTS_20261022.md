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

## 完成結果：原尺寸增益未延伸到小尺度

三個unit皆終止成功。15輪編碼器hash均不變，完整同步後last.pt SHA為
`4fdfa5fd111fa33e4be2d291170ca4b443f18ee964e8c65dea420e2502d21ab7`。
原九特徵分類器OOF F1=.69630、門檻=.9785077108548457。

| 歷史212張，同一固定分類器門檻 | 原多尺度 | 小點擴增 |
|---|---:|---:|
| 原尺寸灰階F1 | .66667 | .75897 |
| 半尺寸灰階F1 | .09150 | .03008 |
| 原尺寸INFERNO F1 | .71366 | .81865 |
| 半尺寸INFERNO F1 | .11940 | .06838 |
| 原尺寸灰階AP | .74430 | .72895 |

原尺寸F1提升包含較少預測：154片（80TP/74FP）變成109片（74TP/35FP）。
以同109片比較的純診斷：原多尺度F1=.73846，新版=.75897，僅多2片TP；
沒有以此同數量分析設定部署門檻。真實資料的縮小泛化仍不足，未升為首選。

新小點校準，原尺寸灰階局部熱區IoU>=.5且conf>=.1：

| 輸入熱區長邊 | 幾何數 | 原多尺度命中 | 小點擴增命中 |
|---|---:|---:|---:|
| 3–5px | 16 | 0 | 0 |
| 6–8px | 16 | 0 | 1 |
| 9–16px | 16 | 4 | 6 |

半尺寸48點兩模型均0合格命中。不能因9–16px增加就宣稱極小熱區解決。
原尺寸正常灰階48圖的局部conf>=.1框數從231降到181；完整面板正常圖
誤報從11/48降至5/48，但新增小點校準完整面板F1只從.25490到.31088。
同圖亮點附近的合格局部點兩者都只有2/24，仍是弱項。

IoU對小框很嚴格，另查<=8px的32點：conf>=.01框中心落入真熱區為原模型
15/32、新版16/32，conf>=.1則都是5片。新版不是完全沒有反應，但多數信心弱，
且嚴格定位不足；不能全歸咎分類器。私有`pixel_size_diagnostic.json`與
`small_point_center_diagnostic.json`保留完整分組數字和口徑。

模型選出866片test hotspot。255只選67、262只選80；114/130/137/155仍未
選到。保留既有完整面板多邊形／.9去重，432的67/68/69近重複沒有順便改。
研究候選通過1392張官方格式，文字尚為placeholder，不提供直接上傳。

十張實際紅框比較：
`http://192.168.1.77:8765/pixel_balanced_compare/index.html`。
這輪否定「只補小點合成就能解決灰階縮小熱點」。後續優先驗證固定面板
尺度的裁切，或提升局部特徵解析度；需要兼顧小點召回與正常亮點誤報。

## 固定權重的解析度診斷

為區分資料量與輸入解析度問題，另在78 GPU0啟動
`pv-pixel-infer896-20261023.service`：相同last.pt、不更新任何參數，僅將
推論resize設為896/1280，在相同384張新尺寸校準圖與三種內容尺度抽框。
輸出為`pixel_scale_calibration/infer896/`。參考尺寸組仍指448/640下的原定
分組，不能把組名誤當成實際896輸入下的物體尺寸。

`evaluate_position_scales` 支援明確的`--min-size`、`--max-size`，將override
記入configuration。沒有override時保留原checkpoint幾何；預設、有效與
非法範圍的檢查皆通過，pylint 10/10、mypy通過。這份只作局部框診斷，
不能直接套原448分類器並宣告正式面板效果。

```bash
python -m scripts.analysis.evaluate_position_scales \
  --weights outputs/experiments/position_hotspots_20261023/pixel_balanced/detector/last.pt \
  --device cuda:0 --min-size 896 --max-size 1280 \
  --protocol outputs/experiments/position_hotspots_20261023/pixel_balanced/remote_pixel_calibration_protocol.json \
  --output outputs/experiments/position_hotspots_20261023/pixel_balanced/pixel_scale_calibration/infer896
```

此unit也已完成成功，兩份configuration的權重SHA完全相同。原尺寸灰階
三組各16點，定位命中由0/1/6變成1/4/9；<=8px合計1/32→5/32。
半尺寸48點由0→5，其中原定3–5px組仍0。這支持解析度會影響定位，但收益
有限。原尺寸正常圖的conf>=.1局部框181→143，半尺寸卻203→334，不能
直接把全圖解析度升高當成完整解法。

`inference_resolution_comparison.json`保存相同來源、各尺寸組、內容尺度及
正常圖框數。下一個優先驗證是固定面板尺度的局部判斷／裁切，以增加小
熱區在encoder輸入中的像素占比，同時使用正常亮點負例控制誤報；目前只
得到選擇實驗方向的證據，尚未證明此方法會提高官方成績。
