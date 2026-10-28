# 近期高分版本保存清單（2026-10-18）

| 版本 | F1_TIoU | hotspot | 狀態 |
|---|---:|---:|---|
| Claude judged s2，同類去重 | 0.74779 | 0.44627 | 已驗分，整體最佳 |
| AnyThermal local448＋9特徵面板判斷 | 0.74356 | 0.43993 | 使用者回報，純模型基線 |
| YOLO v6a＋Solar＋CSD，全框映射 | 0.72189 | 0.38140 | 使用者回報 |

AnyThermal 分數依對話對應候選檔名；使用者未提供提交編號。
新版影像／鄰居特徵及112像素面板裁切實驗均未取得官方分數。
使用者認為新版抽樣漏掉可見熱點，故保留0.74356純模型基線，
不因來源驗證分數提高就採用新版篩選器。

## Git 內保存內容

- 偵測器訓練、推論、面板判斷與映射／去重程式。
- AnyThermal、影像特徵與裁切實驗報告，包含未成功的對照。
- `outputs/experiments/submissions.json` 的官方成績紀錄。
- `outputs/experiments/reproducibility_20261018/` 的原始訓練參數、
  local448逐輪指標與本機重要產物SHA-256。
- 精選彙總評估與候選完整性檢查；不包含逐面板預測或競賽圖片。

## 本機產物

專案現有 `.gitignore` 排除權重、提交檔、特徵快取與競賽影像。
本次保留此規則；以下檔案不在Git內，不能僅靠clone還原完整模型。
相對路徑以專案根目錄為準，雜湊見
`outputs/experiments/reproducibility_20261018/local_artifacts.sha256`。

- 純模型偵測器：
  `outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt`
- 純模型判斷層：
  `outputs/experiments/anythermal_panel_judge_local448/judge.joblib`
- YOLO權重：
  `outputs/checkpoints/v6a_solar_csd_hotspot_yolo_ram_b32/weights/best.pt`
- 三份已驗分提交：雜湊清單中對應的三個JSON路徑。

原始AnyThermal encoder及外部資料也不在Git內。
純模型重現命令與資料配置見
`docs/ANYTHERMAL_IMPROVEMENT_20261018.md`。
該文件早期段落是驗分前紀錄，以文末「主候選官方回報」為最新狀態。

## 本機檢查

待提交Python共13檔，使用下列選項檢查：

```bash
PYTHONPATH="$PWD" .venv/bin/pylint --max-line-length=80 \
  --ignored-modules=torch,torchvision,transformers <Python檔案>
.venv/bin/mypy --ignore-missing-imports <Python檔案>
git diff --cached --check
```

前兩項選項與既有實驗檢查一致：pylint不解析上述第三方動態API，
mypy容許缺少第三方stubs；不代表完整驗證第三方型別。
未修改模型程式邏輯，未重新訓練。

初次17檔合併pylint檢查發現4組跨檔重複程式碼（R0801），
mypy則17檔通過。這次聚焦已驗分高分流程，不納入四個未驗分的
影像／裁切實驗腳本；實驗報告仍保存，腳本保留於本機。
最終13檔由pre-commit重新檢查，未關閉重複程式碼警示。

本機沒有Redmine infra原文或可用Redmine連線。告知此限制後，
使用者指示「直接推吧」，本次採用 `.githooks/pre-commit` 的
pylint＋mypy替代設定，並以 `git config core.hooksPath .githooks` 啟用。
此為本次替代方案，不宣稱已核對Redmine原文的所有安裝要求。
