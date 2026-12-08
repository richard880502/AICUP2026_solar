# 保留流程匯入、但當初沒進 Git 的腳本

比賽結束整理時補入。這幾支是探索用寫法，過不了 repo 的 pylint／mypy 檢查，
照慣例存成 `.py.txt`。使用時複製回同樣的相對路徑並去掉 `.txt`：

- `scripts/text/text_candidate.py`、`scripts/text/fewshot_eval.py`：成因文字選句
  （`scripts/tools/run_shared_ablation_vlm.sh` 與 `research/onejev/configs/*.sh` 呼叫）。
- `scripts/analysis/lb_panel_table.py`：產生面板單元表 `units.json`。

w77 的專案資料夾裡原路徑已有可直接執行的副本。
