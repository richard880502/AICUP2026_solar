#!/usr/bin/env bash
M=/tmp2/richard/models
P=/tmp2/richard/pv_defect
T=$P/outputs/experiments/onejev_test_20261102
kill $(pgrep -f "[f]lide serve") 2>/dev/null
sleep 8
cd $M/OneJev
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $M/../venv_onejev_train/bin/python -u -m train.sft --config $M/all_inc.yaml > $M/train_all_inc.log 2>&1
cp $M/OneJev1.6-9B/decision_config.json $M/runs/g_all_inc_9b_lora/merged/decision_config.json
sed 's#runs/g16_9b_lora/merged#runs/g_all_inc_9b_lora/merged#; s#onejev-9b-ft-g16b#onejev-9b-ft-allinc#' $M/serve_ft.sh > $M/serve_all_inc.sh
nohup setsid bash $M/serve_all_inc.sh > $M/onejev_serve_all_inc.log 2>&1 < /dev/null &
until curl -s -m 3 -o /dev/null http://127.0.0.1:8777/docs; do sleep 5; done
grep "flide.engine INFO loaded" $M/onejev_serve_all_inc.log > $T/serve_all_inc_loaded.txt
cd $P
PYTHONPATH=. .venv/bin/python $M/onejev_score.py test --output outputs/experiments/onejev_test_20261102 --tag _ft_all_inc --criteria --workers 4 > $T/score_test_ft_all_inc.log 2>&1
echo finished > $T/all_inc_finished.flag
