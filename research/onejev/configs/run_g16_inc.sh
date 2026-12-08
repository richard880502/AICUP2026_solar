#!/usr/bin/env bash
M=/tmp2/richard/models
P=/tmp2/richard/pv_defect
A=$P/outputs/experiments/onejev_ab_20261102
cd $M/OneJev
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $M/../venv_onejev_train/bin/python -u -m train.sft --config $M/g16_inc.yaml \
  --eval heldout=$M/onejev_train_g16/eval_heldout.jsonl > $M/train_g16_inc.log 2>&1
cp $M/OneJev1.6-9B/decision_config.json $M/runs/g16_inc_9b_lora/merged/decision_config.json
sed 's#runs/g16_9b_lora/merged#runs/g16_inc_9b_lora/merged#; s#onejev-9b-ft-g16b#onejev-9b-ft-g16inc#' $M/serve_ft.sh > $M/serve_g16_inc.sh
nohup setsid bash $M/serve_g16_inc.sh > $M/onejev_serve_g16_inc.log 2>&1 < /dev/null &
until curl -s -m 3 -o /dev/null http://127.0.0.1:8777/docs; do sleep 5; done
grep "flide.engine INFO loaded" $M/onejev_serve_g16_inc.log > $A/g16_inc_loaded.txt
cd $P
PYTHONPATH=. .venv/bin/python $M/onejev_score.py score --output outputs/experiments/onejev_ab_20261102 --mode tile --all --group 16 --tag _ft_g16_inc --criteria --workers 4 > $A/score_ft_g16_inc.log 2>&1
PYTHONPATH=. .venv/bin/python $M/onejev_eval_g16.py --finetuned $A/scores_tile_all_ft_g16_inc.jsonl > $A/eval_ft_g16_inc.txt 2>&1
echo finished > $A/ft_g16_inc_finished.flag
