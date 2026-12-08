#!/usr/bin/env bash
M=/tmp2/richard/models
P=/tmp2/richard/pv_defect
A=$P/outputs/experiments/onejev_ab_20261102
REST="0 1 2 3 4 6 7 9 10 11 18 19 22 24 25 26 27 28 29 30 31 32 33 34 36 37 39 40 41 42 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59"
cd $P; export PYTHONPATH=.
build() {  # name groups...
  name=$1; shift
  .venv/bin/python $M/build_onejev_train.py --holdout-groups "$@" --output $M/onejev_train_$name > $M/build_$name.log 2>&1 \
  && .venv/bin/python $M/build_onejev_incremental.py --dataset $M/onejev_train_$name --holdout-groups "$@" >> $M/build_$name.log 2>&1
}
build foldB 14 & PB=$!
build foldC $REST & PC=$!
run_fold() {  # name groups-string build-pid
  name=$1; groups=$2; pid=$3
  wait $pid
  sed "s#onejev_train_g16#onejev_train_$name#g; s#g16_inc_9b_lora#${name}_inc_9b_lora#" $M/g16_inc.yaml > $M/${name}_inc.yaml
  kill $(pgrep -f "[f]lide serve") 2>/dev/null; sleep 8
  cd $M/OneJev
  CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $M/../venv_onejev_train/bin/python -u -m train.sft --config $M/${name}_inc.yaml \
    --eval heldout=$M/onejev_train_$name/eval_heldout.jsonl > $M/train_${name}_inc.log 2>&1
  cp $M/OneJev1.6-9B/decision_config.json $M/runs/${name}_inc_9b_lora/merged/decision_config.json
  sed "s#runs/g16_9b_lora/merged#runs/${name}_inc_9b_lora/merged#; s#onejev-9b-ft-g16b#onejev-9b-ft-$name#" $M/serve_ft.sh > $M/serve_$name.sh
  nohup setsid bash $M/serve_$name.sh > $M/onejev_serve_$name.log 2>&1 < /dev/null &
  until curl -s -m 3 -o /dev/null http://127.0.0.1:8777/docs; do sleep 5; done
  grep "flide.engine INFO loaded" $M/onejev_serve_$name.log > $A/${name}_loaded.txt
  cd $P
  .venv/bin/python $M/onejev_score.py score --output $A --mode tile --all --groups $groups --tag _ft_$name --criteria --workers 4 > $A/score_ft_$name.log 2>&1
  kill $(pgrep -f "[f]lide serve") 2>/dev/null; sleep 8
  echo done > $A/${name}_done.flag
}
run_fold foldB 14 $PB
run_fold foldC "$REST" $PC
echo finished > $A/foldsBC_finished.flag
