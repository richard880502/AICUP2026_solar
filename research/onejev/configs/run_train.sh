#!/usr/bin/env bash
cd /tmp2/richard/models/OneJev
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /tmp2/richard/venv_onejev_train/bin/python -u -m train.sft --config /tmp2/richard/models/g16_9b_lora.yaml \
  --eval heldout=/tmp2/richard/models/onejev_train_g16/eval_heldout.jsonl
