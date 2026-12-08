#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
exec /tmp2/richard/venv_onejev/bin/flide serve --model /tmp2/richard/models/runs/g16_9b_lora/merged \
  --host 127.0.0.1 --port 8777 --session-cache-gb 0.2 --no-cuda-graphs --max-request-tokens 4096 --name onejev-9b-ft-g16b
