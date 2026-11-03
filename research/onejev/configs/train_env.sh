#!/usr/bin/env bash
set -e
cd /tmp2/richard/models
[ -d OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git OneJev
PY=/tmp2/richard/pv_defect/.venv/bin/python
rm -rf /tmp2/richard/venv_onejev_train
$PY -m venv /tmp2/richard/venv_onejev_train
/tmp2/richard/venv_onejev_train/bin/python -m pip install -q --upgrade pip
cd OneJev
/tmp2/richard/venv_onejev_train/bin/python -m pip install -e ".[train]" torchvision
echo TRAIN_ENV_DONE
