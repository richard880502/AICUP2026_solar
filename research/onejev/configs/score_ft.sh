#!/usr/bin/env bash
cd /tmp2/richard/pv_defect
export PYTHONPATH=.
until curl -s -m 3 -o /dev/null http://127.0.0.1:8777/docs; do sleep 5; done
A=outputs/experiments/onejev_ab_20261102
.venv/bin/python /tmp2/richard/models/onejev_score.py score --output $A --mode tile --all --group 16 --tag _ft_g16 --criteria --workers 4 > $A/score_ft_g16.log 2>&1
echo finished > $A/ft_g16_finished.flag
