#!/bin/bash
# INJECTION sensitivity runs: 3 subject-eyes in parallel (<= 3 processes), each checkpointed per config (skip if done).
cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis; PY=../.venv/Scripts/python.exe; I="/d/Komisaruk_Lab/Iris Study/INJECTION"
for s in BN_070622_LEFT KC_070222_RIGHT LU_070622_RIGHT; do
  $PY eyemodel/injection/inj_run.py "$I/specs/sens_$s.json" > "$I/logs/sens_$s.log" 2>&1 &
done
wait; echo "SENS DONE $(date)" >> "$I/logs/sens_done.txt"
