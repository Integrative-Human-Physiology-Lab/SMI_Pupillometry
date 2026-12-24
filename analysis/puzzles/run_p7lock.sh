#!/bin/bash
# puzzle 7 lock statistics, one process, in priority order
export CUDA_VISIBLE_DEVICES=-1   # GPU hidden (TOOLS/GPU_UNITY_WINDOW rule); this job is CPU-only
cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/puzzles; PY="/d/Komisaruk_Lab/Iris Study/TOOLS/adi/venv/Scripts/python.exe"; L="/d/Komisaruk_Lab/Iris Study/PUZZLES/logs"
run() { echo "$(date +%T) start $*" >> "$L/p7lock.log"; env "$@" > "$L/p7lock_$(echo $* | md5sum | cut -c1-8).log" 2>&1; echo "$(date +%T) done $*" >> "$L/p7lock.log"; }
run NS=2000 GAZE=none "$PY" -I -W ignore pz07_lock.py LEFT gradient
run NS=2000 GAZE=pccr "$PY" -I -W ignore pz07_lock.py LEFT gradient
run NS=2000 GAZE=pccr_gaze "$PY" -I -W ignore pz07_lock.py LEFT gradient
run NS=2000 GAZE=p09g "$PY" -I -W ignore pz07_lock.py LEFT gradient
run NS=2000 GAZE=p09  "$PY" -I -W ignore pz07_lock.py LEFT intensity
run NS=2000 GAZE=pccr "$PY" -I -W ignore pz07_lock.py LEFT intensity
run NS=2000 GAZE=p09  "$PY" -I -W ignore pz07_lock.py RIGHT gradient
run NS=2000 GAZE=pccr "$PY" -I -W ignore pz07_lock.py RIGHT gradient
run NS=2000 GAZE=none "$PY" -I -W ignore pz07_lock.py RIGHT gradient
for s in 47 -53 83 -97 131 -149; do run NS=1000 GAZE=p09 "$PY" -I -W ignore pz07_lock.py LEFT gradient breathing $s; done
run NS=2000 GAZE=p09  "$PY" -I -W ignore pz07_lock.py LEFT gradient breathing_refHR
echo alldone >> "$L/p7lock.log"
