#!/bin/bash
# job pool: <= 3 of MY processes at once, counting the still-running sens runs (PIDs 34120 BN, 21236 KC, 41468 LU).
# jobs: operator checks + crops first, then the 17 effect specs; then the sens analysis/report once BN sens is done.
source "/d/Komisaruk_Lab/Iris Study/INJECTION/env_d.sh"
cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis; PY=../.venv/Scripts/python.exe; I="/d/Komisaruk_Lab/Iris Study/INJECTION"; J=eyemodel/injection
mkdir -p "$I/operator" "$I/pictures"
alive() { n=0; for p in 34120 21236 41468; do tasklist //FI "PID eq $p" //NH 2>/dev/null | grep -q python && n=$((n+1)); done; echo $n; }
slot() { while true; do mine=$(jobs -rp | wc -l); [ $(( mine + $(alive) )) -lt 3 ] && return; sleep 10; done; }
JOBS=()
for s in "BN_070622 LEFT" "KC_070222 RIGHT" "LU_070622 RIGHT"; do set -- $s
  JOBS+=("$PY $J/inj_check_operator.py $1 $2 '$I/operator' > '$I/logs/operator_$1_$2.log' 2>&1")
  JOBS+=("$PY $J/inj_crops.py $1 $2 '$I/pictures/CROPS_$1_$2.png' > '$I/logs/crops_$1_$2.log' 2>&1"); done
for f in "$I"/specs/effect_*.json; do b=$(basename "$f" .json); JOBS+=("$PY $J/inj_run.py '$f' > '$I/logs/$b.log' 2>&1"); done
for j in "${JOBS[@]}"; do slot; eval "$j" & sleep 2; done
wait; echo "EFFECT DONE $(date)" >> "$I/logs/effect_done.txt"
while [ $(alive) -gt 0 ]; do sleep 20; done
$PY $J/inj_sens_analyze.py > "$I/logs/sens_analyze.log" 2>&1; python $J/inj_sens_report.py > "$I/logs/sens_report.log" 2>&1
$PY $J/inj_effect_analyze.py > "$I/logs/effect_analyze.log" 2>&1; echo "ALL DONE $(date)" >> "$I/logs/all_done.txt"
