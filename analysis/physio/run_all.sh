#!/bin/sh
# Full PHYSIO pipeline (<= 3 processes). Run from Git Bash.
. "/d/Komisaruk_Lab/Iris Study/TOOLS/_cache/env.sh"
PY="/d/Komisaruk_Lab/Iris Study/TOOLS/adi/venv/Scripts/python.exe"; C=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/physio
cd "/d/Komisaruk_Lab/Iris Study/PHYSIO"; mkdir -p logs
"$PY" -I $C/p01_inventory.py "D:/Komisaruk_Lab/Iris Study/PHYSIO" > logs/p01.txt 2>&1
echo CL_06012022 BN_071622 DB_070922 ON_071622_noeyes WT_05182022 BN_070622 LU_070622 ML_070222 KC_070222 NS_071322 | tr ' ' '\n' | xargs -P 3 -I{} sh -c "\"$PY\" -I $C/p02_beats.py {} > logs/p02_{}.txt 2>&1"
"$PY" -I $C/p03_trials.py > logs/p03.txt 2>&1
"$PY" -I $C/p06_shape.py gradient > logs/p06g.txt 2>&1; "$PY" -I $C/p06_shape.py intensity > logs/p06i.txt 2>&1
for M in "" "--rest-only"; do
  echo BN_070622 BN_071622 CL_06012022 DB_070922 KC_070222 LU_070622 ML_070222 NS_071322 WT_05182022 | tr ' ' '\n' | xargs -P 3 -I{} sh -c "\"$PY\" -I $C/p05_coherence.py {} $M > logs/p05${M}_{}.txt 2>&1"
done
"$PY" -I $C/p04_stats.py > logs/p04.txt 2>&1
"$PY" -I $C/p07_overview.py > logs/p07.txt 2>&1
