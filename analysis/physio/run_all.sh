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
# ---- breathing (PRESPEC_BREATHING.md)
echo BN_070622 BN_071622 CL_06012022 DB_070922 KC_070222 LU_070622 ML_070222 NS_071322 WT_05182022 | tr ' ' '\n' | xargs -P 3 -I{} sh -c "\"$PY\" -I $C/p08_breathing.py {} > logs/p08_{}.txt 2>&1"
echo BN_070622 BN_071622 CL_06012022 DB_070922 KC_070222 LU_070622 ML_070222 NS_071322 WT_05182022 | tr ' ' '\n' | xargs -P 3 -I{} sh -c "REF=HR \"$PY\" -I $C/p08_breathing.py {} > logs/p08HR_{}.txt 2>&1"
"$PY" -I $C/p09_breath_shape.py > logs/p09.txt 2>&1
METHOD=intensity "$PY" -I $C/p09_breath_shape.py > logs/p09_int.txt 2>&1
PHASEDIR=breathing_refHR "$PY" -I $C/p09_breath_shape.py > logs/p09_hr.txt 2>&1
for S in 47 -53 83 -97 131 -149; do PHASE_SHIFT=$S "$PY" -I $C/p09_breath_shape.py > logs/p09_shift$S.txt 2>&1; done
"$PY" -I $C/p10_breath_stats.py > logs/p10.txt 2>&1
