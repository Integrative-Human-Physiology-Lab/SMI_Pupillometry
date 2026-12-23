#!/bin/bash
# after chain.sh: the structure-free control s0 on every fold, then the joint fits (each job takes / releases the GPU lock)
D="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; C="C:/Users/sider/Documents/GitHub/SMI_Pupillometry"; PY="$C/.venv/Scripts/python.exe"; B="$C/analysis/eyemodel/blur_model"
while ! grep -q "R19_B done" "$D/runs/R19_B.log" 2>/dev/null; do sleep 30; done
for j in "LS784 A" "R53 A" "R19 A" "LS784 B" "R53 B" "R19 B"; do set -- $j; "$PY" "$B/bm_run.py" $1 $2 s0 > "$D/_scratch/run_s0_$1_$2.out" 2>&1; done
"$PY" "$B/bm_joint.py" jointA > "$D/_scratch/run_jointA.out" 2>&1
for r in LS784 R53 R19; do "$PY" "$B/bm_joint.py" loro $r > "$D/_scratch/run_loro_$r.out" 2>&1; done
echo CHAIN2 DONE
