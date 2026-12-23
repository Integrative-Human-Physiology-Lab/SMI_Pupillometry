#!/bin/bash
# remaining folds, one GPU job at a time (each bm_run takes / releases the shared GPU lock)
D="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; C="C:/Users/sider/Documents/GitHub/SMI_Pupillometry"
while ! grep -q "LS784_A done" "$D/runs/LS784_A.log" 2>/dev/null; do sleep 30; done
for j in "R53 A" "R19 A" "LS784 B" "R53 B" "R19 B"; do
  set -- $j; "$C/.venv/Scripts/python.exe" "$C/analysis/eyemodel/blur_model/bm_run.py" $1 $2 K4,K1,b0,a 500 > "$D/_scratch/run_$1_$2.out" 2>&1
done
echo CHAIN DONE
