#!/bin/bash
# puzzle 7 channel collection, 2 processes
export CUDA_VISIBLE_DEVICES=-1   # GPU hidden (TOOLS/GPU_UNITY_WINDOW rule); this job is CPU-only
cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/puzzles; PY=../../.venv/Scripts/python.exe; L="/d/Komisaruk_Lab/Iris Study/PUZZLES/logs"
{ for s in BN_070622 BN_071622 CL_06012022 DB_070922 KC_070222 LU_070622 ML_070222 NS_071322 WT_05182022; do echo "$s LEFT"; echo "$s RIGHT"; done; } | \
  grep -v "BN_070622 RIGHT\|KC_070222 RIGHT" | xargs -P ${P:-2} -L 1 bash -c '$0 pz07_collect.py $1 $2 > "'"$L"'/p7_$1_$2.log" 2>&1' $PY
echo done
