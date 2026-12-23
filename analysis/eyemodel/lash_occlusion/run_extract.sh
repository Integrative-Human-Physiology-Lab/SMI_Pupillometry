#!/bin/bash
# 3 workers (python + its single-thread ffmpeg), checkpoint = output file exists
O="/d/Komisaruk_Lab/Iris Study/LASH_OCCLUSION"; C=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/lash_occlusion
PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe; mkdir -p "$O/logs"
ALL="BN_070622 BN_071622 CL_06012022 DB_070922 KC_070222 LU_070622 ML_070222 NS_071322 WT_05182022"
{ for s in $ALL; do echo "$s LEFT"; done; for s in $ALL; do [ $s != BN_070622 ] && echo "$s RIGHT"; done; } > "$O/logs/jobs.txt"
job() { [ -f "$O/bands/$1_$2.npy" ] && return; OMP_NUM_THREADS=1 $PY "$C/lo_extract.py" $1 $2 > "$O/logs/extract_$1_$2.log" 2>&1; echo "done $1 $2 rc=$? $(date +%T)" >> "$O/logs/extract.log"; }
export -f job; export O C PY
cat "$O/logs/jobs.txt" | xargs -P 3 -L 1 bash -c 'job "$@"' _
echo "ALL DONE $(date)" >> "$O/logs/extract.log"
