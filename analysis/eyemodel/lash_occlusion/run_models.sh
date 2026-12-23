#!/bin/bash
# step 4: the FINALFIX models (FINALFIX/code/lidcov_models_fix.py, unchanged) on (a) the record itself (reproduction check)
# and (b) the masked copies. One process at a time. usage: run_models.sh <TAG>
TAG=$1; O="/d/Komisaruk_Lab/Iris Study/LASH_OCCLUSION"; F="/d/Komisaruk_Lab/Iris Study/FINALFIX"
PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe
cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis
[ -f "$O/models_record/lidcov_effects.csv" ] || OUTDIR="$O/models_record" RESDIR="$F" PREFIX_G=FINALFIX PREFIX_L=LOGGRADFIX $PY "$F/code/lidcov_models_fix.py" > "$O/logs/models_record.log" 2>&1
for V in ANY LASH; do
  OUTDIR="$O/models_${V}_$TAG" RESDIR="$O/masked_${V}_$TAG" PREFIX_G=FINALFIX PREFIX_L=LOGGRADFIX $PY "$F/code/lidcov_models_fix.py" > "$O/logs/models_${V}_$TAG.log" 2>&1
  echo "models $V $TAG rc=$? $(date +%T)" >> "$O/logs/models.log"
done
