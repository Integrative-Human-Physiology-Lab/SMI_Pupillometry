#!/bin/bash
# puzzle 7(d): s90 pupil profiles on Start Baseline + Slow Breathing (LEFT), then the channels on the same frames. P processes.
export CUDA_VISIBLE_DEVICES=-1   # GPU hidden (TOOLS/GPU_UNITY_WINDOW rule); this job is CPU-only
cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/puzzles; PY=../../.venv/Scripts/python.exe; L="/d/Komisaruk_Lab/Iris Study/PUZZLES/logs"; P=${P:-1}
echo ${SUBS:-BN_070622 BN_071622 CL_06012022 DB_070922 KC_070222 LU_070622 ML_070222 NS_071322 WT_05182022} | tr ' ' '\n' | \
  xargs -P $P -I{} bash -c "EYE=LEFT LID=margin LOWER=sam $PY pz07_sbwin.py {} > '$L/p7sb_{}.log' 2>&1 && P7MODE=SB $PY pz07_collect.py {} LEFT > '$L/p7sbc_{}.log' 2>&1"
echo done
