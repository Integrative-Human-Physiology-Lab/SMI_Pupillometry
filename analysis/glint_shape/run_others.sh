#!/bin/bash
# GLINT_SHAPE batch for the other recordings (one job at a time; CPU only). LEFT: first 36000 frames with a limbus cache (20 min);
# RIGHT (60 fps): every 2nd frame, first 36000 processed. Then pose, profile (every 3rd frame), fit (every 24th valid frame).
cd "$(dirname "$0")"; PY=../../.venv/Scripts/python.exe; L="D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/logs"
for r in "$@"; do
  st=1; case $r in *_R) st=2;; esac
  $PY gs01_extract.py $r 36000 $st > "$L/extract_$r.log" 2>&1
  $PY gs05_pose.py $r > "$L/pose_$r.log" 2>&1
  $PY gs02_profile.py $r 3 > "$L/profile_$r.log" 2>&1
  $PY gs03_fit.py $r 24 > "$L/fit_$r.log" 2>&1
done
