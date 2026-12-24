#!/bin/bash
# GLINT_SHAPE batch, lighter settings for the remaining recordings: skips steps whose outputs exist. LEFT: first 36000 frames with a
# limbus cache; RIGHT (60 fps): every 2nd frame. Profile every 6th frame, fit every 48th clean frame, then the summary (gs12).
cd "$(dirname "$0")"; PY=../../.venv/Scripts/python.exe; L="D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/logs"; C="D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops"
for r in "$@"; do
  st=1; case $r in *_R) st=2;; esac
  [ -f "$C/${r}_meta.npz" ] || $PY gs01_extract.py $r 36000 $st > "$L/extract_$r.log" 2>&1
  [ -f "$C/${r}_pose.npz" ] || $PY gs05_pose.py $r > "$L/pose_$r.log" 2>&1
  [ -f "$C/${r}_profile.npz" ] || $PY gs02_profile.py $r 6 > "$L/profile_$r.log" 2>&1
  [ -f "$C/${r}_fit.npz" ] || $PY gs03_fit.py $r 48 > "$L/fit_$r.log" 2>&1
  $PY gs12_allsubjects.py $r > "$L/allsub_$r.log" 2>&1
done
