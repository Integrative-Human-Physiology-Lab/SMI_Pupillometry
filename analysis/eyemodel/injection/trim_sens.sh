#!/bin/bash
# compute budget (machine shared with other agents): LU (poor, per-frame SD ~10 px) stops before A = 0.25, KC before A = 0.1.
L="/d/Komisaruk_Lab/Iris Study/INJECTION/logs"; lu=0; kc=0
while [ $lu = 0 ] || [ $kc = 0 ]; do
  if [ $lu = 0 ] && grep -q "_0p25 L Pupil" "$L/sens_LU_070622_RIGHT.log"; then taskkill //F //T //PID 41468 >/dev/null 2>&1; echo "LU stopped before A=0.25 $(date)" >> "$L/trim.txt"; lu=1; fi
  if [ $kc = 0 ] && grep -q "_0p1 L Pupil" "$L/sens_KC_070222_RIGHT.log"; then taskkill //F //T //PID 21236 >/dev/null 2>&1; echo "KC stopped before A=0.1 $(date)" >> "$L/trim.txt"; kc=1; fi
  sleep 5
done
