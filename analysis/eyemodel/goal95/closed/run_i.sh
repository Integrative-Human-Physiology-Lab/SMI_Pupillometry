export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
( export DEV=1 CROP=1200,1440,80,330 PHYS=1 QUICK=1 INIT_T=tmpl_crop_K4.npz WARM=crop_ph_p0.35
while grep -q "csh_led" "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; do sleep 3; done
for S in dome domewrong domeshuf; do SHADOW=$S "$PY" -u cs_strands.py csh_$S 4 0 300 > "$L/csh_$S.log" 2>&1; done )
export ALL=1 PHYS=1 QUICK=1 INIT_T=tmpl_f_K4.npz
THR=0.03 PRUNE=0.5 "$PY" -u cs_strands.py f_pha 4 3 600 > "$L/f_pha.log" 2>&1
export WARM=f_pha_p0.5
for S in off dome domewrong domeshuf; do SHADOW=$S "$PY" -u cs_strands.py fsh_$S 4 0 500 > "$L/fsh_$S.log" 2>&1; done
