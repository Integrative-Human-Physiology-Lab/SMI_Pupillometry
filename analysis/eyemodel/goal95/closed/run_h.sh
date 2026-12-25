export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
until [ -f "$L/../str_csh_null.npz" ] && ! grep -q "csh_null" "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; do sleep 3; done
export ALL=1 PHYS=1 QUICK=1 INIT_T=tmpl_f_K4.npz
THR=0.03 PRUNE=0.5 "$PY" -u cs_strands.py f_pha 4 3 600 > "$L/f_pha.log" 2>&1
export WARM=f_pha_p0.5
for S in off led null; do SHADOW=$S "$PY" -u cs_strands.py fsh_$S 4 0 500 > "$L/fsh_$S.log" 2>&1; done
