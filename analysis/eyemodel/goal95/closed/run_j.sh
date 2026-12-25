export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
export ALL=1 PHYS=1 QUICK=1 INIT_T=tmpl_f_K4.npz
THR=0.03 PRUNE=0.5,0.25 "$PY" -u cs_strands.py f_pha 4 3 600 > "$L/f_pha.log" 2>&1
