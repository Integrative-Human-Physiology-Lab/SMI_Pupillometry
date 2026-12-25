export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
until [ -f "$L/../tmpl_f_K4.npz" ]; do sleep 5; done
INIT_T=tmpl_f_K4.npz THR=0.03 "$PY" -u cs_strands.py f_s 4 3 500 > "$L/f_s.log" 2>&1
