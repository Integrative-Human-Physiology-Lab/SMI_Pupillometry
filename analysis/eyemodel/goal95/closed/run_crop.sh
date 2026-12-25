export DEV=1 CROP=1200,1440,80,330 PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
"$PY" -u cs_template.py crop_K4 4 900 > "$L/crop_K4.log" 2>&1
INIT_T=tmpl_crop_K4.npz THR=0.05 "$PY" -u cs_strands.py crop_s 4 3 400 > "$L/crop_s.log" 2>&1
