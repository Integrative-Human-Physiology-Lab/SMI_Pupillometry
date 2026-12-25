export DEV=1 CROP=1200,1440,80,330 PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
PHYS=1 PRUNE=0.6,0.35,0.2,0.1 INIT_T=tmpl_crop_K4.npz THR=0.03 "$PY" -u cs_strands.py crop_ph 4 3 300 > "$L/crop_ph.log" 2>&1
