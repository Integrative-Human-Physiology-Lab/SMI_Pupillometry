export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
until [ -f "$L/../str_crop_ph_p0.1.npz" ]; do sleep 5; done
export DEV=1 CROP=1200,1440,80,330 PHYS=1 INIT_T=tmpl_crop_K4.npz THR=0.03
HALF=0 PRUNE=0.4,0.2 "$PY" -u cs_strands.py crop_phA 4 3 300 > "$L/crop_phA.log" 2>&1
HALF=1 PRUNE=0.4,0.2 "$PY" -u cs_strands.py crop_phB 4 3 300 > "$L/crop_phB.log" 2>&1
