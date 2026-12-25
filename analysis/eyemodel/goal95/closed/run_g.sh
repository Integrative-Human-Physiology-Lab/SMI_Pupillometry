export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
until grep -q "exported mm" "$L/f_s.log" || ! grep -q "cs_strands.py f_s " "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; do sleep 3; done
for p in $(tasklist //FI "IMAGENAME eq python.exe" | grep -o " 23216 "); do taskkill //F //PID $p; done; sed -i '/ pid 23216 /d' "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"
export CROP=1200,1440,80,330 PHYS=1 QUICK=1 INIT_T=tmpl_crop_K4.npz WARM=crop_ph_p0.35
for S in off led null; do DEV=1 SHADOW=$S "$PY" -u cs_strands.py csh_$S 4 0 300 > "$L/csh_$S.log" 2>&1; done
