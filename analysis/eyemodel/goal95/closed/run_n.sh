export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
export MC2_VRAM_FRAC=0.25 ALL=1 PHYS=1
until [ -f "$L/../c4_f_phb.json" ] && ! grep -q "cs_c4.py f_phb" "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; do sleep 3; done
"$PY" -u cs_overlay.py f_phb 62702,63302 950,1450,60,375 2 fig_overlay.png > "$L/overlay.log" 2>&1
"$PY" -u cs_ladder.py f_phb z > "$L/lad_phbz.log" 2>&1
"$PY" -u cs_tex.py f_phb 500 > "$L/tex_phb.log" 2>&1
