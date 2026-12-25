export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
export MC2_VRAM_FRAC=0.25
( export DEV=1 CROP=1200,1440,80,330 PHYS=1 QUICK=1 INIT_T=tmpl_crop_K4.npz WARM=crop_ph_p0.35
for S in 0.5 1.5; do HPRIOR=$S "$PY" -u cs_strands.py hpr_$S 4 0 300 > "$L/hpr_$S.log" 2>&1; done )
ALL=1 PHYS=1 QUICK=1 INIT_T=tmpl_f_K4.npz WARM=f_phafull "$PY" -u cs_strands.py f_phb 4 0 2000 > "$L/f_phb.log" 2>&1
ALL=1 PHYS=1 "$PY" -u cs_ladder.py f_phb tile,parts,creep > "$L/lad_phb.log" 2>&1
ALL=1 PHYS=1 "$PY" -u cs_evalc3.py f_phb > "$L/c3_phb.log" 2>&1
"$PY" -u cs_evalc3.py tmpl:f_K4 4 > "$L/c3_tmpl.log" 2>&1
ONLYGP=1 DEV=0 "$PY" -u cs_initdev.py f_K4 4 > "$L/init_f.log" 2>&1
"$PY" -u cs_ladder.py f_s std,parts,creep > "$L/lad_fs.log" 2>&1
"$PY" -u cs_evalc3.py f_s > "$L/c3_fs.log" 2>&1
ALL=1 PHYS=1 "$PY" -u cs_tex.py f_phb 500 > "$L/tex_phb.log" 2>&1
( export DEV=1 CROP=1200,1440,80,330 PHYS=1 QUICK=1 PRUNE=0.35 INIT_T=tmpl_crop_K4.npz THR=0.03
for H in 0 1; do HALF=$H "$PY" -u cs_strands.py half_$H 4 3 300 > "$L/half_$H.log" 2>&1; done )
