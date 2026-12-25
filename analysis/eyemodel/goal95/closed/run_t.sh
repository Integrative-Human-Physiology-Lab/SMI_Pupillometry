export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs" MC2_VRAM_FRAC=0.25 HQ=1
until [ -f "$L/../bio_bio2.json" ] && ! grep -q "cs_bio.py f_phb bio2 " "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; do sleep 3; done
( export ALL=1 PHYS=1
for T in 0.6 1.5; do TSC=$T "$PY" -u cs_synth.py bio130 400 > "$L/synth_$T.log" 2>&1; done
"$PY" -u cs_nodef.py bio2 bio2_nodef 1200 > "$L/nodef.log" 2>&1
SCRATCH=1 ROUNDS=2 "$PY" -u cs_bio.py f_phb bioshape 700 300 0 400 > "$L/bioshape.log" 2>&1 )
export DEV=1 CROP=1200,1440,80,330 PHYS=1 QUICK=1 INIT_T=tmpl_crop_K4.npz THR=0.03
for H in 0 1; do HALF=$H "$PY" -u cs_strands.py half_$H 4 3 300 > "$L/half_$H.log" 2>&1; HALF=$H SCRATCH=1 "$PY" -u cs_bio.py half_$H half_${H}_bio 25 20 0 300 > "$L/half_${H}_bio.log" 2>&1; done
