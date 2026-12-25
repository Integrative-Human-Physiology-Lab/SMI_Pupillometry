export PY="D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/venv/Scripts/python.exe" L="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/logs"
until grep -q "exported mm" "$L/f_s.log"; do sleep 5; done
powershell -Command "Get-CimInstance Win32_Process | ? { \$_.Name -like 'python*' -and \$_.CommandLine -like '*cs_strands.py f_s *' } | % { Stop-Process -Id \$_.ProcessId -Force }"
sed -i '/cs_strands.py f_s /d' "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"
"$PY" -u cs_template.py f_K8 8 1200 > "$L/f_K8.log" 2>&1
ALL=1 PHYS=1 PRUNE=0.5,0.3,0.2 INIT_T=tmpl_f_K8.npz THR=0.03 "$PY" -u cs_strands.py f_phall 8 3 700 > "$L/f_phall.log" 2>&1
