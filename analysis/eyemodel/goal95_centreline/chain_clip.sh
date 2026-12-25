cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_centreline; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline"; PY="D:/Komisaruk_Lab/Iris Study/TOOLS/DSM/venv/Scripts/python.exe"
until grep -q "ncc of H2 with T\|Error\|Traceback" "$O/logs/gc_cstack.log"; do sleep 15; done; tail -n 34 "$O/logs/gc_cstack.log" | cut -c1-330; grep -q Traceback "$O/logs/gc_cstack.log" && exit 1
"$PY" gc_deep.py; ./runall.bat gc_trace.py CAall CBall CA2 CB2 CA4 CB4 CA8 CB8 $("$PY" -c "import json;print(*['C%d'%r['g0'] for r in sorted(json.load(open('$O/cstack.json')),key=lambda r:abs(r['shift'][1]))])")
"$PY" -u gc_gain.py clip
