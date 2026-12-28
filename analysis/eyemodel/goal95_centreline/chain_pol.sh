O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline"
until [ -f "$O/moves_S12log.pkl" ]; do sleep 3; done
powershell -NoProfile -Command "if((Get-CimInstance Win32_Process -Filter 'ProcessId=32160').CommandLine -match 'gc_bezlogA.py'){ Stop-Process -Id 32160 -Force }"
"D:/Komisaruk_Lab/Iris Study/TOOLS/UCS/venv/Scripts/python.exe" -W ignore gc_movelearn.py S10 S11 S12 S14 S15 > "$O/logs/movelearn1.log"
PEEK=1 POL=1 SUF=p1 ./runall.bat gc_bezsearch.py 45 66 S1 S2
