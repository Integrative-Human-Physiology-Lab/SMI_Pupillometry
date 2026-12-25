cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_centreline; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline"; PY="D:/Komisaruk_Lab/Iris Study/TOOLS/DSM/venv/Scripts/python.exe"
run(){ tag=$1; shift; env "$@" ./runall.bat gc_ba.py $tag 200 >/dev/null 2>&1; [ -f "$O/ba_$tag.pkl" ] && echo "$tag ok" || { echo "$tag FAILED"; tail -n 5 "$O/logs/gc_ba$tag.log"; }; grep "only lid" "$O/logs/gc_ba$tag.log"; }
run sidep DYN=1 NOHELD=1 SIDE=1; run siden DYN=1 NOHELD=1 SIDE=-1
"$PY" gc_slopes.py sidep siden | grep -v neighbours
for f in 2 4 6; do "$PY" gc_slopes.py sidep only$f | grep "repeat.*\(mean\|dx\) "; done
