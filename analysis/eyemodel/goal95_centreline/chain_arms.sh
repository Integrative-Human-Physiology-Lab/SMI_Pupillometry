cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_centreline; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline"; PY="D:/Komisaruk_Lab/Iris Study/TOOLS/DSM/venv/Scripts/python.exe"
run(){ tag=$1; shift; env "$@" ./runall.bat gc_ba.py $tag 200 >/dev/null 2>&1; [ -f "$O/ba_$tag.pkl" ] && echo "$tag ok" || { echo "$tag FAILED"; tail -n 5 "$O/logs/gc_ba$tag.log"; }; }
run only2 DYN=1 NOHELD=1 HELDBLK=4,6; run only4 DYN=1 NOHELD=1 HELDBLK=2,6; run only6 DYN=1 NOHELD=1 HELDBLK=2,4
"$PY" gc_slopes.py only2 only4 only6
for f in 2 6 4; do run ev${f}d DYN=1 ARMS=1 HELDBLK=$f; run ev${f}n HELDBLK=$f; done
for f in 2 6 4; do "$PY" -u gc_meval.py ev${f}d ev${f}d_shuf1 ev${f}d_shuf2 ev${f}d_off ev${f}n | grep "ALL held" | cut -c1-200; done
