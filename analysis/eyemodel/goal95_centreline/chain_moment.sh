cd /c/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_centreline; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline"
./runall.bat gc_moment_stack.py >/dev/null 2>&1; cat "$O/logs/gc_moment_stack.log"; grep -q "ALL DONE" "$O/logs/gc_moment_stack.log" || exit 1
L=""; for g in 49442 49531 49570 49626 49885; do L="$L Cr${g}a Cr${g}b"; done; ./runall.bat gc_trace.py $L Cd49442a Cd49531a Cd49570a Cd49885a; ls "$O"/trace_C[rd]*.pkl | wc -l
