# two of these share the list: each takes the next variant nobody has taken. $1=wait -> starts after the first lamp runs. one lamp / clump choice changed at a time from: two_eye lamp, 14 root clumps, eye ball 12.8, no temple LED
[ "$1" = wait ] && until [ -f nets/redo_done.log ]; do sleep 5; done
PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe
run(){ n=$1; shift; mkdir nets/claims/$n 2>/dev/null || return; env AREA=3 NAME=$n "$@" $PY -u -W ignore detect/redo_abc.py 150 14 24 150 > nets/redo_$n.log 2>&1; echo "$n $? $(date +%H:%M) $(grep 'REAL PLACE' nets/redo_$n.log | cut -c1-140 | tr '\n' ';')" >> nets/redo_queue.log; }
run temple TMP_LED=1
run clumps8 NCL=8
run clumps20 NCL=20
run clumps24 NCL=24
run blobs ROOT=
run ball12 RB=12
run temple_far TMP_LED=1 NR=far
mkdir nets/claims/end 2>/dev/null || echo QUEUEDONE >> nets/redo_queue.log
