# after the shutdown of 2026-12-28 ~23:47: ONE GPU job at a time. depth test (both lamps), then the last two old variants
PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe
bash detect/depth_both.sh
run(){ n=$1; o=$2; shift 2; env AREA=3 NAME=$n "$@" $PY -u -W ignore detect/redo_abc.py 150 14 24 150 > nets/redo_$o.log 2>&1; echo "$n $? $(date +%H:%M) $(grep 'REAL PLACE' nets/redo_$o.log | cut -c1-140 | tr '\n' ';')" >> nets/redo_queue.log; }
run temple_far temple_far TMP_LED=1 NR=far
run l525 52.5 NR=52.5
echo ALLDONE >> nets/redo_queue.log
