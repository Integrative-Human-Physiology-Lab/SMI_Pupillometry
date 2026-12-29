# one GPU job at a time: far lamp, 200 depth swaps near lamp, then the last two old variants
PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe
AREA=3 NR=far MC2_VRAM_FRAC=0.12 PYTHONPATH=detect $PY -u -W ignore detect/strand_depth.py 150 14 24 150 > nets/strand_depth_far.log 2>&1
for n in two_eye far; do AREA=3 NR=$n MC2_VRAM_FRAC=0.12 PYTHONPATH=detect $PY -u -W ignore detect/strand_depth_swaps.py 150 14 24 150 > nets/strand_depth_swaps_$n.log 2>&1; done
run(){ n=$1; o=$2; shift 2; env AREA=3 NAME=$n "$@" $PY -u -W ignore detect/redo_abc.py 150 14 24 150 > nets/redo_$o.log 2>&1; echo "$n $? $(date +%H:%M) $(grep 'REAL PLACE' nets/redo_$o.log | cut -c1-140 | tr '\n' ';')" >> nets/redo_queue.log; }
run temple_far temple_far TMP_LED=1 NR=far
run l525 52.5 NR=52.5
echo ALLDONE >> nets/redo_queue.log
