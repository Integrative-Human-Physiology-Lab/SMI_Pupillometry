# the 52.5 mm lamp, stopped 21:11 to make room for the single-lash test: runs once the other variants are through
until grep -q QUEUEDONE nets/redo_queue.log 2>/dev/null; do sleep 20; done
env AREA=3 NAME=l525 NR=52.5 /c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe -u -W ignore detect/redo_abc.py 150 14 24 150 > nets/redo_52.5.log 2>&1
echo "52.5 $? $(date +%H:%M) $(grep 'REAL PLACE' nets/redo_52.5.log | cut -c1-140 | tr '\n' ';')" >> nets/redo_queue.log
