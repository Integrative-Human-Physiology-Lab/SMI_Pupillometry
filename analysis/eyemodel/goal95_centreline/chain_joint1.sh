./runall.bat gc_joint.py feat S0 S1 S2
until grep -q "layout 21 done" "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/logs/gc_synth210.log"; do sleep 10; done
./runall.bat gc_trace.py S10 S11 S12 S13 S14 S15 S16 S17 S18 S19 S20 S21
./runall.bat gc_joint.py feat S10 S11 S12 S13 S14 S15 S16 S17 S18 S19 S20 S21
