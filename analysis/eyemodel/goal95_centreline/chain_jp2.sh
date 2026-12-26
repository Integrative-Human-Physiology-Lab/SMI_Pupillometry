export BEND=40
ALL=56291,56292,56294,56295,56296
./runall.bat gc_jp.py run all1 $ALL F 11 all2 $ALL 56292 11 halfA 56291,56294,56296 56294 11 halfB 56292,56295 56292 11
./runall.bat gc_jp.py restart 56292
./runall.bat gc_jptest.py all1 all2 halfA halfB
