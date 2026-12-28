D="S1 S2 S18 S19"
./runall.bat gc_synth2.py 30 31 32
BEND=10 SUF=b10s11 ./runall.bat gc_bend11.py 30 11 $D
BEND=40 SUF=b40s11 ./runall.bat gc_bend11.py 30 11 $D
BEND=1 SUF=b1s11 ./runall.bat gc_bend11.py 30 11 $D
./runall.bat gc_trace.py S30 S31 S32
BEND=1 SUF=b1s33 ./runall.bat gc_bend11.py 30 33 $D
