export BEND=40
cp gc_shared.py gc_sharedJ.py
(./runall.bat gc_sharedJ.py Jb b 11 Ja a 11 Jc c 11 Jd d 11 Je e 11 Jb1 b1 11 Jb2 b2 11 Ja1 a1 11 Ja2 a2 11 Jc1 c1 11 Jc2 c2 11 Jd1 d1 11 Jd2 d2 11 Je1 e1 11 Je2 e2 11 JbA bA 11 JaA aA 11) &
./runall.bat gc_shared.py SH1 b1,a1,c1,d1,e1 12 SH2 b2,a2,c2,d2,e2 12 SXb a,c,d,e 12 SXa b,c,d,e 12 SXc b,a,d,e 12 SXd b,a,c,e 12 SXe b,a,c,d 12 ALL b,a,c,d,e 12
wait
