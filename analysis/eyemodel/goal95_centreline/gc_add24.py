"""ALL + the two lines that the single-stretch trace of clip1_before has at the 3D fit's lashes 2 and 4 (selected by <= 2 px, shape from my own trace), refit without moves -> ALL3"""
from gc_shared import *
from gc_find24 import K3,SRC
C=list(pickle.load(open(OUT+"shared_KALL.pkl","rb"))["C"]); n0=len(C)
for k in (2,4): c=min((float(np.median(seg_dist(K3[k],q)[0])),i) for i,q in enumerate(SRC["b","joint"])); q=SRC["b","joint"][c[1]]; print("lash",k,"from my trace at",round(c[0],2),"px, length",len(q),"cubic misfit",round(float(cub(q)[1]),2)); C.append(cub(q)[0])
run(list("bacde"),0,"ALL3",start=C); E=pickle.load(open(OUT+"shared_KALL3.pkl","rb"))["C"]; print("lines",len(E),[ [round(float(np.median(seg_dist(K3[k],resample(pts(pickle.load(open(OUT+f'trace_KALL3_{g}.pkl','rb'))["C"][n0+i])))[0])),1) for g in "bacde"] for i,k in enumerate((2,4))])
