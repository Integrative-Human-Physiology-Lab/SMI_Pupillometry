"""Do single-stretch traces (made without the 3D fit's lines) contain the 3D fit's lashes 2 and 4? And which lines are seen by >= 2 stretches independently but missing from the shared set ALL?"""
from gc_clump import *
from gc_online import prof
from gc_bezsearch import pts,cub
REF=np.array([X0,Y0],float); m0=Map(0,50009); K3=[resample(m0.inv(q+[235,0])-REF) for q in np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/clump3d_idlock.npz")["image50009"]]
SRC={(g,a):[resample(c["P"]) for c in traces("KJ"+g+("_"+g if a=="joint" else "L"))[0] if np.median(c["con"])>=4 and len(c["P"])>=20] for g in GR for a in ("joint","linker")}
for k in (2,4):
    print("their lash",k,"length",len(K3[k]))
    for g in GR:
        I=np.load(OUT+f"stack_K{g}.npz")["mean"]; r=prof(I,K3[k]); print("  ",NAME[g],"offset to a dark line per 12 px",r[:,0].round(1).tolist(),"depth",r[:,1].round(0).tolist(),"|",{a:(lambda c:(round(c[0],1),round(c[1],2),c[2]))(min((float(np.median(seg_dist(K3[k],q)[0])),float((seg_dist(K3[k],q)[0]<3).mean()),len(q)) for q in SRC[g,a])) for a in ("joint","linker")})
if __name__=="__main__":
    C0=[resample(pts(c)) for c in pickle.load(open(OUT+"shared_KALL.pkl","rb"))["C"]]; new=[]
    for g in GR:
        for q in SRC[g,"joint"]:
            if min(np.median(seg_dist(q,c)[0]) for c in C0+[n[1] for n in new])<=3: continue
            s=[h for h in GR if h!=g and min(np.median(seg_dist(q,p)[0]) for a in ("joint",) for p in SRC[h,a])<=2.5]
            if s: new.append((g,q,s))
    print("missing from ALL but seen by >= 2 stretches:",[(g,len(q),q[0].round().tolist(),q[-1].round().tolist(),s) for g,q,s in new]); pickle.dump([cub(q)[0] for _,q,_ in new],open(OUT+"extra_starts.pkl","wb"))
    sh=[]                                                                  # accident rate: the same count with the other stretches' lines moved
    for d in ((12,0),(-12,0),(0,12),(0,-12)): sh.append(sum(1 for g in GR for q in SRC[g,"joint"] if min(np.median(seg_dist(q,c)[0]) for c in C0)>3 and any(min(np.median(seg_dist(q,p+np.array(d))[0]) for p in SRC[h,"joint"])<=2.5 for h in GR if h!=g)))
    re=sum(1 for g in GR for q in SRC[g,"joint"] if min(np.median(seg_dist(q,c)[0]) for c in C0)>3 and any(min(np.median(seg_dist(q,p)[0]) for p in SRC[h,"joint"])<=2.5 for h in GR if h!=g)); print("lines with a partner:",re,"| with partners moved 12 px:",sh)
