# from every well matched frame step to the neighbouring half-closed frames (start = where the lashes were 1-2 frames ago), as long as the picture match stays >= .7
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("us=[np.linspace")[0])
import os
OA=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];ALL={int(f[:-4]):d for d in("fresh","fresh2") for f in os.listdir(d) if f.endswith(".png")};ALL.pop(50040,None);OUT_={h:dict(q,step=0) for h,q in OA.items()};good={h for h in OA if OA[h]["corr"]>=.7};tried={};PT=np.concatenate(C)[::7];ofs=np.cumsum([0]+[len(c) for c in C]);t0=time.time();print("half-closed frames",len(ALL),"start from",len(good),flush=True)
def affx(X):A=np.concatenate(X);B=np.concatenate(C);w=np.ones(len(B));Q=np.c_[B-G0["m"],np.ones(len(B))]
def aff_(X):
    A=np.concatenate(X);Q=np.c_[np.concatenate(C)-G0["m"],np.ones(len(A))];w=np.ones(len(A))
    for _ in range(5):c=np.linalg.lstsq(Q*w[:,None],A*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(A-Q@c).T)/1.5))
    return c
for rd in range(400):
    F={}
    for h in good:
        for d in(1,-1,2,-2):
            k=h+d
            if k in ALL and k not in good and tried.get(k,0)<2 and (k not in F or abs(F[k]-k)>abs(d)):F[k]=h
    if not F:break
    ks=sorted(F);n=0
    for i in range(0,len(ks),16):
        hs=ks[i:i+16];im=[cv2.imread(f"{ALL[h]}/{h}.png",0) for h in hs];cs=[aff_(OUT_[F[h]]["X"]) for h in hs];G=dict(m=G0["m"],C=cs);q=place(C,G,im,ini,sched=(4.,2.5,1.5),s1=120,s2=130)
        for j,h in enumerate(hs):
            tried[h]=tried.get(h,0)+1
            if q["corr"][j]>=.7:b=[S.fwd(G,j,c) for c in C];OUT_[h]=dict(X=[x[j] for x in q["X"]],o=[((x[j]-b_)*m_[j]).sum(-1) for x,b_,m_ in zip(q["X"],b,q["N"])],corr=float(q["corr"][j]),loss=float(q["loss"][j]),gain=q["gain"][j],agree=np.zeros(nS),C=cs[j],lid=OUT_[F[h]]["lid"]+float((np.concatenate([x[j] for x in q["X"]])-np.concatenate(OUT_[F[h]]["X"]))[:,1].mean()),cc=0,step=OUT_[F[h]]["step"]+1);good.add(h);n+=1
    pickle.dump(dict(D,OUT=OUT_,ini=ini,clip=F0),open("detect/strand_grow_tmp.pkl","wb"));os.replace("detect/strand_grow_tmp.pkl","detect/strand_grow.pkl")
    g_=np.array(sorted(good));e=np.r_[0,np.cumsum(np.diff(g_)>5)];nn=np.bincount(e);print("round %d: tried %d, matched %d | good frames %d, openings %d, with >= 10 frames %d | %.0f s"%(rd,len(ks),n,len(good),len(nn),(nn>=10).sum(),time.time()-t0),flush=True)
print("GROWN")
