# does closeness to the lid disturb the pupil edge, and does a correction learnt on other moments steady it? outline = px_local_start (single frames)
import sys,os,json,pickle,time;R="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_physics";HERE=os.getcwd();sys.path.insert(0,R);os.chdir(R)
import numpy as np,cv2
import px_local_start as P;os.chdir(HERE)
from multiprocessing import Pool
def one(a):
    k,f=a;cv2.setNumThreads(1);u=cv2.imread(f"{HERE}/new_full/{f}.png",0)
    try:o=P.outline(u)
    except Exception as e:return k,f,None,str(e)[:60]
    if not o.get("ok") or o.get("lid") is None:return k,f,None,o.get("why","no lid")
    t=P.TH+np.pi/360;v=o["v"];x=o["c"][0]+v*np.cos(t);y=o["c"][1]+v*np.sin(t);return k,f,dict(c=np.array(o["c"]),v=v,gap=y-np.polyval(o["lid"],x),t=t),""
if __name__=="__main__":
    t0=time.time();J=[(d+str(k),f) for d in("new","new2") for k,f in json.load(open(d+"/frames.json"))];OUT="detect/edge_lid.pkl"
    if not os.path.exists(OUT):
        with Pool(6) as p:Z=p.map(one,J,chunksize=8)
        pickle.dump(Z,open(OUT,"wb"))
    Z=pickle.load(open(OUT,"rb"));from collections import Counter,defaultdict;print("%.0f s"%(time.time()-t0),"outlines ok %d of %d"%(sum(z[2] is not None for z in Z),len(Z)),Counter(z[3] for z in Z if z[2] is None).most_common(5));C=defaultdict(list)
    for k,f,o,_ in Z:
        if o is not None:C[k].append(o)
    S=[]
    for k,q in C.items():
        if len(q)<15:continue
        t=q[0]["t"];V=[]
        for o in q:   # centre and mean size of each frame taken off with the part of the edge far from the lid
            v=o["v"];g=np.isfinite(v)&(o["gap"]>60)
            if g.sum()<110:V.append(v*np.nan);continue
            A=np.c_[np.ones(len(t)),np.cos(t),np.sin(t)];c=np.linalg.lstsq(A[g],v[g],rcond=None)[0];V.append(v-A@c)
        V=np.array(V);G_=np.array([o["gap"] for o in q]);ref=np.nanmedian(np.where(G_>80,V,np.nan),0);n=(np.isfinite(V)&(G_>80)).sum(0);ref[n<5]=np.nan;S.append((k,V-ref,G_))
    B=np.array([6,12,18,25,35,50,70,100,150,400]);Q=lambda e,g:[float(np.nanmedian(e[(g>=a)&(g<b)])) if (np.isfinite(e)&(g>=a)&(g<b)).sum()>30 else np.nan for a,b in zip(B[:-1],B[1:])]
    print(len(S),"moments with enough");E=np.concatenate([s[1].ravel() for s in S]);GG=np.concatenate([s[2].ravel() for s in S]);print("edge shift (px, + = outward) by distance below the lid",dict(zip([f"{a}-{b}" for a,b in zip(B[:-1],B[1:])],np.round(Q(E,GG),2))));print("spread (robust sd)",[round(float(1.48*np.nanmedian(abs(E[(GG>=a)&(GG<b)]-np.nanmedian(E[(GG>=a)&(GG<b)])))),2) for a,b in zip(B[:-1],B[1:])]);print("share of points > 3 px off",[round(float(np.nanmean(abs(E[(GG>=a)&(GG<b)&np.isfinite(E)])>3)),2) for a,b in zip(B[:-1],B[1:])],"n",[int((np.isfinite(E)&(GG>=a)&(GG<b)).sum()) for a,b in zip(B[:-1],B[1:])])
    r=[];mid=np.sqrt(B[:-1]*B[1:])
    for i,(k,e,g) in enumerate(S):
        w=(g<70)&np.isfinite(e)
        if w.sum()<100:continue
        q=np.array(Q(np.concatenate([s[1].ravel() for j,s in enumerate(S) if j!=i]),np.concatenate([s[2].ravel() for j,s in enumerate(S) if j!=i])));h=np.isfinite(q);p=np.interp(np.log(np.maximum(g[w],1)),np.log(mid[h]),q[h]);r.append((np.mean(abs(e[w])),np.mean(abs(e[w]-p)),np.median(abs(e[w])),np.median(abs(e[w]-p))))
    r=np.array(r);print("near the lid (< 70 px), unseen moments: mean error %.2f -> %.2f px, median %.2f -> %.2f | better in %d of %d"%(*r.mean(0),(r[:,1]<r[:,0]).sum(),len(r)))
