# (1) repeatability of the streak centres: early against late averages, along the predicted lines. (2) the shared height gain given to MISPLACED groups too (same slide for all lashes), same fit, same left-out rules
import sys,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/shared_motion.py").read().split("base={k")[0])
import gpu_means as GM
P0={k:list(L.P[k]) for k in KS};gr=np.arange(-1,1.01,.1)
def ev():
    B=[held(tab(k,"none",0))[0] for k in KS];H=np.array([[held(tab(k,"height",a))[0] for a in gr] for k in KS]);o=[];c=[]
    for q in range(len(KS)):
        t=np.nanmean(np.delete(H,q,0),0)
        if not np.isfinite(t).any():o.append(np.nan);c.append(np.nan);continue
        b=np.nanargmin(t);o.append(H[q,b]);c.append(gr[b])
    return B,o,c
B0,o0,c0=ev();print("real: without %.2f with %.2f px, gain %s"%(np.nanmean(B0),np.nanmean(o0),np.round(c0,1)),flush=True)
KM=K.clone();M=L.M;Kab={}
for nm in("a","b"):
    X=[]
    for i,f in enumerate(L.FR):
        A=M[f].get(nm)
        if A is None:X.append(np.zeros((4,540,394),np.float32));continue
        A=A.astype(np.float32);bad=~np.isfinite(A);w=(~bad).astype(np.float32);g=np.where(bad,0,np.log(np.nan_to_num(A)+4)).astype(np.float32);bl=lambda s:cv2.GaussianBlur(g,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);d=np.clip(np.where(bad,0,100*(bl(16)-bl(2))),-15,15).astype(np.float32)[::2,::2];d=cv2.GaussianBlur(d,(0,0),3.);gy,gx=np.gradient(d);X.append(np.stack([np.gradient(gx,axis=1),np.gradient(gy,axis=0),np.gradient(gx,axis=0),(L.OK[i]&~(cv2.dilate(bad.astype(np.uint8),np.ones((25,25)))[::2,::2]>0)).astype(np.float32)]))
    Kab[nm]=T(np.stack(X))
r=[]
for k in KS:
    b=int(np.nanargmin(np.nanmean(tab(k,"none",0),1)))
    for i in use:
        if P0[k][i] is None:continue
        s=cast(lift(T(P0[k][i])[None],PF[b:b+1]),LP["near"]);v=[]
        for nm in("a","b"):K[:]=Kab[nm];v.append(dist(s,i))
        K[:]=KM;g=v[0][2]&v[1][2]&(v[0][1]>.3)&(v[1][1]>.3);r+=(v[0][0]-v[1][0])[g].abs().tolist()
r=np.array(r);print("streak centre early against late: n %d median %.2f mean %.2f px, jumps >5 px %.0f%%, mean without jumps %.2f"%(len(r),np.median(r),r.mean(),100*(r>5).mean(),r[r<=5].mean()),flush=True)
W=[];t=time.time()
for dx in[d for d in range(-170,171,8) if abs(d)>=30]:
    for k in KS:
        L.P[k]=[None if p is None else np.c_[p[:,0]+dx,p[:,1]-np.interp(p[0,0],np.arange(787),L.lid[i])+np.interp(p[0,0]+dx,np.arange(787),L.lid[i])] for i,p in enumerate(P0[k])]
    B,o,c=ev()
    if np.isfinite(o).sum()>=4:W.append((dx,np.nanmean(B),np.nanmean(o)))
    if time.time()-t>480:break
W=np.array(W);print("misplaced groups %d: without median %.2f best %.2f | with median %.2f best %.2f | as good as real: without %d, with %d | gain in px median %.2f, real %.2f, as large %d"%(len(W),np.median(W[:,1]),W[:,1].min(),np.median(W[:,2]),W[:,2].min(),(W[:,1]<=np.nanmean(B0)).sum(),(W[:,2]<=np.nanmean(o0)).sum(),np.median(W[:,1]-W[:,2]),np.nanmean(B0)-np.nanmean(o0),(W[:,1]-W[:,2]>=np.nanmean(B0)-np.nanmean(o0)).sum()));print(W.round(2).tolist())
