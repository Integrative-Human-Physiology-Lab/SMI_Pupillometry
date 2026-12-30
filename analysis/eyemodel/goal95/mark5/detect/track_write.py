# carry the lashes from every good frame outward (up to 25 frames, or to the next good frame) with 'direct every step' (best without a pull, track_out2.py). trust = likeness of the start picture laid over the frame, lash band only.
# the limit for trust comes from chains that ARRIVE at another good frame (error known there), half of the openings; reported on the other half. between two good frames both sides must agree within 2 px.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_out2 import *
def like(x0_,x,Ia,Ib):
    P0=np.concatenate(x0_);P=np.concatenate(x);M=np.linalg.lstsq(np.c_[P0,np.ones(len(P0))],P,rcond=None)[0].T;W=hpv(cv2.warpAffine(Ia,M,(960,1080),borderMode=cv2.BORDER_REPLICATE)).astype(float);B=hpv(Ib).astype(float);m=np.zeros(B.shape,np.uint8)
    for l in x:cv2.polylines(m,[l.round().astype(np.int32)],False,1,13)
    m=m>0;return float(np.corrcoef(W[m],B[m])[0,1])
def chain(a):
    g,s=a;f=g;x=G[g];o=[];I0=np.load(T+f"p{g}.npy");Ia=I0
    for k in range(25):
        f+=s
        if not os.path.exists(T+f"p{f}.npy"):break
        Ib=np.load(T+f"p{f}.npy");x=direct(G[g],step(x,Ia,Ib,None,"flow"),I0,Ib);o.append((f,x,like(G[g],x,I0,Ib)));Ia=Ib
        if f in G:break
    return g,s,o
if __name__=="__main__":
    with ProcessPoolExecutor(12) as ex:C=list(ex.map(chain,[(g,s) for g in good for s in(1,-1)],chunksize=2))
    ep=dict(zip(good,np.cumsum(np.r_[0,np.diff(good)>60])));K=np.array([(ep[g]%2,o[-1][2],np.median(dist(o[-1][1],G[o[-1][0]])),len(o)) for g,s,o in C if o and o[-1][0] in G]);print("arrivals",len(K),"steps median",np.median(K[:,3]))
    h=K[:,0]==0;th=1.
    for t in np.arange(.95,.2,-.01):
        k=h&(K[:,1]>=t)
        if k.sum()>=20 and (K[k,2]<2).mean()>=.95:th=t
    for nm,k in(("chosen on",h),("checked on",~h)):q=K[k&(K[:,1]>=th)];r=K[k&(K[:,1]<th)];print("%s: likeness >= %.2f keeps %d of %d, error median %.2f, within 2 px %.2f | dropped: median %.2f, within 2 px %.2f"%(nm,th,len(q),k.sum(),np.median(q[:,2]),(q[:,2]<2).mean(),np.median(r[:,2]) if len(r) else np.nan,(r[:,2]<2).mean() if len(r) else np.nan))
    th=max(th,.4);F={}
    for g,s,o in C:
        ok=True
        for n,(f,x,c) in enumerate(o,1):
            ok&=c>=th   # stop at the first frame below the limit
            if f in G or not ok:break
            F.setdefault(f,[]).append((n,x,c))
    out={};bad=0
    for f,v in F.items():
        if len(v)>1:
            v=sorted(v,key=lambda q:q[0])[:2];(n1,a,_),(n2,b,_)=v
            if np.median(dist(a,b))>2:bad+=1;continue
            out[f]=[(p*n2+q*n1)/(n1+n2) for p,q in zip(a,b)]
        else:out[f]=v[0][1]
    pickle.dump(dict(out=out,th=th,arr=K,c={f:max(q[2] for q in v) for f,v in F.items()}),open(T+"tracked.pkl","wb"));L["tracked"]={str(f):[l.round(1).tolist() for l in x] for f,x in sorted(out.items())};json.dump(L,open("../../lashview/lines_new.json","w"))
    print("frames in reach",len(glob_ if (glob_:=[1 for q in os.listdir(T) if q.startswith("p")]) else []),"| good",len(G),"| new frames with lashes",len(out),"| two sides disagree",bad);print("WRITEDONE")
