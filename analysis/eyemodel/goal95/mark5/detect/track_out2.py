# tracker, version 2: movement alone won (track_out.py). which way of removing drift helps? settings picked on half of the openings, reported on the other half.
# rows used: fine detail view, 17 still views (map), movement. left out so far: copy directions, exact decoder pictures, 12 finder directions, longer look where a lash is alone, start at the sure part, 3D (one at a time after this).
# NOTE: the reference positions are themselves one flat fit per frame, so this measures agreement with that fit, not the true lash error.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_out import *
def flow(A,B,P,x0,y0,x1,y1):
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(np.ascontiguousarray(A[y0:y1,x0:x1]),np.ascontiguousarray(B[y0:y1,x0:x1]),None);return np.stack([mc(d[...,k],[P[:,1]-y0,P[:,0]-x0],order=1,mode="nearest") for k in(0,1)],1)
def box(P):a=np.maximum(P.min(0)-60,0).astype(int);b=np.minimum(P.max(0)+60,[960,1080]).astype(int);return a[0],a[1],b[0],b[1]
def direct(x0_,x,Ia,Ib):   # start picture laid over the arrival picture by the movement found so far, then what is left is measured once: no summed drift
    P0=np.concatenate(x0_);P=np.concatenate(x);cut=np.cumsum([len(l) for l in x])[:-1];M=np.linalg.lstsq(np.c_[P0,np.ones(len(P0))],P,rcond=None)[0].T;W=cv2.warpAffine(Ia,M,(960,1080),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return np.split(rob(P,P+flow(hpv(W),hpv(Ib),P,*box(P)),200.),cut)
def mix(x,y,s):return [a+s*(b-a) for a,b in zip(x,y)]
def pair2(a):
    a_,b_=a;s=1 if b_>a_ else -1;fs=list(range(a_,b_+s,s));D=load(fs);o={};S={}
    for soft in(0,.1,.25):
        x=G[a_]
        for f,g in zip(fs,fs[1:]):
            E=D[g][1].astype(np.float32);y=step(x,D[f][0],D[g][0],E,"flow");x=y if soft==0 else mix(y,step(y,D[g][0],D[g][0],E,"band"),soft)
        S[f"soft{soft}"]=x
    fl=S["soft0"];E=D[b_][1].astype(np.float32)
    for q in(.3,.6,1.):S[f"endpull{q}"]=mix(fl,step(fl,D[b_][0],D[b_][0],E,"band"),q)
    S["direct"]=direct(G[a_],fl,D[a_][0],D[b_][0]);S["direct twice"]=direct(G[a_],S["direct"],D[a_][0],D[b_][0])
    x=G[a_]
    for f,g in zip(fs,fs[1:]):x=direct(G[a_],step(x,D[f][0],D[g][0],None,"flow"),D[a_][0],D[g][0])
    S["direct every step"]=x;S["direct every step + .25 pull"]=mix(x,step(x,D[b_][0],D[b_][0],E,"band"),.25)
    for k,v in S.items():o[k]=dist(v,G[b_])
    o["support"]=supp(x,E);o["still"]=dist(G[a_],G[b_]);return a_,b_,o
if __name__=="__main__":
    O=pickle.load(open(T+"test.pkl","rb"));PR=[(a,b) for a,b,_ in O]
    with ProcessPoolExecutor(12) as ex:R=list(ex.map(pair2,PR,chunksize=4))
    pickle.dump(R,open(T+"test2.pkl","wb"));gd=np.array(good);ep=dict(zip(good,np.cumsum(np.r_[0,np.diff(gd)>60])));h=np.array([ep[a]%2 for a,_,_ in R]);gap=np.array([abs(a-b) for a,b,_ in R]);mv=np.array([np.nanmedian(o["still"]) for *_,o in R])
    print("openings",len(set(ep.values())),"pairs per half",np.bincount(h))
    for m in R[0][2]:
        if m!="support":print("%-30s"%m,"| choose half %.3f | other half %.3f |"%tuple(np.median(np.concatenate([o[m] for (_,_,o),q in zip(R,h) if q==k])) for k in(0,1))," ".join("%s %.2f/%.2f"%(n,np.median(z),(z<2).mean()) for n,k in(("gap2-4",gap<5),("5-9",(gap>4)&(gap<10)),("10-20",gap>9),("moved>10",mv>10)) for z in [np.concatenate([o[m] for (_,_,o),q,u in zip(R,h,k) if q==1 and u])]),flush=True)
    s=np.concatenate([o["support"] for *_,o in R]);e=np.concatenate([o["direct every step"] for *_,o in R]);qs=np.quantile(s,[0,.2,.4,.6,.8,1])
    print("support on the map -> error:"," ".join("%.2f:%.2f"%(a,np.median(e[(s>=a)&(s<=b)])) for a,b in zip(qs,qs[1:])));print("TRACK2DONE")
