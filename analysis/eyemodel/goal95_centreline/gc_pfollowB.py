"""FOLLOW EVERY LASH THROUGH A PASSAGE (PREREG_passages.json). usage: gc_pfollow.py [passages] -> follow_<passage>.pkl. Coordinates = crop px (raw - (1100,60)); tiles start at crop y 140."""
from gc_pskin import *
from gc_clump import seg_dist,resample,tang
import mc2_gpu; (None if mc2_gpu._held else mc2_gpu.acquire("goal95 follow"))
import torch,time,gc_bez as BZ
from gc_bezsearch import pts as bz
from gc_high import hp,clean,cor
from gc_routes import flow,smp
Y0=140; _h={}
def H_(f):
    if f not in _h: _h[f]=hp(clean(F[f])[0])
    return _h[f]
def warpA(a,b,R):
    """lash band a -> b: affine from the skin start, then smooth flow; returns a function on points"""
    k=(a,b)
    if k in R.setdefault("T",{}): return R["T"][k]
    S=np.asarray(R["S"][k],np.float32); pol=R["pol"][a]; Ta,Ib=H_(a),H_(b); w=np.zeros(Ta.shape,np.uint8); cv2.fillPoly(w,[np.round(pol).astype(np.int32)],1); wb=cv2.dilate(cv2.warpAffine(w,S,(Ta.shape[1],Ta.shape[0]),flags=cv2.INTER_NEAREST),np.ones((9,9),np.uint8)); c0=cor(Ta,S,Ib,w,(Ta.shape[1],Ta.shape[0])); A=S; c1=-1
    x0,y0=np.floor(pol.min(0)).astype(int).clip(0); x1,y1=np.ceil(pol.max(0)).astype(int); I0=S.copy(); I0[:,2]+=S[:,:2]@np.array([x0,y0],np.float32)
    try:
        _,A1=cv2.findTransformECC(Ta[y0:y1,x0:x1],Ib,I0,cv2.MOTION_AFFINE,(3,80,1e-5),wb,5); A1=A1.copy(); A1[:,2]-=A1[:,:2]@[x0,y0]; c1=cor(Ta,A1,Ib,w,(Ta.shape[1],Ta.shape[0]))
        if c1>c0 and np.linalg.norm(ap(A1,pol)-ap(S,pol),axis=1).max()<25: A=A1
    except cv2.error: pass
    fl=flow(Ta,Ib,A); R["T"][k]=(A,fl,c0,c1); return R["T"][k]
def carry(P,a,b,R): A,fl,_,_=warpA(a,b,R); return ap(A,P+smp(fl,P))
def across(P,Q):
    """distance of points P to curve Q, signed-free, NaN beyond Q's ends"""
    d,_=seg_dist(P,Q); e=np.minimum(np.linalg.norm(P-Q[0],axis=1),np.linalg.norm(P-Q[-1],axis=1)); return np.where((d<e-1e-6)|(d<2),d,np.nan)
def fit(f,Ps,par,R,its=140):
    w=np.zeros(F[f].shape,np.uint8); cv2.fillPoly(w,[np.round(R["pol"][f]).astype(np.int32)],1); I=F[f][Y0:580]; M=(mask(F[f])&(cv2.dilate(w,np.ones((15,15)))>0))[Y0:580]; C=[BZ.bez_of(p-[0,Y0]) for p in Ps]
    r=BZ.fitb(torch.as_tensor(I,device="cuda"),torch.as_tensor(M.astype(np.float32),device="cuda"),C,par,None,its=its,KB=14,bgw=2.); return [resample(bz(c,200))+[0,Y0] for c in r["C"]],[float(np.median(c)) for c in r["con"]]
def chain(Ps,par,seq,R,first=True):
    """follow the lines along seq; per frame: position, contrast, measured?. lost = missed in > 2 frames in a row"""
    n=len(Ps); cur=[np.asarray(p,float) for p in Ps]; miss=np.zeros(n,int); lost=np.zeros(n,bool); out={}
    for i,f in enumerate(seq):
        pr=cur if i==0 else [carry(p,seq[i-1],f,R) for p in cur]
        if i==0 and not first: out[f]=(pr,[np.nan]*n,np.ones(n,bool)); continue
        al=np.flatnonzero(~lost); q,cn=fit(f,[pr[j] for j in al],{k:v[al] for k,v in par.items()},R); P2=list(pr); con=np.zeros(n); ok=np.zeros(n,bool)
        for j,qq,c in zip(al,q,cn):
            d=across(pr[j],qq); g=np.isfinite(d).mean()>=.5 and np.nanmedian(d)<=2.5 and c>=3; ok[j]=g; con[j]=c
            if g: P2[j]=qq
        miss=np.where(ok,0,miss+1); lost|=miss>2; cur=P2; out[f]=(P2,con,ok)
    return out,lost
def med(P,Q): d=across(np.asarray(P),np.asarray(Q)); return float(np.nanmedian(d)) if np.isfinite(d).mean()>=.5 else 99.
def follow(Ps,par,R,skip=None):
    r=R["ref"]; dn=[f for f in range(r,R["a"]-1,-1) if f!=skip]; up=[f for f in range(r,R["b"]+1) if f!=skip]; res=[]
    for s in (dn,up):
        if len(s)<2: res.append((None,np.zeros(len(Ps)),{},np.zeros(len(Ps),bool))); continue
        o,l=chain(Ps,par,s,R); e=o[s[-1]][0]; bk,l2=chain(e,par,s[::-1],R,False); tb=np.array([med(p,q) for p,q in zip(Ps,bk[r][0])]); res.append((o,tb,bk,l|l2))
    fr=dn[::-1][:-1]+up; ok=np.array([[(res[0][0] if f<r else (res[1][0] or res[0][0]))[f][2][i] for f in fr] for i in range(len(Ps))]); T={f:(res[0][0] if f<r else (res[1][0] or res[0][0]))[f] for f in fr}
    sv=np.array([(res[0][1][i]<=2) and (res[1][1][i]<=2) and ok[i].mean()>=.7 and ok[i][0] and ok[i][-1] and not res[0][3][i] and not res[1][3][i] for i in range(len(Ps))]); return dict(T=T,tb=[res[0][1],res[1][1]],ok=ok,frames=fr,survive=sv)
def load(f):
    d=pickle.load(open(OUT+f"trace_KP{f}_P{f}.pkl","rb")); k=[i for i,(p,c) in enumerate(zip(d["P"],d["con"])) if len(p)>=20 and np.median(c)>=4]; return [resample(np.asarray(d["P"][i],float))+[0,Y0] for i in k],{q:np.asarray(v)[k] for q,v in d["par"].items()},np.array([np.median(d["con"][i]) for i in k])
def lands(P,Ls):
    """index of the independent line under P (median <= 2 px, >= 60 % beside, within 25 deg), else -1"""
    b=(-1,2.0001); t=tang(np.asarray(P))
    for j,Q in enumerate(Ls):
        d,_=seg_dist(P,Q); k=np.isfinite(across(P,Q)); 
        if k.mean()<.6: continue
        n=np.linalg.norm(P[:,None]-Q[None],axis=2).argmin(1); c=np.abs((t*tang(Q)[n]).sum(1)); m=float(np.median(d[k]))
        if np.median(c)>=np.cos(np.radians(25)) and m<b[1]: b=(j,m)
    return b[0]
def allrun(n):
    R=pickle.load(open(OUT+"pass_skin.pkl","rb"))[n]; t=time.time(); Ps,par,con=load(R["ref"]); X=dict(ref=R["ref"],mid=R["mid"],P=Ps,con=con); X["main"]=follow(Ps,par,R); print(n,"start",R["ref"],"lines",len(Ps),"survive",int(X["main"]["survive"].sum()),f"{time.time()-t:.0f}s",flush=True); pickle.dump(X,open(OUT+f"follow_{n}.pkl","wb"))
    X["nomid"]=follow(Ps,par,R,R["mid"]); X["decoy"]={}
    for dx in (-20,-14,-8,8,14,20): X["decoy"][dx]=follow([p+[dx,0] for p in Ps],par,R); print("  moved",dx,"survive",int(X["decoy"][dx]["survive"].sum()),flush=True); mc2_gpu.between()
    a,b=R["a"],R["b"]; s=list(range(a,b+1)); X["ends"]={}
    for q in (s,s[::-1]): L,pa,c=load(q[0]); o,l=chain(L,pa,q,R); X["ends"][q[0]]=dict(P=L,con=c,T=o,lost=l)
    X["warp"]={k:(v[2],v[3]) for k,v in R["T"].items()}; pickle.dump(X,open(OUT+f"follow_{n}.pkl","wb")); print(n,"done",f"{time.time()-t:.0f}s",flush=True)
if __name__=="__main__":
    for n in sys.argv[1:]: allrun(n); mc2_gpu.between()
