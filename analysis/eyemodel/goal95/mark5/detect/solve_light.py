# reverse the light from Valentin's matches: streaks (settled on the picture near their shadows) -> ONE lamp + own tip height and bend per lash (top 1.36), corrected eyeball
import sys,json,glob;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kboth as B
from multiprocessing import Pool
from scipy.optimize import least_squares
FM=range(42711,42722);F0=42715
def setup():
    global kt5,np,cv2,LS,ST
    B.init();kt5,np,cv2=B.kt5,B.np,B.cv2;k=json.load(open(sorted(glob.glob("detect/valentin_fit_*.json"))[-1]))["cast"]["knobs"];T5=json.load(open("detect/trident5.json"));X=json.load(open("detect/long5.json"))
    def rs(q,m=50):
        d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];g=np.r_[True,np.diff(d)>.01];s=np.linspace(0,d[-1],m);return np.c_[np.interp(s,d[g],q[g,0]),np.interp(s,d[g],q[g,1])]
    P=lambda i,f:B.PT[f][B.n[i]:B.n[i+1]];low=lambda a,b:b[b[:,1]>a[-1,1]+1];jn=lambda *a:rs(np.vstack([a[0]]+[low(np.vstack(a[:i]),a[i]) for i in range(1,len(a))]))
    def lash(n,f):
        if n=="K main":return jn(P(10,f),P(5,f),P(0,f),P(4,f),P(7,f))
        if n=="K right":return jn(P(9,f),P(8,f))
        q=np.array(T5[str(f)][n]);return rs(np.vstack([q,X[str(f)][n]]) if n=="19" and n in X[str(f)] else q)
    LS={n:lash(n,F0) for n in("K main","K right","18","?","19")};ST={}
    def settle(G,f,w=12):
        D=cv2.GaussianBlur(B.S[f][0],(0,0),2);ok=B.S[f][1];d=np.gradient(G,axis=0);d/=np.maximum(np.linalg.norm(d,axis=1),1e-6)[:,None];N=np.c_[-d[:,1],d[:,0]];s=np.arange(-w,w+1);I=np.round(G[:,None]+s[None,:,None]*N[:,None]).astype(int);I[...,0]=I[...,0].clip(0,786);I[...,1]=I[...,1].clip(0,1079);V=np.where(ok[I[...,1],I[...,0]],D[I[...,1],I[...,0]],-3);V=cv2.GaussianBlur(V.astype(np.float32),(1,9),2.5);i=V.argmax(1);good=ok[I[:,w,1],I[:,w,0]]&(V.max(1)>.5);t=np.linspace(0,1,len(G))
        if good.sum()<8:return None
        c=np.polyfit(t[good],s[i][good],2);o=G+np.polyval(c,t)[:,None]*N;o[~good]=np.nan;return o
    for n in LS:
        if n=="K right":ST[n]=np.array([(409,572),(399,591),(390,611),(374,627),(358,644),(338,653)],float);ST[n]=rs(ST[n],30);continue
        o=[]
        for f in FM:
            q=lash(n,f)
            if n=="K main":
                e=k["K"];u=np.array([B.U[np.hypot(*(B.PT[f]-z).T).argmin()] for z in q]);h=np.maximum(.05,e["h0"]+(e["h1"]-e["h0"])*u[:,1]+4*u[:,1]*(1-u[:,1])*e["hm"]+(u[:,0]-.5)*e["ht"])
            else:e=k["L"+n];t=np.linspace(0,1,50);h=np.maximum(.05,e["h0"]+(e["h1"]-e["h0"])*t+4*t*(1-t)*e["hm"])
            G=kt5.cast(q,h,e["up"],k["lamp"])-[900,0]
            if np.isfinite(G).all():
                z=settle(G,f)
                if z is not None:o.append(z)
        o=np.array(o);m=np.isfinite(o[...,0]).sum(0)>=4;ST[n]=np.nanmedian(o,0)[m]
def one(n,L,full=False):
    kt5.GE["L"]["x"]=list(map(float,L));q=LS[n];S=ST[n];t=np.linspace(0,1,50)
    def sh(p):return kt5.cast(q,np.maximum(.05,1.36+(p[0]-1.36)*t+4*t*(1-t)*p[1]),0,"x")-[900,0]
    def r(p):
        c=sh(p);c=c[np.isfinite(c).all(1)]
        if len(c)<8:return np.full(len(S)+1,50.)
        return np.r_[np.minimum(np.hypot(*(S[:,None]-c[None]).transpose(2,0,1)).min(1),50),p[1]]
    b=min((least_squares(r,[a,-.3],bounds=([.3,-2.5],[10,2]),diff_step=.03,max_nfev=25) for a in(2.5,5,8)),key=lambda s:s.cost);return float(np.sqrt(np.mean(r(b.x)[:-1]**2))),b.x.round(1).tolist()
def at(L):
    v={n:one(n,L) for n in LS};return list(map(float,L)),v
def tot(v,N):return (sum(v[n][0]**2 for n in N)/len(N))**.5
if __name__=="__main__":
    setup();C=np.array([-2.27,-.49,0]);print("streak lengths px",{n:len(s) for n,s in ST.items()})
    G=[C+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)]) for d in(22,36,60,110) for a in np.radians(np.arange(-75,76,10)) for e in np.radians(np.arange(-25,36,6))]
    LM={k:np.array(v) for k,v in kt5.GE["L"].items() if k!="x"}
    with Pool(3,setup) as P:R=list(P.imap(at,list(LM.values())+G,chunksize=8))
    json.dump([[a,v] for a,v in R],open("detect/solve_light.json","w"));ALL=list(LS);N4=[n for n in ALL if n!="K right"]
    ang=lambda L:(lambda v:(round(float(np.degrees(np.arctan2(v[0],-v[2])))),round(float(np.degrees(np.arcsin(v[1]/np.linalg.norm(v))))),round(float(np.linalg.norm(v)))))(np.array(L)-C)
    for (k,_),(L,v) in zip(LM.items(),R):print("known lamp",k,ang(L),"| all five %.1f px, his four %.1f"%(tot(v,ALL),tot(v,N4)),{n:(round(a,1),b) for n,(a,b) in v.items()})
    for nm,N in(("his four",N4),("all five",ALL)):
        O=sorted(R,key=lambda r:tot(r[1],N));b=tot(O[0][1],N);W=[r for r in O if tot(r[1],N)<b+1];A=np.array([ang(r[0]) for r in W]);print("\n"+nm,"| best %.1f px at (side, up, mm) %s"%(b,ang(O[0][0])),{n:(round(a,1),q) for n,(a,q) in O[0][1].items()});print("   lamps within 1 px of best: %d of %d, side %d..%d up %d..%d dist %d..%d"%(len(W),len(R),*A[:,0][[A[:,0].argmin(),A[:,0].argmax()]],*A[:,1][[A[:,1].argmin(),A[:,1].argmax()]],A[:,2].min(),A[:,2].max()));print("   tip heights over those lamps",{n:(min(r[1][n][1][0] for r in W),max(r[1][n][1][0] for r in W)) for n in N})
