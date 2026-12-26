# clip 2: which traced lash can throw lines 1, 2, 3? every lash x lamp, heights top/bottom/bulge fitted; the lash must also not predict a dark line where there is none
from have import *
g=json.load(open("geom.json"));A_=lambda k:np.array(g[k],float);pos,fwd,rt,up_=map(A_,("pos","fwd","rt","up"));Fc,Wd,Hd,Rr=g["F"],g["W"],g["H"],g["R"];T_=np.array(g["T"][1])
nrm=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
def hit(o,d,r):c=o-T_;B=(c*d).sum(-1);q=B*B-(c*c).sum(-1)+r*r;return np.where(q>0,-B-np.sqrt(np.maximum(q,0)),np.nan)
def castH(P,e,up,lamp):
    L=np.array(g["L"][lamp])+[0,up,0];sx=Wd-1-(P[:,0]+900-235);sy=Hd-P[:,1];d=nrm(fwd+rt*((sx-Wd/2)/Fc)[:,None]+up_*((sy-Hd/2)/Fc)[:,None]);X=pos+d*hit(pos,d,Rr+e)[:,None];r=nrm(X-L);Y=L+r*hit(L,r,Rr)[:,None];c=Y-pos;z=c@fwd;return np.c_[Wd-1-(Wd/2+Fc*(c@rt)/z)+235-900,Hd-(Hd/2+Fc*(c@up_)/z)]
m2=json.load(open("detect/c2_marks.json"));LN={q["label"]:np.array(q["pts"])-[900,0] for q in m2 if q["frame"]==42625 and q["label"].startswith("Line")}
from scipy.optimize import differential_evolution as DE
I2={h:i for i,(c,h) in enumerate(V.L)}
def car(p,f):
    p=np.asarray(p,np.float32)
    u,v=V.field(2*I2[42616]+1,p[:,:1]+900,p[:,1:]);u,v=V.field(2*I2[f],u,v);return np.c_[u-900,v].astype(float)
S2={(t["n"] if t["n"]!="?" else "?%d"%t["line"]):{f:rs(car(np.array(t["pts"])-[900,0],f),16) for f in(42621,42623,42625)} for t in json.load(open("lines.json"))["lines"] if t["view"]=="clip2"}
S2={n:{f:(p if p[0,1]<=p[-1,1] else p[::-1]) for f,p in d.items()} for n,d in S2.items()}
def hh(q):t=np.linspace(0,1,16);return np.maximum(q[0]*(1-t)+q[1]*t+4*t*(1-t)*q[2],0)
if __name__=="__main__":
    f=42625;a=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8);z=2.4;X=(280,330,720,680);u=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=u.copy();k=lambda p:((p-X[:2]+.5)*z).astype(np.int32)
    for n,d in S2.items():cv2.polylines(e,[k(d[f])],0,(60,160,255),1,16);cv2.putText(e,n,tuple(int(v) for v in k(d[f])[-1]),0,.55,(80,255,255),1,16)
    for n,p in LN.items():cv2.polylines(e,[k(p)],0,(240,140,255),2,16)
    cv2.imwrite("nets/chk.png",np.hstack([u,e]));out={}
    for n,p in LN.items():
        O=[]
        for l,d in S2.items():
            P=d[f];ln=np.hypot(*np.diff(P,axis=0).T).sum()
            if ln<30:continue
            for lamp in("near","temporal"):
                def c(q):
                    s=castH(P,hh(q),q[3],lamp)
                    if np.isnan(s).any():return 99.
                    return np.hypot(*(p[:,None]-rs(s,60)[None]).transpose(2,0,1)).min(1).mean()+.05*abs(q[2])+.03*abs(q[3])
                r=DE(c,[(0,6),(0,10),(-2,2),(-3,3)],maxiter=30,popsize=8,seed=0,polish=False);O.append((r.fun,l,lamp,r.x.round(1).tolist()))
        O.sort();out[n]=O;print(n);[print("   lash %-4s lamp %-8s miss %.1f px  top %.1f bottom %.1f bulge %.1f lamp shift %.1f"%(o[1],o[2],o[0],*o[3])) for o in O[:9]]
    json.dump(out,open("detect/c2cast.json","w"))
