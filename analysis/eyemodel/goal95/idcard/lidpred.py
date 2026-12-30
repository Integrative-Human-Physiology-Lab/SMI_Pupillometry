"""prediction alone (Valentin 2026-12-29: "start with the lash moving on the prediction alone...needs to make sense based on the lid and eye motion").
input: the lash lines of the lowest-lid frame + the measured lid line of any other frame. the lashes of that frame are never looked at.
models: ride (stays put on the lid line) | sheet (whole picture moves with the lid) | hinge (stiff 3D rod on a lid turning about the eye centre; how far lashes stand out toward the camera varies smoothly along the lid) | hinge+slide | flat (slide, turn, stretch as smooth functions of lid travel, no physics).
few shared numbers, learned on three blinks, tested on the fourth. score: share of predicted curve on lines found separately in that frame, against the same curves moved sideways."""
import lash_strip as S,numpy as np,cv2,pickle,sys
from scipy.optimize import differential_evolution as DE
from concurrent.futures import ProcessPoolExecutor
K=S.K;LOW={0:30,1:21,2:49,4:35};FF={c:[f for q,f in S.FR if q==c] for c in LOW};NB=12;Q4=4
LN={f:K.base(f)[0][:,1] for c in LOW for f in FF[c]}      # smoothed lid line y(x)
EXT={f:np.polyfit(np.arange(787),LN[f],2) for f in LN}
def yl(f,x):return np.where((x>=0)&(x<=786),np.interp(x,np.arange(787),LN[f]),np.polyval(np.polyfit(np.arange(787),LN[f],1),x))
def maps(f):       # closeness to a line of the same direction, 12 directions, quarter size
    M=np.full((NB,270,197),255,np.uint8)
    for c in S.C[f]:
        p=S.resamp(c["pts"]);t=np.gradient(p,axis=0);b=((np.arctan2(t[:,1],t[:,0])%np.pi)/np.pi*NB).astype(int)%NB
        for i in range(len(p)-1):
            for o in(-1,0,1):cv2.line(M[(b[i]+o)%NB],tuple(int(v) for v in np.round(p[i]/Q4)),tuple(int(v) for v in np.round(p[i+1]/Q4)),0,1)
    D=np.stack([cv2.distanceTransform(m,cv2.DIST_L2,5)*Q4 for m in M]);return np.exp(-D**2/(2*7.**2)).astype(np.float32)
def lashes(c):     # curves of the lowest-lid frame, root carried to the lid line
    f=FF[c][LOW[c]];R=[]
    for k in S.C[f]:
        p=S.resamp(k["pts"] if k["uv"][0,1]<=k["uv"][-1,1] and np.allclose(k["pts"][0],k["pts"][0]) else k["pts"]);p=p if p[0,1]-yl(f,p[0,0])<=p[-1,1]-yl(f,p[-1,0]) else p[::-1]
        t=p[4]-p[0];t/=np.hypot(*t)+1e-9;s=np.linspace(0,160,81);q=p[0]-t*s[:,None];h=q[:,1]-yl(f,q[:,0]);i=np.where(h<=0)[0];r=q[i[0]] if len(i) else np.array([p[0,0],float(yl(f,p[0,0]))]);R.append((p,r))
    return np.array([a for a,_ in R]),np.array([b for _,b in R])
def predict(model,z,f0,f1,P,r):   # P (n,NS,2) curves, r (n,2) roots -> curves in f1
    u=(r[:,0]-393)/393.;d=P-r[:,None]
    y0=yl(f0,r[:,0]);dy=yl(f1,r[:,0])-y0
    if model=="sheet":return P+np.array([0,1.])*dy.mean()
    if model=="ride":
        s0=np.arctan(np.gradient(LN[f0]))[np.clip(r[:,0],0,786).astype(int)];s1=np.arctan(np.gradient(LN[f1]))[np.clip(r[:,0],0,786).astype(int)];a=(s1-s0);c,s=np.cos(a)[:,None],np.sin(a)[:,None];return np.stack([r[:,0][:,None]+c*d[...,0]-s*d[...,1],yl(f1,r[:,0])[:,None]+s*d[...,0]+c*d[...,1]],-1)
    if model=="flat":
        h=(dy/300.);x=r[:,0]+300*(z[0]*h+z[1]*h*h+z[2]*h*u);a=z[3]*h+z[4]*h*h+z[5]*h*u+z[6]*h*h*u;e=np.exp(z[7]*h+z[8]*h*h+z[9]*h*u);c,s=(np.cos(a)*e)[:,None],(np.sin(a)*e)[:,None];return np.stack([x[:,None]+c*d[...,0]-s*d[...,1],yl(f1,x)[:,None]+s*d[...,0]+c*d[...,1]],-1)
    yc,R,al,k0,k1,k2,c0,c1=z[:8];sl=z[8:] if model=="hinge+slide" else (0,0,0)
    ca,sa=np.cos(al),np.sin(al);rot=lambda v:np.stack([ca*v[...,0]+sa*v[...,1],-sa*v[...,0]+ca*v[...,1]],-1);inv=lambda v:np.stack([ca*v[...,0]-sa*v[...,1],sa*v[...,0]+ca*v[...,1]],-1);C=np.array([393.,yc])
    q0=rot(r-C);ph=lambda y:np.arcsin(np.clip(y/R,-.985,.985));p0=ph(q0[:,1]);x=r[:,0].copy()
    # follow the root: along the turn its own axis coordinate stays (plus slide); solve for the point on the new lid line
    h=dy/300.;tgt=q0[:,0]+300*(sl[0]*h+sl[1]*h*h+sl[2]*h*u)
    for _ in range(6):n=np.stack([x,yl(f1,x)],-1);x=x+(tgt-rot(n-C)[:,0])/ca
    n=np.stack([x,yl(f1,x)],-1);D=ph(rot(n-C)[:,1])-p0;e=rot(d);s=np.hypot(d[...,0],d[...,1]);dz=(k0+k1*u+k2*u*u)[:,None]*s+(c0+c1*u)[:,None]*s*s/100.
    # turning by D about the axis: y' = y cos D + z sin D (D>0 = down)
    return inv(np.stack([e[...,0],e[...,1]*np.cos(D)[:,None]+dz*np.sin(D)[:,None]],-1))+n[:,None]
BND={"hinge":[(300,1000),(450,1100),(-.35,.35)]+[(-2.5,2.5)]*3+[(-1.5,1.5)]*2}
BND["hinge+slide"]=BND["hinge"]+[(-.5,.5),(-.5,.5),(-.5,.5)];BND["flat"]=[(-.5,.5)]*3+[(-1.,1.)]*4+[(-.8,.8)]*3
SH=np.array([-36,-28,-20,20,28,36.])
def val(M,Q,sh=0):
    t=np.gradient(Q,axis=1);b=((np.arctan2(t[...,1],t[...,0])%np.pi)/np.pi*NB).astype(int)%NB;x=np.round((Q[...,0]+sh)/Q4).astype(int);y=np.round(Q[...,1]/Q4).astype(int);k=(x>=0)&(x<197)&(y>=0)&(y<270);v=np.where(k,M[b,np.clip(y,0,269),np.clip(x,0,196)],0);return v.sum()/max(k.sum(),Q.shape[0]*4)
_m={}
def fit(a):
    model,test,seed=a;tr=[c for c in LOW if c!=test];J=[]
    for c in tr:
        P,r=lashes(c);t=LOW[c]
        for i,f in enumerate(FF[c]):
            if i!=t and abs(i-t)<=10:J.append((FF[c][t],f,P,r,maps(f)))
    pr=np.zeros(len(BND[model]));
    def cost(z):return -np.mean([val(M,q:=predict(model,z,f0,f1,P,r))-np.mean([val(M,q,s) for s in SH[1:5:1]]) for f0,f1,P,r,M in J])+.004*np.mean((z[3:]/np.array([b[1] for b in BND[model]])[3:])**2)
    o=DE(cost,BND[model],popsize=9,maxiter=110,seed=seed,tol=1e-6,polish=False);return model,test,seed,o.x,o.fun
def curves(model,z,c):
    P,r=lashes(c);f0=FF[c][LOW[c]];return {f:predict(model,z,f0,f,P,r) for f in FF[c]}
def table(G,c):    # {frame: curves} -> by distance: on a line, sideways
    g={}
    for i,f in enumerate(FF[c]):
        d=abs(i-LOW[c])
        if not d:continue
        b=0 if d<=1 else 1 if d<=3 else 2 if d<=6 else 3 if d<=10 else 4;Q=[K.touv(f,q) for q in G[f]];g.setdefault(b,[]).append((S.online(f,Q).mean(),np.mean([S.online(f,Q,s).mean() for s in SH])))
    return {b:np.mean(v,0) for b,v in g.items()}
if __name__=="__main__":
    A=[(m,c,s) for m in BND for c in LOW for s in(0,1)]
    with ProcessPoolExecutor(11) as ex:RR=list(ex.map(fit,A))
    best={}
    for m,c,s,x,v in RR:
        if (m,c) not in best or v<best[m,c][1]:best[m,c]=(x,v)
    pickle.dump(best,open(K.OUT+"lidpred.pkl","wb"));N=["1","2-3","4-6","7-10","11+"]
    BP={q[0]:q[3] for q in pickle.load(open(K.OUT+"band.pkl","rb")) if q[2]}
    print("tested on the blink left out. on a line (sideways), frames from the lowest lid")
    for m in("sheet","ride","hinge","hinge+slide","flat","SEARCH in the picture (whole band)"):
        T={}
        for c in LOW:
            G={f:np.array([K.toxy(f,q) for q in BP[c][f][0]]) for f in FF[c]} if m[:2]=="SE" else curves(m,best[m,c][0] if m in BND else None,c)
            for b,v in table(G,c).items():T.setdefault(b,[]).append(v)
        print("%-36s"%m," | ".join("%s: %.2f (%.2f)"%(N[b],*np.mean(T[b],0)) for b in sorted(T)),flush=True)
    for m in BND:
        print("\n",m)
        for c in LOW:t=table(curves(m,best[m,c][0],c),c);print("  left out clip",c+1,"fit",[round(-v,3) for M,C,s,x,v in RR if (M,C)==(m,c)]," ".join("%s: %.2f (%.2f)"%(N[b],*t[b]) for b in sorted(t)),"numbers",np.round(best[m,c][0],2).tolist())
    print("LIDDONE")
