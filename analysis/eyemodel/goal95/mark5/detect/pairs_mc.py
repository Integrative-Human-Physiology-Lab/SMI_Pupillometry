# does the tool's stated range contain the true light? 5 pairs in clip 2, click noise 2 px, 60 random cases (same maths as the page)
from pairs_truth import *
rng=np.random.default_rng(0);G=[(d,a,e) for d in(36,90) for a in range(-80,81,4) for e in range(-40,73,4)];hh_=np.arange(.1,9,.15)
def table(P):
    T=np.zeros((len(G),len(P),len(hh_),2),np.float32)
    for i,(d,a,e) in enumerate(G):
        x,y=np.radians([a,e]);g["L"]["x"]=(T_+d*np.array([np.sin(x)*np.cos(y),np.sin(y),-np.cos(x)*np.cos(y)])).tolist()
        for j,p in enumerate(P):T[i,j]=castH(np.repeat([p],len(hh_),0).astype(float),hh_,0,"x")
    return T
for n in(3,5,8):
    ins=[0,0];er=[];w=[]
    P=[(rng.uniform(385,520),0) for _ in range(n)];P=[(x,rng.uniform(440+.55*(x-385),470+.75*(x-385))) for x,_ in P];T=table(P)
    for k in range(60):
        az,el=rng.uniform(-60,-25),rng.uniform(0,40);H=np.clip(1.5+.02*(np.array(P)[:,1]-440)+rng.normal(0,.3,n),.5,5);S=synth(az,el,rng.choice([36,60,90]),P,H,2,k)
        if not np.isfinite(S).all():continue
        m=np.sqrt((np.minimum(np.nan_to_num(np.hypot(*np.moveaxis(T-S[None,:,None],-1,0)),nan=400).min(2),150)**2).mean(1));b=m.min();ok=m<max(3,1.6*b);A=np.array(G)[ok];er.append(np.abs(np.array(G)[m.argmin()][1:]-[az,el]));ins[0]+=A[:,1].min()-4<=az<=A[:,1].max()+4;ins[1]+=A[:,2].min()-4<=el<=A[:,2].max()+4;w.append(np.ptp(A[:,1:],0))
    N=len(er);print(n,"pairs, %d cases: median error sideways/height %s deg, range width %s, truth inside range %d%% / %d%%"%(N,np.median(er,0).round(1),np.median(w,0),100*ins[0]/N,100*ins[1]/N))
