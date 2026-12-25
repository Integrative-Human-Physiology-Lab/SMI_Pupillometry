"""Why do other lid poses agree so badly with f531 after the smooth warp? (1) is the inverse map right, (2) are the warps reproducible between fits, (3) can ANY smooth warp line the
curves up: curve ICP (aligned nearest curve, robust, cubic -> 150 px spline), FITTED ON HALF of the T curves, scored on the other half. Control: the same ICP started from a wrong place
(T shifted along the lid), which measures how much a flexible warp can match by chance. T and even-block stacks only."""
from gc_gain import *
B={k:pickle.load(open(OUT+f"ba_{k}.pkl","rb")) for k in ("ev2T","ev4T","ev6T","ev2","ev4","ev6")}; ref=[c for c in traces("T")[0] if c["alpha"]>=.15]; pos=np.concatenate([c["P"] for c in ref]); tn=np.concatenate([c["t"] for c in ref]); half=np.concatenate([np.full(c["len"],i%2) for i,c in enumerate(ref)]); res=np.concatenate([c["res"] for c in ref])
gx,gy=np.meshgrid(np.arange(150,1300,100.),np.arange(60,480,60.)); G=np.stack([gx.ravel(),gy.ravel()],1)
def spl(q,kn=150.):
    def b(x,m): i=np.floor(x).astype(int).clip(0,m-4); f=x-i; w=np.stack([(1-f)**3/6,(3*f**3-6*f**2+4)/6,(-3*f**3+3*f**2+3*f+1)/6,f**3/6],1); M=np.zeros((len(x),m)); [np.put_along_axis(M,(i+k)[:,None],w[:,k:k+1],1) for k in range(4)]; return M
    X,Y=b(q[:,0].clip(0,1450)/kn,13),b(q[:,1].clip(0,599)/kn,8); return (X[:,:,None]*Y[:,None,:]).reshape(len(q),-1)
def near(p,t,cv):
    tr=cKDTree(cv["P"]); d,k=tr.query(p,k=12); al=np.abs((cv["T"][k]*t[:,None]).sum(2))>COS; d=np.where(al,d,1e9); j=d.argmin(1); return d[np.arange(len(p)),j],k[np.arange(len(p)),j]
def tn_w(t,p,f): q=f(p+t)-f(p-t); return q/np.linalg.norm(q,axis=1,keepdims=True)
def icp(cv,c0,fit):
    f0=lambda p:p+PB(p)@c0; W=np.zeros((13*8,2)); a=np.zeros((8,2)); f=lambda p:f0(p)+PB(p)@a+spl(p)@W
    for it,(R,s) in enumerate([(25,0)]*6+[(15,0)]*6+[(10,0)]*6+[(8,1)]*6+[(5,1)]*10):
        p=pos[fit]; t=tn[fit]; q=f(p); tq=tn_w(t,p,f); d,k=near(q,tq,cv); ok=d<R; n=np.stack([-cv["T"][k][:,1],cv["T"][k][:,0]],1); e=((cv["P"][k]-q)*n).sum(1); w=ok/(1+(d/(R/3))**2); A0=spl(p) if s else PB(p); A=np.c_[A0*n[:,:1],A0*n[:,1:]]; lam=3. if s else 1.; x=np.linalg.solve((A*w[:,None]).T@A+lam*np.eye(A.shape[1]),(A*w[:,None]).T@e); x=x.reshape(2,-1).T
        if s: W=W+x
        else: a=a+x
    return f
def cov(cv,f,m): q=f(pos[m]); d,_=near(q,tn_w(tn[m],pos[m],f),cv); return float((d<=3).mean()),float((d<=1).mean()),float(np.median(d[d<=3])) if (d<=3).any() else np.nan
rows=[]
for b in (2,4,6):
    for v in B[f"ev{b}T"]["views"]:
        if not v["held"]: continue
        al=[c for c in traces("M"+v["nm"])[1] if not c["hug"] and c["med"]>=2]; cv=dict(P=np.concatenate([c["P"] for c in al]),T=np.concatenate([c["t"] for c in al])); c0=v["c"]; q=G+PB(G)@c0; ie=np.abs(inv(q,c0)-G).max(); oth=[w["c"] for k in ("ev2","ev4","ev6") for w in B[k]["views"] if w["nm"]==v["nm"]]; dis=np.median([np.linalg.norm(PB(pos)@(o-c0),axis=1).mean() for o in oth]); f0=lambda p:p+PB(p)@c0
        al_=np.ones(len(pos),bool); r=dict(nm=v["nm"],h=c0[0,1],inv=ie,dis=dis,ph=cov(cv,f0,al_)); r["icp_fit"]=[];r["icp"]=[];r["null"]=[]
        for h in (0,1):
            f=icp(cv,c0,half==h); r["icp_fit"].append(cov(cv,f,half==h)); r["icp"].append(cov(cv,f,half!=h))
            for dx in (-85,-45,45,85): c1=c0.copy(); c1[0,0]+=dx; f=icp(cv,c1,half==h); r["null"].append(cov(cv,f,half!=h))
        m=lambda k:np.mean(r[k],0); print(f"M{r['nm']} height {r['h']:6.0f} | inverse error {r['inv']:.3f} px | warps of two fits differ {r['dis']:5.1f} px | any-curve cover (3 px): photometric warp {100*r['ph'][0]:3.0f} % | curve-refined: fitted half {100*m('icp_fit')[0]:3.0f}, OTHER half {100*m('icp')[0]:3.0f} % (1 px {100*m('icp')[1]:.0f}) | wrong start {100*m('null')[0]:3.0f} % (best {100*max(x[0] for x in r['null']):.0f})",flush=True); rows.append(r)
g=lambda k:np.mean([np.mean(r[k],0)[0] for r in rows]); print(f"MEAN photometric {100*np.mean([r['ph'][0] for r in rows]):.0f} % | refined other half {100*g('icp'):.0f} % | wrong start {100*g('null'):.0f} %")
for t in ("H1",): al=[c for c in traces(t)[1] if not c["hug"] and c["med"]>=2]; cv=dict(P=np.concatenate([c["P"] for c in al]),T=np.concatenate([c["t"] for c in al])); print("same-pose reference (T vs H1, no fitting):",cov(cv,lambda p:p,np.ones(len(pos),bool)))
json.dump([{k:(np.asarray(v).tolist() if not isinstance(v,str) else v) for k,v in r.items()} for r in rows],open(OUT+"whypose.json","w"),indent=1)
