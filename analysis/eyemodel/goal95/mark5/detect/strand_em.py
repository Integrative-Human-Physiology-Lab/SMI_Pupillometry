# Xu 2014 sec. 5 our way: place -> learn 3D -> place again STARTING from the 3D prediction (no pull towards it) -> per frame keep the placement whose drawn picture fits the video better. prediction for a frame: depths from other moments, turn from the other lashes
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_long2.py").read().split('\nif __name__=="__main__":')[0]
src=src.replace("lam=(.02,.05,.02),margin=45):","lam=(.02,.05,.02),margin=45,mv0=None):").replace("mv=torch.zeros(T,nS,3,device=dev,requires_grad=True)","mv=torch.zeros(T,nS,3,device=dev) if mv0 is None else torch.as_tensor(mv0,device=dev).float();mv.requires_grad_(True)").replace("c=corr(I,Y0,M).cpu().numpy();","c=corr(I,Y0,M).cpu().numpy();r_=(I-Y0)*M;r_=r_-(r_.sum((1,2),keepdim=True)/M.sum((1,2),keepdim=True))*M;ls=((.0064*((1+(r_/.08)**2).sqrt()-1)).sum((1,2))/M.sum((1,2))*1000).cpu().numpy();").replace("corr=c)","corr=c,loss=ls)")
assert src.count("mv0")>=3 and "loss=ls" in src
exec(src)
import subprocess,os
D=pickle.load(open("detect/strand_clean.pkl","rb"));C,G0=D["C"],D["G0"];Ic=[cv2.imread(f"f/{f}.png",0) for f in G0["F"]];F0=fit(C,G0,Ic,reg=(0.,.05));ini={k:F0[k] for k in("st","sg","dp")};OUT=D["OUT"];H=sorted(OUT);IM={h:cv2.imread(f"fresh/{h}.png",0) for h in H};nS=len(C)
us=[np.linspace(-1,1,len(c)) for c in C];fac=[min(len(c)/50,1.) for c in C];bas=[np.stack([np.ones_like(u),u,(u*u-1/3)*f],-1) for u,f in zip(us,fac)];stc=[np.interp((u+1)/2*7,np.arange(8),ini["st"][i]) for i,u in enumerate(us)]
def run(start=None):
    R={}
    for i in range(0,len(H),12):
        hs=H[i:i+12];G=dict(m=G0["m"],C=[OUT[h]["C"] for h in hs]);kw={}
        if start is not None:kw=dict(sched=(1.,),s1=1,mv0=np.stack([start[h] for h in hs]))
        q=place(C,G,[IM[h] for h in hs],ini,**kw);
        for j,h in enumerate(hs):
            b=[S.fwd(G,j,c) for c in C];R[h]=dict(OUT[h],X=[x[j] for x in q["X"]],o=[((x[j]-b_)*n[j]).sum(-1) for x,b_,n in zip(q["X"],b,q["N"])],corr=float(q["corr"][j]),loss=float(q["loss"][j]),gain=q["gain"][j],agree=np.zeros(nS))
    return R
PRED='''
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/c_lash_clean.py").read().split('\\nif __name__=="__main__":')[0].replace("strand_clean.pkl","strand_em.pkl"))
M=overlap(C);EX=(np.maximum(M,M.T)>=.15)|np.eye(L,dtype=bool)
'''
def score_and_predict(tag):   # in its own process space (names collide)
    g={"__name__":"x"};old=sys.argv;sys.argv=["x","-1"]
    for f in("c_lash3d_long3","c_lash_modes","c_lash_modes2","c_lash_roots","c_lash_clean"):
        t=open(f"detect/{f}.py").read().replace("strand_clean.pkl","strand_em.pkl")
        for a in("c_lash3d_long3","c_lash_modes2","c_lash_modes","c_lash_roots","c_lash_clean"):t=t.replace(f"detect/{a}.py",f"detect/e{a[1:]}.py")
        t=t.replace('sys.argv=["x",".7"]','sys.argv=["x","-1"]');open(f"detect/e{f[1:]}.py","w").write(t)
    exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/e_lash_clean.py").read().split('\nif __name__=="__main__":')[0],g);np_=np;L=g["L"];M=g["overlap"](g["C"]);EX=(np.maximum(M,M.T)>=.15)|np.eye(L,dtype=bool);good=np.array([OUT_[h]["corr"]>=.7 for h in g["H"]])
    XF,Bz=g["MODELS"]["plate (affine), depth"];ue=np.unique(g["ep"]);p=np.random.default_rng(0).permutation(len(ue));F=[np.isin(g["ep"],ue[p[i::7]]) for i in range(7)];O=g["O"];P=np.zeros_like(O);W=np.zeros_like(O)
    for te in F:
        tr=np.nonzero(~te&good)[0];ti=np.nonzero(te)[0];b=g["fitr"](tr,XF,Bz,seeds=2)
        for zz,T_ in((b[1],P),(b[1][np.random.default_rng(3).permutation(L)],W)):
            X=np.concatenate([XF(ti),g["N"][ti]*np.einsum("hpk,hk->hp",Bz,zz)[None,...,None]],-1);y=O[ti]-np.einsum("hpk,hk->hp",g["BZ"],b[2])
            for h in range(L):w=~EX[h];q=g["lstw"](X[:,w].reshape(len(ti),-1,8),y[:,w].reshape(len(ti),-1),np.diag([.3]*6+[1.5]*2));T_[ti,h]=np.einsum("tpk,tk->tp",X[:,h],q)+(g["BZ"][h]@b[2][h])[None]
    e=np.abs(O-P)[good];w=np.abs(O-W)[good];print("%s: frames with match >= .7: %d | held-out px mean %.2f median %.2f | depths swapped %.2f %.2f | lashes under .5 px mean: %d of %d"%(tag,good.sum(),e.mean(),np.median(e),w.mean(),np.median(w),(e.mean((0,2))<.5).sum(),L),flush=True);sys.argv=old
    st={}
    for t,h in enumerate(g["H"]):
        m=[]
        for i in range(L):u6=us[i][g["kk"][i]];pr=np.interp(us[i],u6,P[t,i]);pr=np.where(us[i]<u6[0],P[t,i,0],np.where(us[i]>u6[-1],P[t,i,-1],pr));m.append(np.linalg.lstsq(bas[i],pr-stc[i],rcond=None)[0])
        st[h]=np.array(m)
    return st
t0=time.time();OUT_=run();cl=lambda:pickle.dump(dict(D,OUT=OUT_,ini=ini,clip=F0),open("detect/strand_em.pkl","wb"));cl();print("22 lashes placed again: match r median %.2f, %.0f s"%(np.median([OUT_[h]["corr"] for h in H]),time.time()-t0),flush=True);st=score_and_predict("round 0")
for k in range(1,5):
    N_=run(st);n=0;dl=[]
    for h in H:
        dl.append(OUT_[h]["loss"]-N_[h]["loss"])
        if N_[h]["loss"]<OUT_[h]["loss"]:OUT_[h]=N_[h];n+=1
    cl();print("round %d: start from the 3D prediction fits the video better in %d of %d frames (median gain %.4f of %.3f)"%(k,n,len(H),np.median(dl),np.median([OUT_[h]["loss"] for h in H])),flush=True);st=score_and_predict("round %d"%k)
print("DONE")
