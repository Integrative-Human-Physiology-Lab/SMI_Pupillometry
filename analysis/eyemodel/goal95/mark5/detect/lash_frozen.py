# frozen test: depths, mean shapes, lash list, model, match limit all from frames 50100-56000; scored on 56000-71751
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
s_=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("def run(start=None)")[0];exec(s_)
import strand_set as SS
O2=pickle.load(open("detect/fresh2.pkl","rb"));LD=pickle.load(open("detect/layer_data.pkl","rb"));p3=np.array([[300,400],[700,420],[480,600],[600,520.]]);xx=np.arange(250,650);H2=sorted(O2);N2={};AF={}
OLD=pickle.load(open("detect/strand_em.pkl","rb"))["OUT"]
for h in H2:
    q=O2[h];f=q["f"];M=np.asarray(q["M"],float);x,_=SS.at(f,p3);AF[h]=(np.linalg.lstsq(np.c_[p3-G0["m"],np.ones(4)],np.c_[x,np.ones(4)]@M.T,rcond=None)[0],np.median((np.c_[xx,np.asarray(LD[f]["lid"],float)[250:650],np.ones(400)]@M.T)[:,1]))
for i in range(0,len(H2),12):
    hs=H2[i:i+12];G=dict(m=G0["m"],C=[AF[h][0] for h in hs]);q=place(C,G,[cv2.imread(f"fresh2/{h}.png",0) for h in hs],ini)
    for j,h in enumerate(hs):b=[S.fwd(G,j,c) for c in C];N2[h]=dict(X=[x[j] for x in q["X"]],o=[((x[j]-b_)*n[j]).sum(-1) for x,b_,n in zip(q["X"],b,q["N"])],corr=float(q["corr"][j]),loss=float(q["loss"][j]),gain=q["gain"][j],agree=np.zeros(nS),C=AF[h][0],lid=AF[h][1],cc=O2[h]["cc"])
pickle.dump(dict(D,OUT={**OLD,**N2},ini=ini,clip=F0),open("detect/strand_all.pkl","wb"));print("new frames",len(H2),"match r 10/50/90 %",np.percentile([N2[h]["corr"] for h in H2],[10,50,90]).round(2),flush=True)
g={"__name__":"x"}
for f in("lash3d_long3","lash_modes","lash_modes2","lash_roots","lash_clean"):
    t=open(f"detect/c_{f}.py").read().replace("strand_clean.pkl","strand_all.pkl")
    for a in("lash3d_long3","lash_modes2","lash_modes","lash_roots","lash_clean"):t=t.replace(f"detect/c_{a}.py",f"detect/a_{a}.py")
    open(f"detect/a_{f}.py","w").write(t)
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/a_lash_clean.py").read().split('\nif __name__=="__main__":')[0],g)
L,O,N,HH,ep=g["L"],g["O"],g["N"],np.array(g["H"]),g["ep"];M=g["overlap"](g["C"]);EX=(np.maximum(M,M.T)>=.15)|np.eye(L,dtype=bool);XF,Bz=g["MODELS"]["plate (affine), depth"];BZ=g["BZ"];lstw=g["lstw"];A=np.nonzero(HH<56000)[0];T=np.nonzero(HH>=56000)[0];print("learn on",len(A),"frames, test on",len(T),"frames,",len(np.unique(ep[T])),"moments")
def sc(te,z,s):
    X=np.concatenate([XF(te),N[te]*np.einsum("hpk,hk->hp",Bz,z)[None,...,None]],-1);y=O[te]-np.einsum("hpk,hk->hp",BZ,s);E=np.zeros_like(y)
    for h in range(L):w=~EX[h];q=lstw(X[:,w].reshape(len(te),-1,8),y[:,w].reshape(len(te),-1),np.diag([.3]*6+[1.5]*2));E[:,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
    return np.abs(E)
def flat(tr):
    s=np.zeros((L,3));X=XF(tr)
    for _ in range(8):a=lstw(X.reshape(len(tr),-1,6),(O[tr]-np.einsum("hpk,hk->hp",BZ,s)).reshape(len(tr),-1),.3*np.eye(6));q=O[tr]-np.einsum("thpk,tk->thp",X,a);s=np.stack([lstw(np.broadcast_to(BZ[h],(len(tr),6,3)).reshape(-1,3),q[:,h].ravel(),.5*np.eye(3)) for h in range(L)])
    return s
f=lambda e:"%.2f/%.2f"%(e.mean(),np.median(e))
for nm,tr,te in(("FROZEN: first part -> later part",A,T),("the other way round",T,A)):
    b=g["fitr"](tr,XF,Bz,seeds=3);e=sc(te,b[1],b[2]);e0=sc(te,b[1]*0,flat(tr));r=np.random.default_rng(0);w=[sc(te,b[1][r.permutation(L)],b[2]) for _ in range(40)];print("%s | flat %s | with depth %s | swapped: best mean %.2f, best median %.2f, as good by mean %d of 40 | better with depth %d of %d | lashes under .5 px: %d"%(nm,f(e0),f(e),min(v.mean() for v in w),min(np.median(v) for v in w),sum(v.mean()<=e.mean() for v in w),(e.mean((0,2))<e0.mean((0,2))).sum(),L,(e.mean((0,2))<.5).sum()),flush=True)
a,b=g["fitr"](A,XF,Bz,seeds=3)[1],g["fitr"](T,XF,Bz,seeds=3)[1];Q=g["Q"];W=np.c_[Q.reshape(-1,2),np.ones(L*6)];de=lambda z:(lambda v:v-W@np.linalg.lstsq(W,v,rcond=None)[0])(np.einsum("hpk,hk->hp",Bz,z).ravel());print("depths of the two parts of the recording, tilt out: r %.2f (sign free)"%abs(np.corrcoef(de(a),de(b))[0,1]));print("DONE")
