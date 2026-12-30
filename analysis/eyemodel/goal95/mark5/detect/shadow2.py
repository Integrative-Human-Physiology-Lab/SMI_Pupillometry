# Shadow test with the whole lashes. Fit heights + light on ONE lid position, score on the OTHER (never seen). Controls: lashes mirrored, and lashes moved sideways. A light only counts if the real lashes beat every control on the unseen position.
import sys,time,warnings;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");warnings.filterwarnings("ignore")
from shadow_engine import *
import shadow_engine as E
from scipy.optimize import differential_evolution as DE
from multiprocessing import Pool
cv2.setNumThreads(1);HR=json.load(open("detect/hairs.json"))
POS={"low":["42613","42615","42617","42619"],"high":["42621","42622","42623","42625"]}
KEEP=[f"s{i}" for i in(1,2,3,7,8,10,12,13)]       # strands the whole lashes do not replace
def geo(f):
    K=[np.array(HR[f][h][1]) for h in "ABC"]+[np.array(HR[f]["C"][3])]+[np.array(KB[f][k]) for k in KEEP if k in KB[f]]
    return K,[np.array(HR[f]["D"][3]),np.array(HR[f]["E"][3]),np.array(HR[f]["F"][1])]
LN={f:geo(f) for F in POS.values() for f in F}
def ctl(kind):
    for f,(K,T) in LN.items():
        m=np.vstack(K+T)[:,0].mean()
        for L in(K,T):
            for i,q in enumerate(L):
                L[i]=np.c_[2*m-q[:,0],q[:,1]] if kind=="mirror" else q+[float(kind),0] if kind!="real" else q
        b=np.vstack(K if kind=="real" else K);BK[f]=np.vstack([q for q in K]);BT[f]=np.vstack(T)
def Ld(az,el):a,e=np.radians(az),np.radians(el);return T_+200*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def total(x,F,who,light):
    hk,ht=x[:4],x[4:8];L=Ld(x[8],x[9]) if light=="free" else LAMP[light]+np.array([0,x[8],0]);s=[]
    for f in F:
        K,T=LN[f];l=([cast(q,hf(uv(q,BK[f]),hk),L) for q in K] if "K" in who else [])+([cast(q,hf(uv(q,BT[f]),ht),L) for q in T] if "T" in who else []);s.append(cor(f,hmap(f,l)))
    return float(np.mean(s))
def prep():
    # masks from the REAL full-length lashes, for every control alike, so no lash pixel can count as shadow
    for f,(K,T) in LN.items():
        I=im(f);b=np.zeros((1080,960),np.uint8)
        for q in K+T+[np.array(HR[f][h][3]) for h in "ABDE"]:cv2.polylines(b,[(q-[900,0]).astype(np.int32)],False,1,15)
        k=b[I["y0"]:800,240:710]>0;I["ok"]=I["ok"]&~k
def job(a):
    who,light,fit,kind,seed=a;prep();ctl(kind);H=[(.8,5),(.8,8),(-2,2),(-1.5,1.5)];B=H*2+([(-65,65),(-25,50)] if light=="free" else [(-6,20)])
    r=DE(lambda x:-total(x,POS[fit],who,light)+.004*(abs(x[2:4]).sum()+abs(x[6:8]).sum()),B,popsize=7,maxiter=40,seed=seed,polish=False,tol=1e-6);o="high" if fit=="low" else "low"
    return dict(who=who,light=light,fit=fit,kind=kind,seed=seed,s=total(r.x,POS[fit],who,light),u=total(r.x,POS[o],who,light),x=r.x.tolist())
if __name__=="__main__":
    J=[(w,l,p,k,1) for w,ls in(("T",("free","far")),("KT",("free","far"))) for l in ls for p in POS for k in("real","mirror","-45","45")];R=[];t=time.time()
    with Pool(3,maxtasksperchild=1) as P_:
        for r in P_.imap(job,J,chunksize=1):
            R.append(r);print("%-2s %-4s fit %-4s %-6s fitted %.3f UNSEEN %.3f |"%(r["who"],r["light"],r["fit"],r["kind"],r["s"],r["u"]),np.round(r["x"],1).tolist(),"%.0f s"%(time.time()-t),flush=True);json.dump(R,open("detect/shadow2.json","w"))
