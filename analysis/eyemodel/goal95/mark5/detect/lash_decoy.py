# every line of the list tested on its own against decoys (real lines copied 5-12 px aside, > 3 px from every line, same directions). all drawn and fitted TOGETHER: darkness/shape learned in clip 1, then placed in 60 later frames. value of a line = how much worse the picture within 4 px of it gets when it alone is taken out
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("us=[np.linspace")[0])
from scipy.spatial import cKDTree
S_=[np.asarray(x[::2],np.float32) for x in pickle.load(open("detect/lash_set.pkl","rb"))["S"]];r=np.random.default_rng(0);allp=np.concatenate(S_);t=cKDTree(allp);DE=[]
for k in r.permutation(np.repeat(np.arange(len(S_)),6)):
    x=S_[k];n=np.gradient(x,axis=0);n/=np.maximum(np.hypot(*n.T),1e-6)[:,None];y=x+r.choice([-1,1])*r.uniform(5,12)*np.c_[-n[:,1],n[:,0]]
    if (t.query(y)[0]>3).mean()>.8 and (not DE or (cKDTree(np.concatenate(DE)).query(y)[0]>3).mean()>.8):DE.append(y.astype(np.float32))
    if len(DE)>=30:break
CC=S_+DE;n0=len(S_);print("lines %d, decoys %d (lengths %s)"%(n0,len(DE),sorted(2*len(d) for d in DE)),flush=True)
OA=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];HG=[h for h in sorted(OA) if OA[h]["corr"]>=.7];hs_=sorted(int(h) for h in np.random.default_rng(0).permutation(HG)[:60]);IMG={h:cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0) for h in hs_}
F=fit(CC,G0,Ic,reg=(0.,.05));ini2={k:np.array(F[k]) for k in("st","sg","dp")};R=8;gy,gx=np.mgrid[-R:R+1,-R:R+1];VAL=[];co=[];XX={}
def spl(X,dp,sg,sh):   # one line drawn, as in place()
    n=len(X);u=np.linspace(0,1,n)*6.999;d=np.log1p(np.exp(np.interp(u,np.arange(8),dp)));sv=float(np.clip(np.exp(sg),1,5));I=np.zeros(sh,np.float32);c=X.round().astype(int)
    e=np.exp(-((c[:,0,None,None]+gx-X[:,0,None,None])**2+(c[:,1,None,None]+gy-X[:,1,None,None])**2)/2/sv**2)*(d*2/(sv*2.5066))[:,None,None];yy=(c[:,1,None,None]+gy);xx=(c[:,0,None,None]+gx);ok=(yy>=0)&(yy<sh[0])&(xx>=0)&(xx<sh[1]);np.add.at(I,(yy[ok],xx[ok]),e[ok]);return -(I-cv2.GaussianBlur(I,(0,0),12))
for i in range(0,60,6):
    hs=hs_[i:i+6];q=place(CC,dict(m=G0["m"],C=[OA[h]["C"] for h in hs]),[IMG[h] for h in hs],ini2);co+=q["corr"].tolist()
    for j,h in enumerate(hs):
        Y=prep(IMG[h]);X=[x[j] for x in q["X"]];g_=np.exp(np.asarray(q["gain"][j]));L_=[spl(x,ini2["dp"][k],ini2["sg"][k],Y.shape)*g_[k] for k,x in enumerate(X)];T=np.sum(L_,0);v=[]
        for k,x in enumerate(X):
            m=np.zeros(Y.shape,np.uint8);cv2.polylines(m,[x.round().astype(np.int32)],False,1,9);m=m>0;a=Y[m]-T[m];b=a+L_[k][m];v.append((b.var()-a.var())/Y[m].var())
        VAL.append(v);XX[h]=X
    print(i,flush=True)
V=np.array(VAL);md=np.median(V,0);D_=md[n0:];th=float(np.quantile(D_,.9));keep=np.nonzero(md[:n0]>th)[0]
print("picture match %.3f | value of a line, median: real %.3f, decoys %.3f (90 %% of decoys below %.3f)"%(np.median(co),np.median(md[:n0]),np.median(D_),th));print("lines above 90 %% of the decoys: %d of %d; above ALL decoys: %d"%(len(keep),n0,(md[:n0]>D_.max()).sum()))
print("weak:",[(int(k),2*len(S_[k]),round(float(md[k]),3)) for k in range(n0) if md[k]<=th]);print("decoys sorted",np.sort(D_).round(3).tolist())
pickle.dump(dict(C=CC,n0=n0,ini=ini2,V=V,keep=keep,th=th,X=XX,hs=hs_,corr=co),open("detect/lash_decoy.pkl","wb"));print("DECOYDONE")
