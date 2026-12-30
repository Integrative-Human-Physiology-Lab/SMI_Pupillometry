# every view of the marking page: does it tell a lash from the spot beside it? 22 confirmed lashes, clip 1 (19 frames). colours -> one number by a linear rule learnt on half of the lashes, tested on the other half, both ways
import sys,os,pickle,json,numpy as np,cv2,warnings;warnings.filterwarnings("ignore");sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import views as V
from concurrent.futures import ThreadPoolExecutor
X=[np.asarray(x,float) for x in pickle.load(open("detect/strand_em.pkl","rb"))["clip"]["X"]];F=[int(f) for f in pickle.load(open("detect/strand_all.pkl","rb"))["G0"]["F"]]
def auc(p,n):a=np.r_[p,n];o=np.argsort(np.argsort(a,kind="stable"))+1.;return (o[:len(p)].sum()-len(p)*(len(p)+1)/2)/len(p)/len(n)
G=[]   # lash, frame, kind (1 lash, 0 beside, 2/3 control pair: both beside), x, y
D_=[np.concatenate([x[t] for x in X]) for t in range(len(F))]
for i,x in enumerate(X):
    for t in range(len(F)):
        a=x[t][::4];T=np.gradient(a,axis=0);T/=np.hypot(*T.T)[:,None]+1e-9;n=np.c_[-T[:,1],T[:,0]]
        for s in(-1,1):
            for d,k in((0,1),(6,0)):
                q=a+s*d*n
                for w,z in enumerate(q):
                    if d and np.hypot(*(D_[t]-z).T).min()<4.5:continue
                    G.append((i,t,k,z[0],z[1],w))
G=np.array(G);print("points on lash %d, beside %d"%((G[:,2]==1).sum(),(G[:,2]==0).sum()))
def feat(k):
    o=np.full((len(G),3),np.nan,np.float32)
    for t,f in enumerate(F):
        V.png(k,f);I=cv2.imread(f"v/{k}/{f}.png") if k!="raw" else cv2.imread(f"f/{f}.png")
        if I is None:return None
        s=G[:,1]==t;o[s]=cv2.remap(cv2.GaussianBlur(I.astype(np.float32),(0,0),.6),G[s,3].astype(np.float32)[None],G[s,4].astype(np.float32)[None],1)[0]
    return o
def score(A):
    A=np.c_[A,A**2/255.];A=(A-A.mean(0))/(A.std(0)+1e-6);r=[]
    for h in(0,1):
        tr=G[:,0]%2==h;te=~tr;p=tr&(G[:,2]==1);n=tr&(G[:,2]==0);S=np.cov(A[p].T)+np.cov(A[n].T)+.05*np.eye(A.shape[1]);w=np.linalg.solve(S,A[p].mean(0)-A[n].mean(0));z=A@w;r.append([auc(z[te&(G[:,0]==i)&(G[:,2]==1)],z[te&(G[:,0]==i)&(G[:,2]==0)]) for i in range(len(X)) if te[G[:,0]==i][0] and (G[(G[:,0]==i),2]==0).sum()>20])
    r=np.concatenate(r);return r.mean(),(r<.6).sum(),len(r)
NM={q[0]:(q[1],q[2]) for q in V.LIST};KS=[q[0] for q in V.LIST]
if "raw" not in KS:KS=["raw"]+KS
with ThreadPoolExecutor(4) as ex:FT=dict(zip(KS,ex.map(feat,KS)))
O=[]
for k in KS:
    if FT[k] is None:print("no picture",k);continue
    a,b,c=score(FT[k]);ad=score(np.c_[FT["raw"],FT[k]])[0];O.append((k,NM.get(k,("Raw",""))[0],a,int(b),c,ad))
O.sort(key=lambda q:-q[2])
for o in O:print("%-12s %-32s lash against beside %.2f, lashes it misses %d of %d | with raw %.2f"%o)
OWN=["raw","local","log","flat","hp","mid","ridge","ridgew","orient","hat","bright","grad","loggrad","sharp","deconv","event","events","still","moved","lidmed","lidres","who","rgb","flow","bgmax","dark","dmin","deep","contour","lidstd"]
OWN=[k for k in OWN if FT.get(k) is not None];STAT=["raw","local","log","flat","hp","mid","ridge","ridgew","orient","hat","bright","grad","loggrad","sharp","deconv","deep","contour"];MOV=[k for k in OWN if k not in STAT]
TOP=["raw","orient","ridgew","hp","ridge","hat"]
CB={}
for nm,q in(("picture views only (no networks, nothing drawn)",OWN),("still-picture views",[k for k in STAT if k in OWN]),("movement views",MOV),("six best still-picture views",TOP),("six best + movement views",TOP+MOV),("all but drawn lines",[k for k in KS if FT[k] is not None and k!="clumplines"])):
    CB[nm]=[float(v) for v in score(np.concatenate([FT[k] for k in q],1))];print("%-50s n %d  %.3f, misses %d"%(nm,len(q),*CB[nm][:2]))
json.dump(dict(rows=[(a,b,float(c),d,e,float(f)) for a,b,c,d,e,f in O],comb=CB,desc={k:NM.get(k,("Raw","The camera picture"))[1] for k in KS}),open("detect/view_scores.json","w"))
