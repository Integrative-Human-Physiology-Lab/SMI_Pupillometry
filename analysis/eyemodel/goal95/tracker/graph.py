"""all frames of all blinks solved together (pose graph, standard robotics): every frame has slide, log stretch, lean from its lid line; links = lines of one frame laid on another blink's frame at a similar lid height. robust least squares.
test: 20 % of the FRAME PAIRS held back; the solved slide must predict their measured slide. chance: measured slides shuffled within the height band. also graph links rebuilt from shuffled slides."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
from stone_loop import reg
import pickle
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from concurrent.futures import ProcessPoolExecutor
def job(a):f,g=a;M,s=reg(f,g);return f,g,s,*par(M,f,g)
def solve(E,F,it=25):
    ix={f:i for i,f in enumerate(F)};a=np.array([ix[int(x)] for x in E[:,0]]);b=np.array([ix[int(x)] for x in E[:,1]]);m=E[:,3:6];sc=np.array([6.,.08,.08]);Z=np.zeros((len(F),3));w=E[:,2].copy();n=len(E);r=np.arange(n)
    for _ in range(it):
        A=coo_matrix((np.r_[w,-w,np.full(len(F),.01)],(np.r_[r,r,n+np.arange(len(F))],np.r_[b,a,np.arange(len(F))])),shape=(n+len(F),len(F))).tocsr()
        for k in range(3):Z[:,k]=lsqr(A,np.r_[w*m[:,k],np.zeros(len(F))])[0]
        e=(((Z[b]-Z[a]-m)/sc)**2).sum(1);w=E[:,2]/(1+e/4)
    return Z,ix
if __name__=="__main__":
    B=[(c,f,S.H[f]) for c in rt.FF for f in rt.FF[c] if len(S.C[f])>=12];r=np.random.default_rng(11);J=set()
    op=[x for x in B if x[2]<320];keep={x[1] for x in B if x[2]>=320}|{op[i][1] for i in r.permutation(len(op))[:130]};B=[x for x in B if x[1] in keep]
    for c,f,h in B:
        L=sorted((abs(y[2]-h)+r.uniform(0,25),y[1]) for y in B if y[0]!=c and abs(y[2]-h)<70)[:12]
        for _,g in L:J.add((min(f,g),max(f,g)))
    J=sorted(J);print("frames",len(B),"links",len(J),flush=True)
    with ProcessPoolExecutor(8) as ex:E=np.array(list(ex.map(job,J,chunksize=8)))
    F=sorted(keep);C={f:c for c,f,_ in B};pickle.dump((E,F),open(S.K.G95+"tracker/graph_links.pkl","wb"));t=r.random(len(E))<.2;H=np.array([(S.H[int(a)]+S.H[int(b)])/2 for a,b in E[:,:2]]);Z,ix=solve(E[~t],F)
    X=E.copy();hb=np.digitize(H,[320,420,540,680])
    for k in range(5):q=np.where(hb==k)[0];X[q]=np.c_[E[q,:2],E[r.permutation(q),2:]]
    Zs,_=solve(X[~t],F);pr=lambda Z,E:np.array([Z[ix[int(b)]]-Z[ix[int(a)]] for a,b in E[:,:2]])
    e=np.abs(pr(Z,E)-E[:,3:6]);es=np.abs(pr(Zs,X)-X[:,3:6]);print("held-back links: slide miss px (median) | within 5 px | shuffled: miss, within 5 px | links kept as good (score > .2)")
    for k,n in enumerate(("open <320","320-420","420-540","540-680","680+")):
        q=t&(hb==k)
        if q.sum()>9:g=q&(E[:,2]>.2);print("%s (%d): %.1f | %.2f | %.1f, %.2f | %d good: %.1f, %.2f"%(n,q.sum(),np.median(e[q,0]),(e[q,0]<5).mean(),np.median(es[q,0]),(es[q,0]<5).mean(),g.sum(),np.median(e[g,0]) if g.any() else np.nan,(e[g,0]<5).mean() if g.any() else np.nan))
    pickle.dump(dict(Z=Z,F=F,E=E,held=t),open(S.K.G95+"tracker/graph.pkl","wb"));print("GRAPHDONE")
