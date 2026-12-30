"""idea 190 (Valentin): clumps = what moves together in the low lid part of a blink. points tracked at full resolution; the movement of the whole lid (one affine map per frame) is taken out, then motion_split.py's rule groups points whose separation stays constant.
check: pairs of points in one clump of blink A, laid on blink B: are they in one clump there too? control: the same pairs moved sideways 30-60 px. pairs compared at equal distance."""
import sys,numpy as np,cv2,pickle
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))));import lashdata as LD
sys.path.insert(0,LD.CODE+"blend")
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def groups(nm,fr,c0=.35,c1=.035,mn=18):
    z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);k=z["fb"]<1.5;T=z["tr"][:,k].astype(float);t=F.index(fr);P=T[t];_,u=np.unique((P/2).round(),axis=0,return_index=True);T=T[:,u];P=T[t];N=len(P)
    B=np.c_[P-P.mean(0),np.ones(N)];R=[]
    for Q in T:
        w=np.ones(N)
        for _ in range(6):c=np.linalg.lstsq(B*w[:,None],Q*w[:,None],rcond=None)[0];w=1/np.maximum(1,np.hypot(*(Q-B@c).T)/1.5)
        R.append((Q-c[2])@np.linalg.inv(c[:2])+P.mean(0))
    R=np.stack(R);pr=cKDTree(P).query_pairs(14,output_type="ndarray");a,b=pr.T;D=R[:,a]-R[:,b];d0=np.hypot(*(P[a]-P[b]).T);e=np.sqrt(((D-D.mean(0))**2).sum(-1).mean(0));ok=(e<c0+c1*d0)&(d0<12)
    A=coo_matrix((np.ones(ok.sum()),(a[ok],b[ok])),(N,N)).tocsr();A=((A+A.T)>0).astype(np.int32);co=np.asarray((A@A)[a[ok],b[ok]]).ravel();dg=np.asarray(A.sum(1)).ravel();s=co>=.4*np.minimum(dg[a[ok]],dg[b[ok]]);_,l=connected_components(coo_matrix((np.ones(s.sum()),(a[ok][s],b[ok][s])),(N,N)),directed=False);sz=np.bincount(l);big=[q for q in np.argsort(-sz) if sz[q]>=mn];g=np.full(N,-1)
    for i,q in enumerate(big):g[l==q]=i
    print(f"{nm}: frames {len(F)}, points that come back {k.sum()} of {len(k)}, used {N}, own movement of a point after the lid is taken out: median {np.median(np.hypot(*(R-P).std(0).T)):.2f} px, clumps {len(big)} sizes {sz[big][:18].tolist()}, points in a clump {np.mean(g>=0):.2f}");return dict(F=F,t=t,T=T,P=P,g=g,R=R)
def video(G,out,x0=278,y0=690,Z=2):
    w=cv2.VideoWriter(out,cv2.VideoWriter_fourcc(*"mp4v"),6,(1024,384*2*2+8 if 0 else 768*1+0)) if 0 else None;cl=cv2.createCLAHE(3.,(8,8));fr=[];n=G["g"].max()+1;col=[tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(m*67)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]) for m in range(n)]
    for i,f in enumerate(G["F"]):
        a=cv2.cvtColor(cl.apply(cv2.imread(f"f/{f}.png",0))[y0:y0+384,x0:x0+512],8);a=cv2.resize(a,None,fx=1.8,fy=1.8,interpolation=cv2.INTER_CUBIC);b=a.copy()
        for p,g in zip(G["T"][i],G["g"]):
            if g>=0:cv2.circle(b,tuple(int(v) for v in (p-[x0,y0]+.5)*1.8),3,col[g],-1,cv2.LINE_AA)
        for m in range(n):
            p=(np.median(G["T"][i][G["g"]==m],0)-[x0,y0])*1.8
            for c,q in(((0,0,0),5),((255,255,255),2)):cv2.putText(b,str(m+1),tuple(int(v) for v in p),0,.7,c,q,cv2.LINE_AA)
        fr.append(np.vstack([a,b]))
    return fr
if __name__=="__main__":
    A=groups("low2",42992);B=groups("low1",42629);from inventory import align
    W,cc=align(42629,42992);Q=A["P"]@W[:,:2].T.astype(float)+W[:,2];kb=cKDTree(B["P"][B["g"]>=0]);gb=B["g"][B["g"]>=0];lab=lambda X:(lambda d,i:np.where(d<4,gb[np.minimum(i,len(gb)-1)],-1))(*kb.query(X));ax=np.array([1.,np.polyfit(np.arange(787),np.load("../../blend/top.npz")["top"][list(np.load("../../blend/top.npz")["f"]).index(42629)][:787],1)[0]]);ax/=np.hypot(*ax)
    pr=cKDTree(A["P"]).query_pairs(30,output_type="ndarray");d=np.hypot(*(A["P"][pr[:,0]]-A["P"][pr[:,1]]).T);pr=pr[d>12];d=d[d>12];ga=A["g"];s=(ga[pr[:,0]]>=0)&(ga[pr[:,1]]>=0);same=s&(ga[pr[:,0]]==ga[pr[:,1]]);dif=s&~same
    def sc(sh):l=lab(Q+ax*sh);u,v=l[pr[:,0]],l[pr[:,1]];ok=(u>=0)&(v>=0);return (u==v)[ok&same].mean(),(u==v)[ok&dif].mean(),(ok&same).sum(),(ok&dif).sum()
    print("blink 2 laid on blink 1, fit %.2f"%cc);print("points 12-30 px apart. in one clump in blink 1 -> also in one clump in blink 2: %.2f | in two clumps -> in one: %.2f  (pairs %d, %d)"%sc(0));print("moved sideways:",[tuple(round(float(q),2) for q in sc(h)[:2]) for h in(-60,-45,-30,30,45,60)])
    fr=video(A,"");pickle.dump(dict(A=A,B=B),open("nets/clump_move.pkl","wb"));cv2.imwrite("nets/clump_move.png",fr[A["t"]]);seq=fr+fr[-2:0:-1]
    from PIL import Image
    im=[Image.fromarray(cv2.cvtColor(x,4)) for x in seq];im[0].save("nets/clump_move.gif",save_all=True,append_images=im[1:],duration=220,loop=0);print(fr[0].shape,"CLUMPDONE")
