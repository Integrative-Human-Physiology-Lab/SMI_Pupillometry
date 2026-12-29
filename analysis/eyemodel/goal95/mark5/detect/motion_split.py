# Valentin #154/#155: split overlapping lashes by motion. two neighbouring points belong together if their separation stays constant (after local stretch/turn of a stiff piece is allowed) while the lid moves.
import numpy as np,cv2,sys
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
O=[]
for nm,fr in(("mt4a",50006),("mt4",50040)):
    z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);k=z["fb"]<1.5;T=z["tr"][:,k].astype(float);t=F.index(fr);P=T[t]
    # one point per 2 px
    _,u=np.unique((P/2).round(),axis=0,return_index=True);T=T[:,u];P=T[t];N=len(P);c=T-T.mean(0)
    tr=cKDTree(P);pr=tr.query_pairs(22,output_type="ndarray");a,b=pr.T;D=T[:,a]-T[:,b];d0=np.hypot(*(P[a]-P[b]).T);e=np.sqrt(((D-D.mean(0))**2).sum(-1).mean(0));print(nm,"frames",len(F),"points",N,"pairs",len(a),"lid-like travel px",np.ptp(np.median(T[...,1],1)).round(1))
    for lo,hi in((2,5),(5,10),(10,16),(16,22)):q=(d0>=lo)&(d0<hi);print("  apart %d-%d px: change of separation, px, percentiles 10/50/90:"%(lo,hi),np.percentile(e[q],[10,50,90]).round(2))
    th=.35+.035*d0;ok=(e<th)&(d0<12);G=coo_matrix((np.ones(ok.sum()),(a[ok],b[ok])),(N,N)).tocsr();G=G+G.T
    # shared neighbours: an edge counts only if the two points also agree on >=40 % of their common near neighbours (stops chains through single bad links)
    A=(G>0).astype(np.int32);co=(A@A)[a[ok],b[ok]].A1 if hasattr((A@A)[a[ok],b[ok]],"A1") else np.asarray((A@A)[a[ok],b[ok]]).ravel();dg=np.asarray(A.sum(1)).ravel();s=co>=.4*np.minimum(dg[a[ok]],dg[b[ok]]);n,l=connected_components(coo_matrix((np.ones(s.sum()),(a[ok][s],b[ok][s])),(N,N)),directed=False);sz=np.bincount(l);big=[q for q in np.argsort(-sz) if sz[q]>=18];print("  groups of 18+ points:",len(big),"sizes",sz[big][:25],"share",round(sz[big].sum()/N,2))
    im=cv2.createCLAHE(3.,(8,8)).apply(cv2.imread(f"f/{fr}.png",0));x0,y0=240,430;S=3;g=cv2.resize(cv2.cvtColor(im[y0:y0+300,x0:x0+512],cv2.COLOR_GRAY2BGR),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC);h=g.copy()
    for m,q in enumerate(big):
        col=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(m*47)%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0])
        for p in P[l==q]:cv2.circle(h,tuple(int(v) for v in (p-[x0,y0])*S),3,col,-1,cv2.LINE_AA)
    O.append(np.vstack([g,h]))
cv2.imwrite("nets/motion_split.png",np.hstack(O))
