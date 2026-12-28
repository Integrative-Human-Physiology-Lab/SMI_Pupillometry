# step 4: pupil edge near the lid: leave out or correct points where the iris beside the edge is darker than at the same angle in that moment's lid-high frames. thresholds and corrections learnt on other moments
import pickle,numpy as np,cv2,os
from collections import defaultdict
from multiprocessing import Pool
from scipy.ndimage import map_coordinates as mc
def feat(a):
    k,f,o=a;cv2.setNumThreads(1);g=cv2.GaussianBlur(cv2.medianBlur(cv2.imread(f"new_full/{f}.png",0),3).astype(np.float32),(0,0),1.5);t,v,c=o["t"],o["v"],o["c"];r=np.where(np.isfinite(v),v,np.nanmedian(v));L=lambda d:mc(g,[c[1]+(r+d)*np.sin(t),c[0]+(r+d)*np.cos(t)],order=1)
    out=np.mean([L(d) for d in range(9,19,2)],0);ins=np.mean([L(-d) for d in range(9,19,2)],0);sl=L(2)-L(-2);n=cv2.imread(("new2" if k.startswith("new2") and os.path.exists(f"new2/net/{f}.png") else "new")+f"/net/{f}.png",0);la=np.full(len(t),np.nan)
    if n is not None:
        n=cv2.dilate(n[:,:787],np.ones((9,9)));x=np.round(c[0]+r*np.cos(t)-665).astype(int);y=np.round(c[1]+r*np.sin(t)).astype(int);q=(x>=0)&(x<787)&(y>=0)&(y<1080);la[q]=n[y[q],x[q]]
    return k,f,out,ins,sl,la
def norm(q,add=0.):
    """edge minus the moment's own lid-high edge; centre and size from points far from the lid (circle)"""
    t=q[0]["t"];A=np.c_[np.ones(len(t)),np.cos(t),np.sin(t)];V=[]
    for o in q:
        v=o["v"]+add*(o["gap"]<70);g=np.isfinite(v)&(o["gap"]>80)
        V.append(v-A@np.linalg.lstsq(A[g],v[g],rcond=None)[0] if g.sum()>=110 else v*np.nan)
    V=np.array(V);G=np.array([o["gap"] for o in q]);hi=np.isfinite(V)&(G>80);ref=np.nanmedian(np.where(hi,V,np.nan),0);ref[hi.sum(0)<5]=np.nan;return V-ref,G,hi
if __name__=="__main__":
    Z=[(k,f,o) for k,f,o,_ in pickle.load(open("detect/edge_lid.pkl","rb")) if o is not None]
    with Pool(4) as p:FT={(a[0],a[1]):a[2:] for a in p.map(feat,Z,chunksize=16)}
    C=defaultdict(list);[C[k].append((f,o)) for k,f,o in Z];M=[];pl=[]
    for k,q in C.items():
        if len(q)<15:continue
        fs=[f for f,_ in q];q=[o for _,o in q];E,G,hi=norm(q);E2,_,_=norm(q,-2.);w=np.isfinite(E)&(G<70)
        if w.sum()<100:continue
        pl.append(np.median((E2-E)[w]));X=[np.array([FT[k,f][i] for f in fs]) for i in range(4)];rf=[np.nanmedian(np.where(hi,x,np.nan),0) for x in X[:3]];lev=X[0]-X[1];lr=np.nanmedian(np.where(hi,lev,np.nan),0);M.append(dict(k=k,e=E[w],g=G[w],lev=(lev/np.maximum(lr,3))[w],sl=(X[2]/np.maximum(rf[2],1))[w],ins=(X[1]-rf[1])[w],la=np.nan_to_num(X[3][w],nan=-1),all=np.array([w.sum(),(np.isnan([o["v"] for o in q])).sum()])))
    print(len(M),"moments with edge near the lid | planted -2 px comes back as %.2f px"%np.median(pl));e=np.concatenate([m["e"] for m in M]);cat=lambda n:np.concatenate([m[n] for m in M])
    print("points",len(e),"mean error %.2f median %.2f"%(abs(e).mean(),np.median(abs(e))))
    for n,b in(("lev",[-9,.4,.6,.8,.9,1.,1.1,1.25,9]),("sl",[-9,.4,.6,.8,.9,1.,1.1,1.25,9]),("la",[-2,-.5,30,90,256]),("ins",[-99,-4,-2,0,2,4,99])):
        x=cat(n);print("  by",n,[("%g..%g"%(p,q),int(((x>=p)&(x<q)).sum()),round(float(abs(e[(x>=p)&(x<q)]).mean()),2),round(float(np.median(e[(x>=p)&(x<q)])),2)) for p,q in zip(b[:-1],b[1:]) if ((x>=p)&(x<q)).sum()>50])
    def bas(m):l,s,g,i=np.clip(m["lev"],0,2)-1,np.clip(m["sl"],0,2)-1,np.exp(-m["g"]/25),np.clip(m["ins"],-10,10)/5;return np.c_[np.ones(len(l)),l,s,g,i,l*l,s*s,g*g,l*s,l*g,s*g,i*g,i*l]
    B=[bas(m) for m in M];R=[]
    for j,m in enumerate(M):
        T=[i for i in range(len(M)) if i!=j];Xt=np.concatenate([B[i]/np.sqrt(len(B[i])) for i in T]);wt=np.concatenate([np.full(len(B[i]),1/np.sqrt(len(B[i]))) for i in T]);yt=np.concatenate([M[i]["e"] for i in T]);yc=np.clip(yt,-6,6);reg=1e-2*np.eye(Xt.shape[1]);b=np.linalg.solve(Xt.T@Xt+reg,Xt.T@(yc*wt));ab=np.linalg.solve(Xt.T@Xt+reg,Xt.T@(abs(yc)*wt));s=B[j]@ab;st=np.concatenate([B[i]@ab for i in T]);a=abs(m["e"]);r=[a.mean(),abs(m["e"]-B[j]@b).mean()]
        for kf in(.8,.6,.4):h=s<=np.quantile(st,kf);r+=[a[h].mean() if h.sum()>20 else np.nan,h.mean()]
        R.append(r)
    R=np.array(R);n=len(R);print("unseen moments: as is %.2f px | corrected %.2f px, better in %d of %d"%(R[:,0].mean(),R[:,1].mean(),(R[:,1]<R[:,0]).sum(),n))
    for i,kf in enumerate((.8,.6,.4)):x,h=R[:,2+2*i],R[:,3+2*i];g=np.isfinite(x);print("  keep the trusted %.0f%% (kept %.0f%%): %.2f -> %.2f px (%.0f%% lower), better in %d of %d"%(100*kf,100*h.mean(),R[g,0].mean(),x[g].mean(),100*(1-x[g].mean()/R[g,0].mean()),(x[g]<R[g,0]).sum(),g.sum()))
    pickle.dump((M,R),open("detect/edge_layer.pkl","wb"))
