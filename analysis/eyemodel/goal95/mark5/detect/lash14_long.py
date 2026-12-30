# 1) direction-aware score: ridge strength ACROSS the predicted line (second derivative across minus along), leave one lid height out, all lashes. 2) lash 14 drawn out to its visible end: does the added piece's shadow, height continued straight with nothing fitted, lie on the streak?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import lid_means_fit as L,numpy as np,cv2,pickle
from multiprocessing import Pool
E,SH,n=L.E,L.SH,L.n;KX=[]
for d in L.D:
    g=cv2.GaussianBlur(d.astype(np.float32),(0,0),3.);yy=np.gradient(np.gradient(g,axis=0),axis=0);xx=np.gradient(np.gradient(g,axis=1),axis=1);xy=np.gradient(np.gradient(g,axis=0),axis=1);KX.append((xx,yy,xy))
def ridge(i,s):   # s half-res float points -> across-minus-along darkness curvature
    t=np.gradient(s,axis=0);t/=np.maximum(np.hypot(*t.T),1e-6)[:,None];r=np.round(s).astype(int);g=(r[:,0]>=0)&(r[:,0]<394)&(r[:,1]>=0)&(r[:,1]<540);r,t=r[g],t[g];k=L.OK[i][r[:,1],r[:,0]];r,t=r[k],t[k];a,b,c=(K[r[:,1],r[:,0]] for K in KX[i]);nx,ny=-t[:,1],t[:,0];return -(a*nx**2+b*ny**2+2*c*nx*ny)+(a*t[:,0]**2+b*t[:,1]**2+2*c*t[:,0]*t[:,1])
def table(q):
    S=np.zeros((len(L.CD),n));N=S.copy()
    for i,p in enumerate(q):
        if p is None:continue
        for j,(l,r,t) in enumerate(L.CD):v=ridge(i,SH.cast(E.lift(p,1.36+(t-1.36)*L.u**r),np.array(E.G["L"][l],float),L.AX)/2);S[j,i]=10*v.sum();N[j,i]=len(v)
    return S,N
L.table=table
if __name__=="__main__":
    with Pool(3) as p:R=p.map(L.job,list(L.P),chunksize=1)
    R=sorted([((1+(w>=a).sum())/(1+len(w)) if np.isfinite(a) and len(w)>=20 else 1,k,a,w,ch) for k,a,ch,w in R],key=lambda r:r[0])
    for p,k,a,w,ch in R:print(k,"%+.2f | wrong median %+.2f best %+.2f | p %.3f (%d)"%(a,np.median(w) if len(w) else np.nan,w.max() if len(w) else np.nan,p,len(w)),[(c[0],round(float(c[2]),1),int(c[1])) for c in ch])
    # extension: follow the dark lash onward from the end of line 14, 90 px, on each average
    from subpix_real import ridgepath
    im=[];v=[]
    for i,f in enumerate(L.FR[:6]):
        p=L.P["50006:14"][i];A=np.nan_to_num(L.M[f]["mean"],nan=100).astype(np.float32);d=p[-1]-p[-8];d/=np.hypot(*d);q=[p[-1]];G=cv2.GaussianBlur(A,(0,0),1.5)
        for _ in range(45):   # 2 px steps, turn at most 12 deg toward the darkest
            c=[(G[int(np.clip(y,0,1079)),int(np.clip(x,0,786))]+.05*a*a,a) for a in range(-12,13,3) for x,y in [q[-1]+5*np.array([d[0]*np.cos(np.radians(a))-d[1]*np.sin(np.radians(a)),d[0]*np.sin(np.radians(a))+d[1]*np.cos(np.radians(a))])]];a=np.radians(min(c)[1]*.4);d=np.array([d[0]*np.cos(a)-d[1]*np.sin(a),d[0]*np.sin(a)+d[1]*np.cos(a)]);q.append(q[-1]+2*d)
        q=np.array(q);len0=np.hypot(*np.diff(p,axis=0).T).sum();hh=2.8+(2.8-1.36)/len0*np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];s=SH.cast(E.lift(q,hh),np.array(E.G["L"]["far"],float),L.AX);r=10*ridge(i,s/2);v.append((r.mean(),len(r),(r>0).mean()))
        s0=SH.cast(E.lift(p,1.36+1.44*L.u),np.array(E.G["L"]["far"],float),L.AX);y=int(L.lid[i][380])-10;w=cv2.createCLAHE(3,(6,6)).apply(A.clip(0,255).astype(np.uint8));w=cv2.resize(cv2.cvtColor(w,cv2.COLOR_GRAY2BGR)[y:y+290,230:660],None,fx=1.5,fy=1.5)
        for z,c,t in((p,(0,200,255),1),(s0,(0,200,255),3),(q,(80,80,255),1),(s,(80,80,255),3)):cv2.polylines(w,[np.round((z-[230,y])*1.5).astype(np.int32)],False,c,t,16)
        im.append(w)
    print("added piece, ridge score per lid height (score, points, share positive):",[(round(float(a),2),b,round(float(c),2)) for a,b,c in v]);cv2.imwrite("nets/lash14_long.png",np.vstack([np.hstack(im[:3]),np.hstack(im[3:])]))
