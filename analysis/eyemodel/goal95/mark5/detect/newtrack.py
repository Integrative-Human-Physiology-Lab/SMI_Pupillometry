# lid movement without the page tracker: the lash band + skin just above it, followed by its own picture; anchored to the reference frame
import numpy as np,cv2
def hp(g):g=np.minimum(cv2.medianBlur(g,3),190).astype(np.float32);g=g-cv2.GaussianBlur(g,(0,0),12);return cv2.GaussianBlur(g/np.sqrt(cv2.GaussianBlur(g*g,(0,0),20)+20),(0,0),1.5)
def follow(P,lid0,i0):
    """P: list of high-passed 1080x787; lid0: lid edge in the reference frame; returns moves (n,2), scores"""
    n=len(P);x0,x1=260,740;y0,y1=int(max(70,np.min(lid0[x0:x1])-60)),int(min(1000,np.max(lid0[x0:x1])+130));U=np.full((n,2),np.nan);sc=np.zeros(n);U[i0]=0;sc[i0]=1;yy=np.arange(y0,y1)[:,None]-lid0[None,x0:x1];W=((yy>-60)&(yy<190)).astype(np.float32)
    T0=P[i0][y0:y1,x0:x1]
    def m(T,I,cx,cy,rx,ry):
        a,b=max(0,y0+cy-ry),min(1080,y1+cy+ry);c,d=max(0,x0+cx-rx),min(787,x1+cx+rx);R=I[a:b,c:d]
        if R.shape[0]<T.shape[0]+2 or R.shape[1]<T.shape[1]+2:return cx,cy,-1
        r=cv2.matchTemplate(R,T,cv2.TM_CCORR_NORMED,mask=W);r[~np.isfinite(r)]=-1;_,v,_,q=cv2.minMaxLoc(r);return c+q[0]-x0,a+q[1]-y0,v
    for s in(1,-1):
        cx=cy=0;vx=vy=0
        for i in(range(i0+1,n) if s>0 else range(i0-1,-1,-1)):
            a,b,v=m(T0,P[i],cx+vx,cy+vy,30,70)
            if v<.25:a,b,v=m(T0,P[i],cx,cy,45,160)
            vx,vy=(int(np.clip(a-cx,-15,15)),int(np.clip(b-cy,-50,50))) if v>.25 else (0,0);U[i]=a,b;sc[i]=v
            if v>.25:cx,cy=a,b
    return U,sc
if __name__=="__main__":
    import sys,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))];D=pickle.load(open("detect/layer_data.pkl","rb"))
    for o in pickle.load(open("detect/twolayer.pkl","rb")):
        fr=o["fr"];i0=int(np.hypot(*o["U"].T).argmin());P=[hp(cv2.imread(f"f/{f}.png",0)[:,:787]) for f in fr];U,s=follow(P,D[fr[i0]]["lid"],i0);V=o["U"]-o["U"][i0];g=s>.35;e=np.hypot(*(U-V).T);print("clip",o["c"]+1,"tracked %d of %d | against the page tracker: median difference %.1f px, 90%% %.1f | lid range y %.0f"%(g.sum(),len(fr),np.median(e[g]),np.percentile(e[g],90),np.ptp(V[:,1])),"corr x %.2f y %.2f"%tuple(np.corrcoef(U[g,k],V[g,k])[0,1] for k in(0,1)))
