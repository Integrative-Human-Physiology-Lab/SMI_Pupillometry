# find the lash pattern again after a fast lid movement: no chain. for a frame, good frames of OTHER openings with the nearest eye opening are laid over it (search +-90 px down/up, +-45 sideways, 5 height stretches, half size), then the movement tool measures what is left (twice), likeness picks the best start.
# test first on the good frames themselves (own opening never used as a start), then on every frame in reach
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_write import *
Z=np.load("../../../fullrec/frames.npz",allow_pickle=True)["openness"];EP=dict(zip(good,np.cumsum(np.r_[0,np.diff(good)>60])));_c={}
def hf(I):return cv2.resize(hpv(I),(480,540),interpolation=cv2.INTER_AREA).astype(np.float32)
def pic(f):
    if f not in _c:
        if len(_c)>260:_c.clear()
        _c[f]=np.load(T+f"p{f}.npy")
    return _c[f]
def search(x,Ia,Ib):
    P=np.concatenate(x);B=cv2.copyMakeBorder(hf(Ib),60,60,40,40,cv2.BORDER_REPLICATE);A=hf(Ia);best=(-9,None);cy=P[:,1].mean()
    for sy in(.7,.85,1.,1.15,1.3):
        M=np.array([[1,0,0],[0,sy,cy*(1-sy)]]);Q=np.c_[P,np.ones(len(P))]@M.T/2;x0,y0=np.maximum(Q.min(0)-8,0).astype(int);x1,y1=np.minimum(Q.max(0)+8,[479,539]).astype(int);W=cv2.warpAffine(A,np.array([[1,0,0],[0,sy,cy/2*(1-sy)]]),(480,540),borderMode=cv2.BORDER_REPLICATE)[y0:y1,x0:x1];m=np.zeros((540,480),np.uint8)
        for l in x:cv2.polylines(m,[((np.c_[l,np.ones(len(l))]@M.T)/2).round().astype(np.int32)],False,1,9)
        m=m[y0:y1,x0:x1].astype(np.float32);ya,yb,xa,xb=max(0,y0+60-45),min(B.shape[0],y1+60+45),max(0,x0+40-22),min(B.shape[1],x1+40+22);S=B[ya:yb,xa:xb]
        if S.shape[0]<W.shape[0] or S.shape[1]<W.shape[1]:continue
        R=cv2.matchTemplate(S,W,cv2.TM_CCOEFF_NORMED,mask=m);R[~np.isfinite(R)]=-9;j,i=np.unravel_index(R.argmax(),R.shape);v=float(R[j,i])
        if v>best[0]:best=(v,[(np.c_[l,np.ones(len(l))]@M.T)+2*np.array([xa+i-40-x0,ya+j-60-y0]) for l in x])
    return best
def find(f):
    Ib=pic(f);c=sorted((g for g in good if EP[g]!=EP.get(f,-1) and abs(g-f)>60),key=lambda g:abs(Z[g]-Z[f]));C=[];seen=set()
    for g in c:   # one start per opening, 8 openings
        if EP[g] in seen:continue
        seen.add(EP[g]);C.append(g)
        if len(C)==8:break
    o=[]
    for g in C:
        v,x=search(G[g],pic(g),Ib)
        if x is None:continue
        x=direct(G[g],direct(G[g],x,pic(g),Ib),pic(g),Ib)
        if not np.isfinite(np.concatenate(x)).all():continue
        o.append((like(G[g],x,pic(g),Ib),g,x))
    if not o:return f,-1.,None,np.nan,np.nan
    o.sort(key=lambda q:-q[0]);sp=np.median(dist(o[1][2],o[0][2])) if len(o)>1 else np.nan   # do the two best starts agree?
    return f,o[0][0],o[0][2],sp,np.median(dist(o[0][2],G[f])) if f in G else np.nan
if __name__=="__main__":
    with ProcessPoolExecutor(12) as ex:
        R=list(ex.map(find,good,chunksize=4));c,sp,e=(np.array([r[k] for r in R]) for k in(1,3,4));h=np.array([EP[f]%2 for f in good]);print("good frames, start from another opening: n",len(R),"error median %.2f, within 2 px %.2f"%(np.nanmedian(e),(e<2).mean()))
        for a,b in((-1,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.7),(.7,1.01)):k=(c>=a)&(c<b);print("  likeness %.1f-%.1f: n %d, error %.2f, within 2 px %.2f"%(a,b,k.sum(),np.median(e[k]) if k.sum() else np.nan,(e[k]<2).mean() if k.sum() else np.nan))
        for t in(.3,.4,.5,.6):print("  likeness >= %.1f and two starts agree < 2 px:"%t," | ".join("half %d n %d of %d, error %.2f, within 2 px %.2f"%(q+1,k.sum(),(h==q).sum(),np.median(e[k]) if k.sum() else np.nan,(e[k]<2).mean() if k.sum() else np.nan) for q in(0,1) for k in[(h==q)&(c>=t)&(sp<2)]),flush=True)
        F=sorted(int(q[1:-4]) for q in os.listdir(T) if q.startswith("p") and int(q[1:-4]) not in G);A=list(ex.map(find,F,chunksize=8))
    pickle.dump(dict(good=R,rest=A),open(T+"find.pkl","wb"));c=np.array([r[1] for r in A]);sp=np.array([r[3] for r in A])
    for t in(.3,.4,.5,.6):print("other frames: %d, likeness >= %.1f and two starts agree: %d"%(len(A),t,((c>=t)&(sp<2)).sum()))
    print("FINDDONE")
