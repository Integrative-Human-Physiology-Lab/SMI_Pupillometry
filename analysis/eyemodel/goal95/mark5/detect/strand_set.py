# the lashes that repeat across the blink, as one list, placed at every lid height by the tracked motion of the single frames
import pickle,numpy as np,cv2
from scipy.spatial import cKDTree
import io,contextlib
def _load(n):
    g={};src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_repeat.py").read().replace("detect/strands_video.pkl",f"detect/strands_cfg{n}.pkl");src=src[:src.index("I=cv2.imread")]
    with contextlib.redirect_stdout(io.StringIO()):exec(src,g)
    return g
CFG=[_load(n) for n in(10,6)]   # 10 = best on planted hairs and on repeating; 6 = covers more, used only where 10 has nothing
import strand_trace as ST_
R,M,m=CFG[0]["R"],CFG[0]["M"],CFG[0]["m"];toA=lambda p:(p-M[2])@np.linalg.inv(M[:2])+m
def strands(minr=.6):
    o=[]
    for n,g in zip((10,6),CFG):
        sc,b,_=g["score"](g["M"]);toB=lambda p:np.c_[p-g["m"],np.ones(len(p))]@g["M"];C=[(f"{n} before",toB(c),v) for c,v in zip(g["A"],sc) if v>=minr]+[(f"{n} after",c,v) for c,v in zip(g["B"],b) if v>=minr];C.sort(key=lambda q:-len(q[1]))
        for k_,c,v in C:
            c=ST_.res(c)
            if len(c)>=9 and all((cKDTree(k).query(c)[0]<6).mean()<.6 for _,k,_ in o):o.append((k_,c,v))
    return o
def at(f,c):   # strand (after-coordinates) -> its place in frame f; second value: frames between f and the nearest tracked one
    nm="mt4a" if f<50020 else "mt4";G=R[nm]["G"];t=int(np.argmin(np.abs(np.array(G["F"])-f)));return ST_.fwd(G,t,toA(c) if nm=="mt4a" else c),abs(int(G["F"][t])-f)
if __name__=="__main__":
    S=strands();L=pickle.load(open("detect/lid_means2.pkl","rb"));FR=sorted(L,key=lambda f:L[f]["lid"][500])[:8];print("casters",len(S),[(n,2*len(c),round(float(v),2)) for n,c,v in S]);pic=[]
    for f in FR:
        A=np.nan_to_num(L[f]["mean"]).clip(0,255).astype(np.uint8);I=cv2.imread(f"f/{f}.png",0);h=np.concatenate([at(f,c)[0] for _,c,_ in S]);J=ST_.clean(I);q=J-cv2.GaussianBlur(J,(0,0),14);g=lambda dx,Z=q:Z[np.clip(h[:,1].round().astype(int),0,1079),np.clip((h[:,0]+dx).round().astype(int),0,786)].mean();a=A.astype(np.float32);a=a-cv2.GaussianBlur(a,(0,0),14)
        net=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787]>90;l=L[f]["lid"];yy=np.arange(1080)[:,None];band=net&(yy>l[None]+5)&(yy<l[None]+200)&(np.arange(787)[None]>240)&(np.arange(787)[None]<740);k=np.zeros((1080,787),np.uint8);[cv2.polylines(k,[at(f,c)[0].round().astype(np.int32)],False,1,13) for _,c,_ in S]
        print(f,"tracked frame off by",at(f,S[0][1])[1],"| darkness on the lines, sideways offset -10,-5,0,5,10 px: single frame",[round(float(g(d)),1) for d in(-10,-5,0,5,10)],"average",[round(float(g(d,a)),1) for d in(-10,-5,0,5,10)],"| share of the lash mask covered %.2f"%((band&(k>0)).sum()/max(band.sum(),1)))
        g_=cv2.cvtColor(I[:,:787],cv2.COLOR_GRAY2BGR);[cv2.polylines(g_,[(at(f,c)[0]*8).round().astype(np.int32)],False,tuple(int(x) for x in cv2.cvtColor(np.uint8([[[(n*47)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]),2,cv2.LINE_AA,3) for n,(_,c,_) in enumerate(S)];y=int(l[500])-90;pic.append(cv2.resize(g_[y:y+300,230:760],None,fx=1.5,fy=1.5))
    cv2.imwrite("nets/strand_set.png",np.vstack([np.hstack(pic[i:i+2]) for i in(0,2,4,6)]))
