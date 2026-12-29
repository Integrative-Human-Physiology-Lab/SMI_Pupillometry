# the lashes that repeat across the blink, as one list, placed at every lid height by the tracked motion of the single frames
import pickle,numpy as np,cv2
from scipy.spatial import cKDTree
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import strand_repeat as SR
import strand_trace as ST_
R,M,m=SR.R,SR.M,SR.m;toB=lambda p:np.c_[p-m,np.ones(len(p))]@M;toA=lambda p:(p-M[2])@np.linalg.inv(M[:2])+m
def strands(minr=.6):
    s,b,_=SR.score(M);C=[("before",toB(c),v) for c,v in zip(SR.A,s) if v>=minr]+[("after",c,v) for c,v in zip(SR.B,b) if v>=minr];C.sort(key=lambda q:-len(q[1]));o=[]
    for n,c,v in C:
        if all((cKDTree(k).query(c)[0]<6).mean()<.7 for _,k,_ in o):o.append((n,ST_.res(c),v))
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
