"""story of one lash of the inventory in one clip: python run.py tracker/story.py 46 0"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2
n,c=int(sys.argv[1]),int(sys.argv[2]);I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));g=G[n-1];t=next(t for t in I["TT"][c] if t["id"]==g[c]);F=list(rt.FF[c]);print("lash",n,"in clips",sorted(k+1 for k in g),"| track id in this clip",t["id"],"| frames in clip",len(F),"| first frame with a place",F.index(min(t["h"]))+1,"| found in",len(t["seen"]))
L=lambda q:np.hypot(*np.diff(q,axis=0).T).sum()
for i,f in enumerate(F):
    if f not in t["h"]:print(i+1,"-");continue
    h=np.asarray(t["h"][f]);top=np.asarray(S.K.TOP[f]);s="frame %2d lid %4.0f | place x %4.0f y %4.0f, below lid line %4.0f"%(i+1,S.H[f],*h.mean(0),h[:,1].mean()-top[int(np.clip(h[:,0].mean(),0,786))])
    if f in t["seen"]:q=rt.res(np.asarray(S.C[f][t["seen"][f]]["pts"],float),NP);e,th,gp=rt3.pair(h,q);s+=" | FOUND: line %4.1f px beside, turned %4.1f deg, length %3.0f (track %3.0f)"%(e,np.degrees(th),L(q),L(h))
    else:
        s+=" | not found, estimate"
    print(s)
O=[]
for i in(0,1,7,19):
    f=F[i];h=np.asarray(t["h"].get(f,t["h"][min(t["h"])]));m=h.mean(0).astype(int);x0,y0=max(0,min(787-260,m[0]-130)),max(0,m[1]-110);im=cv2.imread(f"f/{f}.png",0)[y0:y0+220,x0:x0+260].astype(float);lo,hi=np.percentile(im,[1,98]);im=cv2.cvtColor(cv2.resize(np.uint8(np.clip((im-lo)/(hi-lo),0,1)*255),None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC),8);b=im.copy();pt=lambda q:[np.int32((np.asarray(q)-[x0,y0]+.5)*2.6)]
    for q in S.C[f]:cv2.polylines(b,pt(q["pts"]),False,(230,230,230),1,cv2.LINE_AA)
    cv2.polylines(b,pt(np.c_[np.arange(787),S.K.TOP[f][:787]]),False,(0,150,255),1,cv2.LINE_AA)
    if f in t["h"]:cv2.polylines(b,pt(h),False,(255,80,200),2,cv2.LINE_AA)
    cv2.putText(im,"frame %d"%(i+1),(8,24),0,.7,(80,255,80),2);O.append(np.hstack([im,b]))
cv2.imwrite(S.K.G95+"tracker/story.png",np.vstack([np.hstack(O[:2]),np.hstack(O[2:])]))
