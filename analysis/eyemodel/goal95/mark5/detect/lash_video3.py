# lines merged from single frames that are NOT among the 42 confirmed, over the slow video. grey = the 42
import pickle,numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.spatial import cKDTree
m=pickle.load(open("detect/lash_merge_v1.pkl","rb"));al=[np.asarray(a,float) for a in pickle.load(open("detect/_al_tmp.pkl","rb"))];s2=pickle.load(open("detect/lash_merge.pkl","rb"))
def rs(x,n=1.5):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
A=cKDTree(np.concatenate([rs(a) for a in al]));SK=cKDTree(np.concatenate([rs(l) for l in s2["L1"]+s2["L2"]]));keep=[];part=0
for x in sorted(m["L1"]+m["L2"],key=lambda x:-len(x)):
    x=gf(rs(x),3,axis=0,mode="nearest");new=A.query(x)[0]>4
    if new.mean()<.35:continue
    # longest stretch that is not on a confirmed lash
    e=np.flatnonzero(np.diff(np.r_[0,new.astype(int),0]));a,b=max(zip(e[::2],e[1::2]),key=lambda z:z[1]-z[0]);x=x[a:b]
    if len(x)*1.5<30:continue
    if keep and (cKDTree(np.concatenate(keep)).query(x)[0]<4).mean()>.5:continue
    keep.append(x)
keep=sorted(keep,key=lambda x:x[:,0].mean());fl=[(SK.query(x)[0]<3).mean() for x in keep];print("new lines",len(keep),"length px",[int(len(x)*1.5) for x in keep]);print("also seen by the skin-trained finder:",[("M%d"%i) for i,f in enumerate(fl) if f>.6]);pickle.dump(dict(keep=keep,skin=fl),open("detect/lash_cand3.pkl","wb"))
D0=pickle.load(open("detect/strand_all.pkl","rb"));A0=np.concatenate([np.asarray(c,float) for c in D0["C"]])
def carry(X):
    X=np.concatenate(X);Q=np.c_[A0,np.ones(len(A0))];w=np.ones(len(A0))
    for _ in range(5):c=np.linalg.lstsq(Q*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-Q@c).T)/.7))
    g=lambda k:np.c_[k,np.ones(len(k))]@c
    return [g(k) for k in keep],[g(rs(a)) for a in al]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_video.py").read()
s=s.replace("hs=np.array(sorted(S))","OLD={h:v[1] for h,v in S.items()};Q_={h:carry(v[1]) for h,v in S.items()};S={h:(v[0],Q_[h][0]) for h,v in S.items()};L=len(keep);hs=np.array(sorted(S))",1).replace("P=np.concatenate([np.concatenate(S[h][1]) for h in r])","P=np.concatenate([np.concatenate(OLD[h]) for h in r])").replace("        for i,x in enumerate(S[h][1]):","        for x in Q_[h][1]:cv2.polylines(b,[(((np.asarray(x)-[x0,y0])*Z)*8).round().astype(np.int32)],False,(150,150,150),1,cv2.LINE_AA,3)\n        for i,x in enumerate(S[h][1]):").replace("right: numbered lashes","right: grey = the 42 you confirmed, colour = NEW lines").replace("str(i),p","'M%d'%i,p").replace("lash_video_1229","lash_video_M_1229")
exec(s)
