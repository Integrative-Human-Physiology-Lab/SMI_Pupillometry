# candidate missing lashes over the slow video; carried by the fan's own movement (not fitted one by one yet)
import pickle
from scipy.ndimage import gaussian_filter1d as gf
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_video.py").read();q=pickle.load(open("detect/lash_missing.pkl","rb"));import numpy as np
lo=q["lo"];keep=[]
D0=pickle.load(open("detect/strand_all.pkl","rb"));A0=np.concatenate([np.asarray(c,float) for c in D0["C"]]);hi=np.ceil(A0.max(0)+60);lx=np.floor(A0.min(0)-60)
for p,a,b in q["new"]:
    x=p.astype(float);ln=np.hypot(*(x[-1]-x[0]))
    if (x.min(0)<lx+5).any() or (x.max(0)>hi-5).any() or ln<22 or ln/np.hypot(*np.diff(gf(x,2,axis=0),axis=0).T).sum()<.88:continue
    keep.append(gf(x,3,axis=0,mode="nearest"))
keep=sorted(keep,key=lambda x:x[:,0].mean());pickle.dump(keep,open("detect/lash_cand.pkl","wb"));print("kept",len(keep),"of",len(q["new"]),"length",[len(k) for k in keep])
def carry(X):
    X=np.concatenate(X);Q=np.c_[A0,np.ones(len(A0))];w=np.ones(len(A0))
    for _ in range(5):c=np.linalg.lstsq(Q*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-Q@c).T)/.7))
    return [np.c_[k,np.ones(len(k))]@c for k in keep]
s=s.replace("hs=np.array(sorted(S))","OLD={h:v[1] for h,v in S.items()};S={h:(v[0],carry(v[1])) for h,v in S.items()};L=len(keep);hs=np.array(sorted(S))",1).replace("P=np.concatenate([np.concatenate(S[h][1]) for h in r])","P=np.concatenate([np.concatenate(OLD[h]) for h in r])").replace("        for i,x in enumerate(S[h][1]):","        for x in OLD[h]:cv2.polylines(b,[(((np.asarray(x)-[x0,y0])*Z)*8).round().astype(np.int32)],False,(150,150,150),1,cv2.LINE_AA,3)\n        for i,x in enumerate(S[h][1]):").replace("right: numbered lashes","right: grey = lashes we have, colour = possible NEW lashes").replace("str(i),p","'N%d'%i,p").replace("lash_video_1229","lash_video_new_1229")
exec(s)
