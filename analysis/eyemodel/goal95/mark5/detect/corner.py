import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
import numpy as np,strand_forms as SF,collections
C=collections.Counter();n=0
for f in SF.FR+SF.REST:
    for t,on in SF.SHOW:
        for k,q in SF.form(f,on).items():
            if k[0]!="j":continue
            n+=1;q=np.array(q);v=np.diff(q,axis=0);v=v[np.hypot(*v.T)>1];a=np.degrees(np.abs(np.angle(np.exp(1j*np.diff(np.arctan2(v[:,1],v[:,0]))))))
            if a.max()>50:C[t if len(on)<3 else "all",]+=1
print(n,"joined hairs; corners over 50 deg:",dict(C))
