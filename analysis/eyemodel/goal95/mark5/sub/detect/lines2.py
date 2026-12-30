# believable lines refined with the smooth sub-pixel path (scale 1.5); a line that jumps more than 2.5 px keeps its old place
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/detect"]
import pickle,numpy as np
from subpix_real import ridgepath,pre
W=pickle.load(open("detect/fan_data.pkl","rb"));G=pickle.load(open("clean/detect/fan_data.pkl","rb"));O={};n=j=0
for c,V in W.items():
    O[c]={};im={}
    for k in V:
        if k not in G[c]:continue
        O[c][k]={}
        for f,p in V[k].items():
            p=p if p[0,1]<=p[-1,1] else p[::-1]
            if f not in im:im[f]=pre(f,.7)
            q=ridgepath(im[f],p,1.5)[0];n+=1;b=np.hypot(*(q-p).T).max()>2.5;j+=b;O[c][k][f]=p if b else q
print("line pictures",n,"kept old place",j);pickle.dump(O,open("sub/detect/fan_data.pkl","wb"))
