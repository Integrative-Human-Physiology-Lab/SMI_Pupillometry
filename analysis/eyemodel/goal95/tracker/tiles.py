"""every inventory line on its own tile: left clean, right with the line (ends only marked by thin line), frame where it was seen with the lid highest. for labelling by eye"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2
I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));TT=I["TT"];G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));O=[];W=75
for i,g in enumerate(G):
    B=[(S.H[f],f,t) for c,k in g.items() for t in TT[c] if t["id"]==k for f in t["seen"] if f in t["h"]];_,f,t=min(B,key=lambda b:b[0]);q=np.asarray(t["h"][f],float);m=q.mean(0);p=cv2.copyMakeBorder(cv2.imread(f"f/{f}.png",0),W,W,W,W,cv2.BORDER_REPLICATE);x,y=int(round(m[0])),int(round(m[1]));a=p[y:y+2*W,x:x+2*W].astype(np.float32);lo,hi=np.percentile(a,[1,97]);a=np.uint8(np.clip((a-lo)/(hi-lo+1e-6),0,1)*255);a=cv2.cvtColor(cv2.resize(a,(225,225),interpolation=cv2.INTER_CUBIC),8);b=a.copy();cv2.polylines(b,[np.int32((q-[x-W,y-W]+.5)*1.5)],False,(0,220,255),1,cv2.LINE_AA);cv2.putText(a,str(i+1),(4,24),0,.8,(0,0,0),4);cv2.putText(a,str(i+1),(4,24),0,.8,(90,255,90),2);O.append(cv2.copyMakeBorder(np.hstack([a,b]),2,2,2,6,cv2.BORDER_CONSTANT,value=(60,60,60)))
for s in range(0,len(O),24):
    P=O[s:s+24];P+=[np.zeros_like(O[0])]*(-len(P)%4);cv2.imwrite(S.K.G95+"tracker/tiles_%d.png"%(s//24),np.vstack([np.hstack(P[r:r+4]) for r in range(0,len(P),4)]))
print(len(O))
