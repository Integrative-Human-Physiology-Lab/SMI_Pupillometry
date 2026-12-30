"""same number = same lash, open eye, one frame per blink; lashes seen in >= 6 blinks"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2
I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));G=sorted([g for g in I["G"] if len(g)>=6],key=lambda g:-len(g));TT=I["TT"];cs=sorted(TT);H=[S.H[f] for c in cs for f in rt.FF[c][:15]];h0=np.median(H);O=[]
for c in cs:
    A={t["id"]:t for t in TT[c]};m=[(i,dict(g)[c]) for i,g in enumerate(G) if c in dict(g)]
    if len(m)<8:continue
    f=max(rt.FF[c][:20],key=lambda f:sum(f in A[k]["seen"] for _,k in m)-abs(S.H[f]-h0)/40);y0=int(S.H[f])-150;g=cv2.createCLAHE(2.,(8,8)).apply(cv2.imread(f"f/{f}.png",0));y0=max(0,min(1080-420,y0));b=cv2.cvtColor(cv2.resize(g[y0:y0+420,150:787],None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC),8)
    for i,k in m:
        if f not in A[k]["h"]:continue
        col=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(i*41)%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]);p=((A[k]["h"][f]-[150,y0]+.5)*1.5).astype(np.int32);cv2.polylines(b,[p],False,col,2,cv2.LINE_AA);cv2.putText(b,str(i+1),(int(p[0][0])-8,int(p[0][1])-6),0,.62,(0,0,0),4);cv2.putText(b,str(i+1),(int(p[0][0])-8,int(p[0][1])-6),0,.62,col,2)
    cv2.putText(b,"blink %d, frame %d"%(c+1,f),(8,24),0,.7,(0,0,0),4);cv2.putText(b,"blink %d, frame %d"%(c+1,f),(8,24),0,.7,(255,255,255),2);O.append(b)
O=O[:6];cv2.imwrite(S.K.G95+"tracker/inventory.png",np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O)//2*2,2)]));print(len(G),"lashes",[len(g) for g in G])
