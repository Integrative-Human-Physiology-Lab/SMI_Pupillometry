import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_out import *
import os
def ctx():
    e={};s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2b_direct.py").read();exec(s.split('\nif __name__=="__main__":')[0],e);return e
if __name__=="__main__":
    e=ctx();AF=e["affs"]();Da=pickle.load(open("detect/lash_frames_60.pkl","rb"));Db=pickle.load(open("detect/lash_frames_n3.pkl","rb"));H=[int(f) for f in Da["H"]];print("frames traced",len(H),"in list frames",len(set(H)&set(G)),"lines per frame",np.median([len(l) for l in Da["FL"]]),np.median([len(l) for l in Db["FL"]]))
    fr={f:[[np.c_[np.asarray(l,float),np.ones(len(l))]@AF[f] for l in d["FL"][i]] for d in(Da,Db)] for i,f in enumerate(H) if f in AF};pickle.dump(fr,open(T+"own_lines.pkl","wb"));out=[]
    for f in(good[60],good[10],good[150]):
        I=np.load(T+f"p{f}.npy");P=np.concatenate(G[f]);x0,y0=np.maximum(P.min(0)-25,0).astype(int);x1,y1=np.minimum(P.max(0)+25,[960,1080]).astype(int);a=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(I),cv2.COLOR_GRAY2BGR)[y0:y1,x0:x1],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);r=[a]
        for Z,c in((G[f],(60,235,255)),(fr[f][0],(255,190,90)),(fr[f][1],(120,230,120))):
            b=a.copy()
            for l in Z:cv2.polylines(b,[((np.asarray(l)-[x0,y0])*2).round().astype(np.int32)],False,c,1,cv2.LINE_AA)
            r.append(b)
        r=np.vstack([np.hstack(r[:2]),np.hstack(r[2:])]);out.append(cv2.resize(r,(1500,int(r.shape[0]*1500/r.shape[1])),interpolation=cv2.INTER_AREA));print(f)
    cv2.imwrite("nets/own_frames.png",np.vstack(out[:2]))
