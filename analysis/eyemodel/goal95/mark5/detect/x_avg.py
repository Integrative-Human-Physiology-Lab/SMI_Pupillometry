# The crossing pair averaged over its frames: clip 5 (4-8, 27-30), and clip 2 followed from frame 26 on (25 -> 26 jumps 80 px, further than the search range).
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from follow_x import *
def avg(T,fs,R=(110,110),z=3):
    A=[];U=[]
    for f in fs:q=T[f][0] if isinstance(T[f],tuple) else T[f];A.append(patch(f,q,R));U.append(patch(f,q,R,"v/ucs"))
    # refine on the mean, two rounds
    H=[FL.hp(a) for a in A];sh=[(0,0)]*len(A)
    for _ in range(2):
        m=np.mean([np.roll(h,s,(0,1)) for h,s in zip(H,sh)],0)[20:-20,20:-20];sh=[(lambda r:(lambda j:(12-j[0],12-j[1]))(np.unravel_index(r.argmax(),r.shape)))(cv2.matchTemplate(h.astype(np.float32)[8:-8,8:-8],m.astype(np.float32),cv2.TM_CCOEFF_NORMED)) for h in H]
    a=np.mean([np.roll(x,s,(0,1)) for x,s in zip(A,sh)],0);u=np.mean([np.roll(x,s,(0,1)) for x,s in zip(U,sh)],0);return a,u
def show(a,u,t,z=3):
    g=cv2.createCLAHE(3,(4,4)).apply(np.clip(a*1.5,0,255).astype(np.uint8));o=[]
    for q in(g,np.clip(u*1.4,0,255).astype(np.uint8)):b=cv2.cvtColor(cv2.resize(q,None,fx=z,fy=z,interpolation=2),8);cv2.putText(b,t,(8,24),0,.7,(80,255,80),2,16);o.append(b)
    return np.vstack(o)
if __name__=="__main__":
    Z=np.load("detect/x_clip5.npz");T5=dict(zip(Z["f"].tolist(),Z["p"]));load(range(42612,42651))
    T2=follow(list(range(42634,42651)),(565,885),(55,55));print("clip 2"," ".join("%d:(%d,%d) %.2f"%(f-42608,*q,r) for f,(q,r) in T2.items()))
    np.savez("detect/x_clip2.npz",f=list(T2),p=np.array([v[0] for v in T2.values()]),r=[v[1] for v in T2.values()])
    P=[show(*avg(T5,range(42703,42708)),"clip 5, 4-8"),show(*avg(T5,range(42726,42730)),"clip 5, 27-30"),show(*avg(T2,range(42640,42649)),"clip 2, 32-40")];cv2.imwrite("nets/x_average.png",np.hstack(P))
    S=[]
    for f,(q,r) in T2.items():b=cv2.cvtColor(cv2.createCLAHE(3,(4,4)).apply(np.clip(patch(f,q,(95,105))*1.5,0,255).astype(np.uint8)),8);cv2.putText(b,"%d %.2f"%(f-42608,r),(4,16),0,.5,(80,255,80),1,16);S.append(b)
    S+=[np.zeros_like(S[0])]*(-len(S)%9);s=np.vstack([np.hstack(S[i:i+9]) for i in range(0,len(S),9)]);cv2.imwrite("nets/x_clip2.png",s);p=np.hstack(P);w=max(p.shape[1],s.shape[1]);cv2.imwrite("nets/chk.png",np.vstack([np.pad(q,((0,0),(0,w-q.shape[1]),(0,0))) for q in(p,s)]))
