# CoTracker3 trails: a 28 px grid queried every 8 frames; per frame, the path of each point over +-6 frames
import sys,os,json;sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import mc2_gpu as gp;gp.acquire("mark5 CoTracker");import numpy as np,cv2
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));L=json.load(open(D+"/frames.json"));sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code");import run_cotracker as RC,torch
RC.RES=(512,464);m=RC.load_model();cl=cv2.createCLAHE(3.,(8,8));os.makedirs(D+"/v/trails",exist_ok=True)
for c in range(5):
    F=[f for k,f in L if k==c];V=np.stack([cl.apply(cv2.imread(f"{D}/f/{f}.png",0)) for f in F]);T=len(F);y,x=np.mgrid[16:1080:28,16:790:28];X=[]
    for s in range(0,T,8):
        a,b=max(0,s-10),min(T,s+15);tr,vi,co=RC.run(m,V[a:b],np.c_[np.full(x.size,s-a),x.ravel(),y.ravel()].astype(np.float32));X.append((s,a,b,tr,vi))
    np.savez_compressed(f"{D}/nets/cot_{c}.npz",**{f"{n}_{s}":v for s,a,b,tr,vi in X for n,v in(("t",tr.astype(np.float32)),("v",vi.astype(np.float16)),("a",np.array(a)))})
    for i,f in enumerate(F):
        s,a,b,tr,vi=X[min(i//8,len(X)-1)];j=i-a;o=cv2.cvtColor((V[i]*.6).astype(np.uint8),cv2.COLOR_GRAY2BGR);lo,hi=max(0,j-6),min(b-a-1,j+6);ln=lambda p,q,col:cv2.line(o,tuple(int(v*8) for v in p),tuple(int(v*8) for v in q),col,1,cv2.LINE_AA,3)
        for n in range(tr.shape[1]):
            if vi[j,n]<.5 or vi[i-i%8-a if i//8<len(X) else j,n]<.5:continue
            for t in range(lo,hi):
                if vi[t,n]>.5 and vi[t+1,n]>.5:ln(tr[t,n],tr[t+1,n],(255,150,40) if t<j else (40,170,255))
            cv2.circle(o,tuple(int(v*8) for v in tr[j,n]),12,(255,255,255),-1,cv2.LINE_AA,3)
        cv2.imwrite(f"{D}/v/trails/{f}.png",o)
    print(c,T,torch.cuda.max_memory_allocated()/1e9,flush=True)
gp.release()
