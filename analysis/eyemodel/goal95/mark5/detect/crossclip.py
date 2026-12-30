# shadow layer learnt in clip A, used in clip B: one offset (dx,dy) + small stretch found on B's first third of frames, scored on the rest (5-frame gap). Control: mirrored layer, layer turned upside down
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from twolayer3 import *
BG[2]=(1,1);BG[3]=(1,1);O0.update({})
def cc(D,K,S,M,ix,o):
    a=b=c=0.
    for i in ix:p=sh(S,M[i][0]+o[0],M[i][1]+o[1]);k=K[i]*(sh(np.ones_like(S),M[i][0]+o[0],M[i][1]+o[1])>.9);d=D[i]*k;p=p*k;a+=(d*p).sum();b+=(d*d).sum();c+=(p*p).sum()
    return a/np.sqrt(b*c+1e-6)
def go(a):
    A,B,kind=a;ini();_,M,_,D,K=data(A,30);S=solve(D,K,M*0,M,use=(0,1))[1];S=S[:,::-1].copy() if kind=="mirrored" else S[::-1].copy() if kind=="upside down" else S;fr,M,_,D,K=data(B,30);fr=np.array(fr);n=len(fr);tr=list(range(0,n//3))[::2];te=[i for i in range(n//3,n) if fr[i]-fr[n//3-1]>5]
    best=(-9,)
    for st in(.85,1,1.18):
        z=cv2.warpAffine(S,np.float32([[st,0,197*(1-st)],[0,st,270*(1-st)]]),(394,540))
        for dx in range(-160,161,16):
            for dy in range(-240,241,16):
                v=cc(D,K,z,M,tr[::2],(dx,dy))
                if v>best[0]:best=(v,st,dx,dy)
        if best[1]==st:
            _,_,x0,y0=best
            for dx in range(x0-12,x0+13,4):
                for dy in range(y0-12,y0+13,4):
                    v=cc(D,K,z,M,tr,(dx,dy))
                    if v>best[0] or (dx,dy)==(x0,y0) and False:best=(v,st,dx,dy)
    z=cv2.warpAffine(S,np.float32([[best[1],0,197*(1-best[1])],[0,best[1],270*(1-best[1])]]),(394,540));return A,B,kind,best,float(cc(D,K,z,M,te,best[2:]))
if __name__=="__main__":
    J=[(A,B,k) for A in(0,1,3,4) for B in(0,1,2,3,4) if A!=B for k in("real","mirrored","upside down")]
    with Pool(3) as P:R=P.map(go,J,chunksize=1)
    pickle.dump(R,open("detect/crossclip.pkl","wb"))
    for i in range(0,len(R),3):print("learnt in clip %d -> clip %d | match on unseen frames: real %.2f, mirrored %.2f, upside down %.2f"%(R[i][0]+1,R[i][1]+1,*[r[4] for r in R[i:i+3]]),"| found on first third %.2f"%R[i][3][0],"stretch, shift",R[i][3][1:])
    print("median real %.2f mirrored %.2f upside down %.2f"%tuple(np.median([r[4] for r in R[k::3]]) for k in range(3)))
