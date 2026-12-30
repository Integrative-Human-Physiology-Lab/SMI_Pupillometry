# strict repeat of twolayer.py: >= far px from every lash pixel, 5-frame gap between learning and test blocks (the pictures average +-4 frames), finer fractions
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from twolayer import *
import twolayer as T2
O0={o["c"]:o for o in pickle.load(open("detect/twolayer.pkl","rb"))}
def go(a):
    c,far=a;ini();o=O0[c];fr,U,E=o["fr"],o["U"],o["E"];D=[];K=[]
    for f in fr:
        d=layer.Dt[f];m=np.ones((540,394),np.uint8);x,y=np.clip(d["xy"].astype(int)//2,0,[393,539]).T;m[y,x]=0;m=cv2.erode(m,np.ones((3,3)));q=cv2.distanceTransform(m,2,5)*2;D.append(d["D"].astype(np.float32));K.append(((d["ok"]>0)&(q>far)).astype(np.float32))
    n=len(fr);bl=np.arange(n)*4//n;T=lambda X,i:[X[j] for j in i]
    def test(M,use,k):
        b=np.flatnonzero(bl==k);a=np.array([i for i in range(n) if abs(np.array(fr)[b]-fr[i]).min()>5])
        if len(a)<6:return np.nan
        B,S=solve(T(D,a),T(K,a),E[a],M[a],use=use);return r2(T(D,b),T(K,b),[sh(B,*E[i])+sh(S,*M[i]) for i in b])
    R={"eye":[test(U,(1,0),k) for k in range(4)],"still":[test(U*0,(0,1),k) for k in range(4)]};G=[(x,y) for x in(0,.5,1,1.5) for y in(.4,.6,.8,.9,1.,1.1,1.2,1.4,1.7)]
    for g in G:R[g]=[test(U*g,(0,1),k) for k in range(4)]
    rng=np.random.default_rng(1);R["null"]=[np.nanmean([test(U[rng.permutation(n)],(0,1),k) for k in range(4)]) for _ in range(6)]
    # block scramble: the same moves in a shifted order (keeps smoothness)
    R["roll"]=[np.nanmean([test(np.roll(U,s,0),(0,1),k) for k in range(4)]) for s in(n//4,n//3,n//2,2*n//3)];return c,far,R,float(np.mean([k.sum() for k in K]))
if __name__=="__main__":
    J=[(c,far) for far in(12,30,50) for c in range(5)]
    with Pool(3) as P:Q=P.map(go,J,chunksize=1)
    pickle.dump(Q,open("detect/twolayer2.pkl","wb"))
    for c,far,R,a in Q:
        G=[g for g in R if isinstance(g,tuple)];m={g:np.nanmean(R[g]) for g in G};b=max(m,key=m.get);hon=np.nanmean([R[max(G,key=lambda g:np.nanmean(np.delete(R[g],q)))][q] for q in range(4)])
        print("far >%d px clip %d area %5.0f | still %.2f, with the eye %.2f | with the lid %.2f, best fraction %s %.2f (chosen elsewhere %.2f) | scrambled %.2f (max %.2f), shifted order max %.2f"%(far,c+1,a,np.nanmean(R["still"]),np.nanmean(R["eye"]),m[1,1.],b,m[b],hon,np.mean(R["null"]),max(R["null"]),max(R["roll"])),"| y fraction profile",[round(float(max(m[x,y] for x in(0,.5,1,1.5))),2) for y in(.4,.6,.8,.9,1.,1.1,1.2,1.4,1.7)])
