import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from clipset3 import *
B=pickle.load(open("detect/clipset.pkl","rb"))
def fol(q,X,lim,nt,n,mx=160):
    A,M,A2,ok=X;p=q[-1].copy();d=q[-1]-q[-min(9,len(q))];a=np.arctan2(d[1],d[0]);o=[];why="long"
    while len(o)*4<mx:
        c=[(con(A,seg(p,a+t,n))-.02*abs(t),a+t) for t in np.radians([-16,-11,-7,-3,0,3,7,11,16])];s,b=max(c);z=seg(p,b,n);i=np.round(z[-1]).astype(int)
        if not(0<=i[0]<787 and 0<=i[1]<1080) or not ok[i[1],i[0]]:why="zone";break
        if s<lim:why="picture %.3f"%s;break
        if con(A2,z)<lim*.5:why="odd frames";break
        if nt and net(M,z)<nt and s<.03:why="networks %.0f"%net(M,z);break
        a=.5*a+.5*b;p=p+4*np.array([np.cos(a),np.sin(a)]);o.append(p.copy())
    return len(o)*4,why
for (c,s),b in B.items():
    if c not in(0,1,2,4) or len(b["frames"])<15:continue
    I=b["frames"];a,U,N,w=Q.mean(I[::2]);T=Q.mean(I[1::2]);g=lambda z:cv2.GaussianBlur(z.astype(np.float32),(0,0),1.);up,lo=Q.lids(I);ok=(w>.5)&(L.y_<lo[None]-8)&(L.y_>up[None]-45);X=(g(a),np.maximum(U,N).astype(np.float32),g(T[0]),ok);H=[h["q"] for h in b["H"]];al=np.vstack([q for h in b["H"] for q in h["all"]])
    E=[q for i,q in enumerate(H) if min(np.hypot(*(p-q[-1]).T).min() for j,p in enumerate(H) if j!=i)>7]
    for lim,nt,n in((.012,12,24),(.012,0,24),(.008,0,24),(.005,0,24),(.008,0,40),(.005,0,40)):
        r=[fol(q,X,lim,nt,n) for q in E];k=[]
        for q in E:
            d=u(q[-1]-q[-min(9,len(q))])
            for sg_ in(-13,13,-22,22):
                z=q+sg_*np.array([-d[1],d[0]])
                if np.hypot(*(al-z[-1]).T).min()>9:k.append(fol(z,X,lim,nt,n)[0])
        print("clip",c+1,I[0],(lim,nt,n),"free ends",len(E),"carried on %.0f px each"%np.mean([v for v,_ in r]),"| false ends %.0f px (%d)"%(np.mean(k),len(k)),"|",[(int(q[-1][0]),int(q[-1][1]),v,y) for q,(v,y) in zip(E,r)][-6:] if c==4 else "",flush=True)
