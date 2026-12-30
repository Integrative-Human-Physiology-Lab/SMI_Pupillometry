# step the fixed 3D clump frame to frame: small change allowed from the previous frame. Test: start at frame 3, step 4..11 without using the traces, compare with the traces; then 12..17. Control: flipped clump stepped the same way
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from f16b import *
def step(f,Y,p,s=0):
    E=ev(f);w=np.array([.2,.12,.12,1.,1.,1.]);B=[(a-b,a+b) for a,b in zip(p,w)]
    r=DE(lambda m:-sc(E,Y,m)+.01*np.sum(((m-p)/w)**2),B,maxiter=60,popsize=10,seed=s,tol=1e-6);return r.x,sc(E,Y,r.x)
turnback=lambda P:float(np.mean([(np.sum(np.diff(q,axis=0)[1:]*np.diff(q,axis=0)[:-1],1)<0).any() for q in P]))
p=np.array(S["M"]["3"]);t=[]
for f in range(4,12):p,v_=step(f,X,p);t.append(np.mean([er(place(X[i],p),f,i) for i in range(7)]))
print("test, stepped 4..11 from frame 3, px to traces",np.round(t,1).tolist(),flush=True)
out={}
for nm_,Y in(("real",X),("flipped",XF)):
    p=m11.copy();o=[]
    for f in range(12,18):
        p,v_=step(f,Y,p);P=[place(y,p) for y in Y];o.append((f,round(float(v_),3),"folded %.0f%%"%(100*turnback(P))))
        if nm_=="real":out[f]=P
    print(nm_,o,flush=True)
z=1.7;R=[]
for f in(12,13,14,16):
    T=[]
    for im_ in(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),cv2.imread(f"v/ucs/{42608+f}.png",0)):
        u=cv2.resize(cv2.cvtColor(im_,8)[330:670,300:787],None,fx=z,fy=z,interpolation=2)
        for i,q in enumerate(out[f]):k=((q-[300,330]+.5)*z).astype(np.int32);c=(255,150,60) if nm[i] in("68","71","72") else (80,220,255);cv2.polylines(u,[k],0,c,1,16);cv2.putText(u,nm[i],tuple(int(a) for a in k[-1]),0,.45,c,1,16)
        T.append(u)
    cv2.putText(T[0],"frame %d"%f,(8,26),0,.8,(80,255,255),2);R.append(np.hstack(T))
cv2.imwrite("nets/chk.png",np.vstack(R))
