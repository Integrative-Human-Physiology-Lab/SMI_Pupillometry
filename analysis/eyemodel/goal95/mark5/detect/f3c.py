# frame 3 traced directly on the network, then each frame 4..11: clump motion (chain2) from frame 3 + a bend shared by the whole group (quadratic) fitted to that frame's network. Shared bend = lashes cannot hop one by one
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from f2c import *
from scipy.optimize import differential_evolution as DE
f=42611;a=cv2.GaussianBlur(np.log(np.minimum(im(f),170).astype(np.float32)+8),(0,0),1.3)
G3={"64":[(398,632),(405,655),(413,678),(420,700)],"65":[(425,590),(440,625),(455,655),(470,680),(482,697)],"66":[(487,620),(492,650),(498,678),(512,704),(535,725),(560,740),(585,752),(612,761),(642,768),(672,778)],"67":[(524,640),(528,665),(540,690),(553,712),(570,733),(590,749),(612,760)],
"68":[(540,612),(555,645),(575,675),(595,703),(615,727),(635,747),(655,765),(672,778)],"71":[(575,620),(585,652),(603,682),(622,710),(640,733),(655,752)],"72":[(620,633),(640,665),(655,688),(672,708)]}
F3={n:settle(q,a-.8*nt(f)) for n,q in G3.items()};C=json.load(open("detect/chain2.json"));src=np.vstack(C[str(f)]);out={f:F3};c0=np.vstack(list(F3.values())).mean(0)
def bend(P,p):
    M=p[:6].reshape(2,3);B=p[6:].reshape(2,3);o={}
    for n,q in P.items():u=(q-c0)/120;o[n]=q+np.c_[u,np.ones(len(u))]@M.T+np.c_[u[:,0]**2,u[:,0]*u[:,1],u[:,1]**2]@B.T
    return o
prev=np.zeros(12)
for g in range(42612,42620):
    d=np.vstack(C[str(g)]);M,*_=np.linalg.lstsq(np.c_[src,np.ones(len(src))],d,rcond=None);P={n:np.c_[q,np.ones(len(q))]@M for n,q in F3.items()};N=nt(g);N=N-cv2.GaussianBlur(N,(0,0),9)
    # work in frame 3 coordinates for the bend, then the clump motion
    def sc(p,per=False):
        v={n:float(mc(N,[(np.c_[q,np.ones(len(q))]@M)[:,1],(np.c_[q,np.ones(len(q))]@M)[:,0]],order=1).mean()) for n,q in bend(F3,p).items()};return v if per else np.mean(list(v.values()))
    lim=14 if g==42612 else 6;r=DE(lambda p:-sc(p)+2e-5*np.sum((p-prev)**2),[(x-lim,x+lim) for x in prev],maxiter=150,popsize=8,seed=0,x0=prev,tol=1e-7);print("frame",g-42608,"before %.3f after %.3f"%(sc(np.zeros(12)),sc(r.x)),{n:round(v,2) for n,v in sc(r.x,True).items()});prev=r.x;out[g]={n:np.c_[q,np.ones(len(q))]@M for n,q in bend(F3,r.x).items()}
json.dump({str(g):{n:q[::3].round(2).tolist() for n,q in o.items()} for g,o in out.items()},open("detect/f3c.json","w"));R=[];z=1.7
for g,y0 in((42611,560),(42612,470),(42615,450),(42618,450)):
    p=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(g),170)),8);n=cv2.cvtColor(np.clip(255*(cv2.imread(f"v/lashnet/{g}.png",0)/255.)**.8,0,255).astype(np.uint8),8);T=[]
    for u in(p,n):
        u=cv2.resize(u[y0:y0+260,330:787],None,fx=z,fy=z,interpolation=2)
        for i,(m,q) in enumerate(out[g].items()):k=((q-[330,y0]+.5)*z).astype(np.int32);c=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*25,220,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(u,[k],0,c,1,16);cv2.putText(u,m,tuple(int(v) for v in k[-1]),0,.5,c,1,16)
        T.append(u)
    cv2.putText(T[0],"frame %d"%(g-42608),(8,26),0,.8,(80,255,255),2);R.append(np.hstack(T))
cv2.imwrite("nets/chk.png",np.vstack(R))
