# Valentin's first clump as ONE curved sheet above the eye; all its lines share one smooth height map and one lamp height. Predicted shadow vs the dark areas on the open eye.
from caster import *;from scipy.optimize import differential_evolution
import warnings;warnings.filterwarnings("ignore")
IDS=[t for t in json.load(open("lines.json"))["lines"] if t["frame"]==42716];P0=[np.array(t["pts"])-[900,0] for t in IDS]
C=[i for i,p in enumerate(P0) if p[:,0].min()>355 and p[:,0].max()<560 and p[:,1].max()<760 and not(IDS[i]["n"] in("18","22","19","21","10","13"))]
if __name__=="__main__":print("clump lines",[IDS[i]["n"]+"/"+str(IDS[i]["line"]) for i in C],[P0[i].mean(0).round().tolist() for i in C])
al=np.concatenate([P0[i] for i in C]);x0,x1=al[:,0].min(),al[:,0].max();y0,y1=al[:,1].min(),al[:,1].max()
Q0=[rs(P0[i],14) for i in C];UV=[np.c_[(q[:,0]-x0)/(x1-x0),(q[:,1]-y0)/(y1-y0)] for q in Q0]
FR=[42709,42710,42711,42712,42714,42716,42718,42720,42721,42722,42723];LN={f:[mv(q,42716,f) for q in Q0] for f in FR}
def castH(P,e,up,lamp):
    L=np.array(g["L"][lamp])+[0,up,0];sx=Wd-1-(P[:,0]+900-235);sy=Hd-P[:,1];d=nrm(fwd+rt*((sx-Wd/2)/Fc)[:,None]+up_*((sy-Hd/2)/Fc)[:,None]);X=pos+d*hit(pos,d,Rr+e)[:,None];r=nrm(X-L);Y=L+r*hit(L,r,Rr)[:,None];c=Y-pos;z=c@fwd;return np.c_[Wd-1-(Wd/2+Fc*(c@rt)/z)+235-900,Hd-(Hd/2+Fc*(c@up_)/z)]
X0,Y0,X1,Y1=190,470,600,740;sc=.5
def obs(f):
    l,gl=logim(im(f));b=lambda s:cv2.GaussianBlur(l,(0,0),s);d=b(16)*0+cv2.GaussianBlur(l,(0,0),30)-b(3.5);p=np.load(D+f"nets/irisp/{f}.npy");cl=np.load(D+f"detect/maps/{f}.npz")["clump"]>0;w=~(cv2.dilate(cl.astype(np.uint8),np.ones((11,11)))>0)&~(cv2.dilate(gl.astype(np.uint8),np.ones((11,11)))>0)
    lid=np.max([q[:,1].min() for q in LN[f]]) if f in LN else 500;k=lambda a:cv2.resize(a[Y0:Y1,X0:X1].astype(np.float32),None,fx=sc,fy=sc,interpolation=3);return k(d),k(w)>.9
OB={f:obs(f) for f in FR}
def hmap(q,uv):return np.maximum(q[0]+q[1]*uv[:,1]+q[2]*uv[:,0]+q[3]*uv[:,1]**2+q[4]*uv[:,0]*uv[:,1],0)
def pred(q,f,lamps=("near","far"),L=None):
    o=np.zeros((int((Y1-Y0)*sc),int((X1-X0)*sc)),np.float32)
    for i,lamp in enumerate(lamps):
        z=np.zeros_like(o)
        for P,uv in zip((L or LN)[f],UV):
            c=castH(P,hmap(q,uv),q[5],lamp)
            if np.isfinite(c).all():cv2.polylines(z,[((c-[X0,Y0])*sc).round().astype(np.int32)],0,1,5)
        o+=cv2.GaussianBlur(z,(0,0),2)*(q[6] if i==0 else 1-q[6])
    return o
def cor(q,f,**k):
    p=pred(q,f,**k);d,w=OB[f];a,b=p[w],d[w];return float(np.corrcoef(a,b)[0,1]) if a.std()>1e-3 else -.2
bd=[(0,4),(-2,6),(-3,3),(-3,3),(-3,3),(-5,25),(0,1)];FT=(42714,42716,42720)
def fit(L=None,seed=0,it=60):return differential_evolution(lambda q:-np.mean([cor(q,f,L=L) for f in FT])+.002*np.sum(np.square(q[2:5])),bd,maxiter=it,popsize=10,seed=seed,tol=1e-5,polish=False)
if __name__=="__main__":
    te=[f for f in FR if f not in(42712,42714,42716,42718,42720,42721)];S_=[]
    for s in(0,1,2):
        r=fit(seed=s);S_.append(r);q=r.x;h=np.concatenate([hmap(q,u) for u in UV]);print("seed",s,"fit corr %.2f | unseen fast frames %.2f"%(np.mean([cor(q,f) for f in FT]),np.mean([cor(q,f) for f in te])),[round(cor(q,f),2) for f in te],"heights %.1f..%.1f mean %.1f"%(h.min(),h.max(),h.mean()),"lamp up %.0f near share %.2f"%(q[5],q[6]),flush=True)
    q=min(S_,key=lambda r:r.fun).x
    print("no-motion control: prediction of 42716 on the fast frames %.2f"%np.mean([np.corrcoef(pred(q,42716)[OB[f][1]],OB[f][0][OB[f][1]])[0,1] for f in te]))
    MR={f:[np.c_[2*np.mean([x0,x1])-p[:,0],p[:,1]] for p in LN[f]] for f in FR};r=fit(L=MR,seed=0);print("mirrored clump (wrong shape) fit %.2f unseen %.2f"%(-r.fun,np.mean([cor(r.x,f,L=MR) for f in te])))
    json.dump(dict(q=q.tolist(),lines=[IDS[i]["line"] for i in C]),open("detect/clump3d.json","w"));R=[]
    for f in(42710,42716,42723):
        a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8)[Y0:Y1,X0:X1];a=cv2.resize(a,None,fx=2,fy=2);b=a.astype(np.float32);p=cv2.resize(pred(q,f),(a.shape[1],a.shape[0]));w=np.clip(p*1.2,0,1)[...,None]*.55;b=b*(1-w)+np.array((255,130,20))*w;b=b.astype(np.uint8)
        for P in LN[f]:cv2.polylines(b,[((P-[X0,Y0]+.5)*2).astype(np.int32)],0,(60,160,255),2,16)
        cv2.putText(a,str(f),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([a,b]))
    cv2.imwrite("nets/chk.png",np.vstack(R))
