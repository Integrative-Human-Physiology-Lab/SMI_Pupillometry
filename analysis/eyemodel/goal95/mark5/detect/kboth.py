# K's shape AND light together, corrected eyeball. Each 5 px cell counted once (no gain from piling lines up), only on the clear white below the lashes. Control: same search on the mirrored picture
import sys,json,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from multiprocessing import Pool
from scipy.optimize import differential_evolution
import io,contextlib
def init():
    global kt5,cv2,np,U,PT,S,FR,T,n
    import kt5,boost2 as Bo,cv2,numpy as np;Q=kt5.Q
    KG=[np.array(h["p"],float) for h in json.load(open("_test/k_42718.json"))["g"]];KG=[q+([900,0] if q[:,0].max()<900 else 0) for q in KG];bx=kt5.box(KG);U=np.vstack([bx(q) for q in KG]);CM=[Q.fwd(q-[900,0],42718) for q in KG];FR=list(range(42709,42724));n=np.cumsum([0]+[len(q) for q in KG])
    PT={f:np.vstack([Q.back(c,f) for c in CM])+[900,0] for f in FR};S={};kt5.GE["T"][4]=[-2.27,-.49,0]
    for f in FR:
        r=Bo.make(f);b=r["b"].copy();w=(~b).astype(np.float32);a=np.where(b,0,r["g"]).astype(np.float32);B=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);D=np.where(b,0,100*(B(16)-B(2.5)))
        # clear white only: below the lash roots' line by 60 px, above the lower lid
        top=np.interp(np.arange(D.shape[1]),*(lambda P:(P[np.argsort(P[:,0]),0],P[np.argsort(P[:,0]),1]))(np.array([PT[f][n[i]]-[900,0] for i in range(len(n)-1)])));y=np.arange(D.shape[0])[:,None];ok=~b&(y>top[None]+60)&(y<780);S[f]=(np.clip(D,-8,8),ok)
def hg(p):return np.maximum(.05,p[0]+(p[1]-p[0])*U[:,1]+4*U[:,1]*(1-U[:,1])*p[2]+(U[:,0]-.5)*p[3])
def lamp(p,L):
    if L:return np.array(kt5.GE["L"][L])+[0,p[4],0]
    a,e=np.radians(p[4:6]);C=np.array(kt5.GE["T"][4]);return C+p[6]*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def score(p,L,F,mir=False,d=(0,0)):
    h=hg(p);kt5.GE["L"]["x"]=list(lamp(p,L));v=0;m=0;tot=0;ins=0
    for f in F:
        c=kt5.cast(PT[f],h,0,"x");c=c[np.isfinite(c).all(1)]-[900,0]+np.array(d)
        if mir:c=c*[-1,1]+[560,0]
        i=np.unique(np.round(c/5).astype(int),axis=0)*5 if len(c) else np.zeros((0,2),int);tot+=max(len(i),25);i=i[(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080)];D,ok=S[f];z=ok[i[:,1],i[:,0]];v+=D[i[:,1],i[:,0]][z].sum();ins+=z.sum()
    return v/max(ins,1),ins/max(tot,1)
def obj(p,L,F,mir):a,c=score(p,L,F,mir);return -a*np.sqrt(c)*min(1,c/.3)
def run(j):
    L,tip,mir,seed=j;b=[(1.0,1.7),(1.4,11) if tip is None else tip,(-3,3),(-3,3)]+([(-4,4)] if L else [(-80,80),(-40,40),(22,150)])
    r=differential_evolution(obj,b,args=(L,FR[::2],mir),seed=seed,maxiter=60,popsize=14,tol=1e-6,polish=False);p=r.x;te=FR[1::2];u=score(p,L,te,mir);return j,[float(x) for x in p.round(2)],float(-r.fun),float(u[0]),float(u[1]),[float(score(p,L,te,mir,d)[0]) for d in((-40,0),(-20,0),(20,0),(40,0))]
if __name__=="__main__":
    J=[(L,t,m,s) for L in("near","far",None) for t in(None,(6.5,8.5)) for m in(False,True) for s in(0,1)]
    with Pool(3,init) as P:R=list(P.imap(run,J))
    json.dump(R,open("detect/kboth.json","w"))
    for j,p,o,u,c,d in R:print("lamp",j[0] or "FREE","| tip","free" if j[1] is None else "6.5-8.5","| MIRROR" if j[2] else "|","| fit %.2f unseen %.2f clear %.0f%%"%(o,u,100*c),p,"moved -40 -20 20 40:",np.round(d,1).tolist() if 0 else [round(x,1) for x in d])
    init();import numpy as np,cv2;I=[]
    for L,t in(("near",None),("near",(6.5,8.5)),(None,None),(None,(6.5,8.5))):
        j,p,*_=max([r for r in R if r[0][0]==L and r[0][1]==t and not r[0][2]],key=lambda r:r[2]);im=cv2.imread("v/shadowboost/42718.png");kt5.GE["L"]["x"]=list(lamp(p,L));c=kt5.cast(PT[42718],hg(p),0,"x")-[900,0]
        for a,b in zip(n[:-1],n[1:]):
            z=c[a:b];z=z[np.isfinite(z).all(1)];cv2.polylines(im,[np.round((PT[42718][a:b]-[900,0])*16).astype(np.int32)],False,(80,220,255),1,16,4)
            if len(z)>1:cv2.polylines(im,[np.round(z*16).astype(np.int32)],False,(230,240,95),2,16,4)
        im=im[380:860,:787];cv2.putText(im,"lamp %s, tip %s"%(L or "free","free" if t is None else "6.5-8.5"),(10,30),0,.8,(255,255,255),2,16);I.append(im)
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(I[:2]),np.hstack(I[2:])]))
