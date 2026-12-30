# WhiskEras "stitching II": a strand that does not reach the lid gets the upper part of the strand it grows out of; BOTH then own the shared part. numbers from their paper/code (cone 20 deg, angle 20 deg, 50 px), scaled choices below tested on planted pairs with a shared root
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np,cv2,pickle
from multiprocessing import Pool
import strand_trace as S
from scipy.spatial import cKDTree
R0=S.ridges
def rid(I,sg=None,lo=None,W=(1.6,2.6,4.)):
    P,d,s=R0(I,W[0],.2)
    for w in W[1:]:P2,d2,s2=R0(I,w,.2);q,j=cKDTree(P).query(P2);k=(q>4)|(np.abs((d2*d[j]).sum(1))<.85);P,d,s=np.r_[P,P2[k]],np.r_[d,d2[k]],np.r_[s,s2[k]]
    return P,d,s
S.ridges=rid
# plants + 6 pairs with a shared root
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_trace.py").read();a=src.index("def plant(");b=src.index("def score(",a);assert "    out=[];TRUE.clear()" in src[a:b];src=src[a:b].replace("    out=[];TRUE.clear()","""    KIND[:]=[0]*len(hair)
    for x in r.permutation(np.linspace(290,660,6))+r.uniform(-8,8,6):
        L_=r.uniform(90,150);an=np.interp(x,[260,680],[.0,.8]);f_=r.uniform(.25,.5);sp=np.radians(r.uniform(9,20));y0=np.interp(x,X,G["lid"])-6;s=np.linspace(0,1,60);cu=r.uniform(-.1,.35);w_=r.normal(0,MOVE);ph=r.uniform(0,6);sg_=r.uniform(1.6,3.);dp_=r.uniform(.2,.45)
        for q in(1,-1):aa=an+cu*s+q*sp*np.clip((s-f_)/.25,0,1);hair.append(dict(c=np.c_[x+np.cumsum(np.sin(aa))*L_/60,y0+np.cumsum(np.cos(aa))*L_/60],sg=sg_,dp=dp_,w=w_,ph=ph));KIND.append(1)
    out=[];TRUE.clear()""")
KIND=[];g=S.__dict__;g["KIND"]=KIND;exec(src,g)
def share(Q,G,imgs,reach=50.,cone=20.,maxa=20.,minh=14.,minf=.5):
    Q=[(S.trim(c),u) for c,u in Q];hh=lambda p:p[...,1]-np.interp(p[...,0],S.X,G["lid"]);DK=[]
    for I in imgs:J=S.clean(I);DK.append(cv2.GaussianBlur(cv2.morphologyEx(cv2.GaussianBlur(J,(0,0),1.5),cv2.MORPH_CLOSE,np.ones((31,31))),(0,0),8)-cv2.GaussianBlur(J,(0,0),1.))
    val=lambda t,c:(lambda h:S.map_coordinates(DK[t],[h[:,1],h[:,0]],order=1,mode="nearest"))(S.fwd(G,t,c));out=[];n=0
    for i in sorted(range(len(Q)),key=lambda i:hh(Q[i][0][0])):      # nearest to the lid first, so chains work
        c,u=Q[i];p=c[0];h0=hh(p)
        if h0<minh or len(c)<8:out.append((c,u,0));continue
        m=min(12,len(c));d=c[m-1]-p;d/=np.hypot(*d);best=None
        for j,(b,ub) in enumerate(Q):
            if j==i:continue
            tb=np.gradient(b,axis=0);tb/=np.maximum(np.hypot(*tb.T),1e-6)[:,None]
            for k in range(6,len(b)):
                g_=p-b[k];e=np.hypot(*g_)
                if e>reach or hh(b[0])>h0-12:continue
                al=np.degrees(np.arccos(np.clip(tb[k]@d,-1,1)))
                if al>maxa:continue
                if e>4 and max(np.degrees(np.arccos(np.clip(g_@d/e,-1,1))),np.degrees(np.arccos(np.clip(g_@tb[k]/e,-1,1))))>cone:continue
                co=e+.6*al
                if best is None or co<best[0]:
                    z=np.linspace(0,1,max(3,int(e/2)))[1:-1,None];hm=(2*z**3-3*z**2+1)*b[k]+(z**3-2*z**2+z)*e*tb[k]+(-2*z**3+3*z**2)*p+(z**3-z**2)*e*d
                    if len(hm) and np.mean([np.percentile(val(t,hm),10)>.5*min(np.median(val(t,b[max(k-10,0):k+1])),np.median(val(t,c[:m]))) for t in range(0,len(imgs),2)])<minf:continue
                    best=(co,np.r_[b[:k+1],hm,c],min(u,ub))
        if best is None:out.append((c,u,0))
        else:out.append((best[1],best[2],1));n+=1
    return out
def job(a):
    cv2.setNumThreads(1);nm,fr,sd=a;G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];J,Tr=S.plant(I,G,sd);kd=np.array(S.KIND);_,Q=S.run(J,G,.5);c0,p0=S.score(Q,Tr);Z=share(Q,G,J);c1,p1=S.score([(z[0],z[1]) for z in Z],Tr);ad=np.array([z[2] for z in Z]);T=[S.res(c) for c in Tr];ok=[]
    for z in Z:
        if z[2]:ok.append(max((cKDTree(t).query(z[0])[0]<3).mean() for t in T)>=.85)
    return nm,kd,c0,c1,(p0<.75).sum(),len(p0),(p1<.75).sum(),len(p1),ok
if __name__=="__main__":
    J=[(nm,fr,sd) for nm,fr in(("mt4a",50006),("mt4",50040)) for sd in range(40,45)]
    with Pool(8) as p:R=p.map(job,J,chunksize=1)
    kd=np.concatenate([r[1] for r in R]);c0,c1=(np.concatenate([r[i] for r in R]) for i in(2,3))
    for k,t in((1,"hairs sharing a root"),(0,"all other hairs")):m=kd==k;print("%-22s %3d | length in one strand %.2f -> %.2f | whole (>= .8) %d -> %d"%(t,m.sum(),c0[m].mean(),c1[m].mean(),(c0[m]>=.8).sum(),(c1[m]>=.8).sum()))
    ok=sum((r[8] for r in R),[]);print("wrong strands %d of %d -> %d of %d | shared parts added %d, right %d"%(sum(r[4] for r in R),sum(r[5] for r in R),sum(r[6] for r in R),sum(r[7] for r in R),len(ok),sum(ok)))
