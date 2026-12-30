# as caster3d.py, but the hair rises from the lid edge: h = 1.36 + a*d + b*d^2 (d mm from the lid edge in the reference picture). Slope chosen ONLY by predicting unseen shadow frames; then one look per lamp at the lashes
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from caster_vs_lash import *
HG=np.array([1.4,1.8,2.2,2.6,3,3.4,3.8,4.3,4.9,5.6,6.4,7.4,8.6]);PF=[(a,b) for a in(.3,.6,.9,1.2,1.6,2.1,2.8) for b in(-.2,0,.2)]
def cand(K,Q,L,C,lid):
    """for every dark-map pixel: where the hair point would be seen at each height, and its distance from the lid edge"""
    o=[];g=np.gradient(lid)
    for k,q in zip(K,Q):
        y,x=np.nonzero(k>0);S=lift(np.c_[x,y]*2.,np.zeros(len(x)),C);u=[];d=[]
        for h in HG:X=caster(S,np.asarray(L,float),h,C);p=np.nan_to_num(proj(ry(rxx(X,-q[1],C),-q[0],C)),nan=-999.);i=np.clip(p[:,0],0,786).astype(int);u.append(p);d.append((p[:,1]-lid[i])/np.sqrt(1+g[i]**2)/66)
        o.append((y,x,np.stack(u).astype(np.float32),np.stack(d).astype(np.float32)))
    return o
def pick(cd,a,b):
    o=[]
    for y,x,u,d in cd:
        dd=np.clip(d,0,5);e=HG[:,None]-np.maximum(1.36+a*dd+b*dd**2,.3);s=(e[:-1]<=0)&(e[1:]>0);has=s.any(0);i=s.argmax(0);j=np.arange(len(x));t=np.clip(-e[i,j]/np.where(has,e[i+1,j]-e[i,j],1),0,1)[:,None];p=u[i,j]*(1-t)+u[i+1,j]*t;ok=has&(d[i,j]>-.3);p=np.where(ok[:,None],p/2+[100,200],-99);o.append((y,x,p.astype(np.float32)))
    return o
def go3(a):
    c,ln=a;ini();fr,_,U,D,K=data(c,30);n=len(fr);fa=np.array(fr);bl=np.arange(n)*4//n;C=layer.Dt[fr[0]]["ball"];f0=fr[int(np.hypot(*U.T).argmin())];ref=layer.Dt[f0]["xy"][::60];lid=layer.Dt[f0]["lid"];R={}
    cd=cand(K,poses(U,ref,C),LI[ln],C,lid)
    for ab in PF:
        m=pick(cd,*ab);v=[]
        for k in range(4):
            b=np.flatnonzero(bl==k);tr=[i for i in range(n) if abs(fa[b]-fr[i]).min()>5];v.append(score(D,m,b,learn(D,m,tr)[0]))
        R[ab]=v
    return c,ln,R
def look(a):
    c,ln,ab=a;ini();fr,_,U,D,K=data(c,12);C=layer.Dt[fr[0]]["ball"];f0=fr[int(np.hypot(*U.T).argmin())];m=pick(cand(K,poses(U,layer.Dt[f0]["xy"][::60],C),LI[ln],C,layer.Dt[f0]["lid"]),*ab);S,w=learn(D,m,range(len(fr)));W=w>.3*np.percentile(w[w>.5],90);o={}
    for src in("net","dark"):
        A,KA=lash(c,src);g={(x,y):cor(bp(S,.8),W,A,KA,x,y) for x in range(-40,41,4) for y in range(-40,41,4)};z=max(v for k_,v in g.items() if np.hypot(*k_)<=6);fz=np.array([v for k_,v in g.items() if np.hypot(*k_)>12]);o[src]=(z,float(np.nanpercentile(fz,95)),float(np.nanmax(fz)),float((fz>=z).mean()))
    return c,ln,ab,o,(S,W,int(W.sum()),f0)
if __name__=="__main__":
    with Pool(3) as P:
        Z=P.map(go3,[(c,l) for c in(0,1,4,3,2) for l in("near","far","free 15,10")],chunksize=1);best={}
        for l in("near","far","free 15,10"):
            A={c:{ab:np.mean(v) for ab,v in R.items()} for c,ln,R in Z if ln==l};tot={ab:np.mean([A[c][ab] for c in(0,1,4)]) for ab in PF};b=max(tot,key=tot.get);best[l]=b
            print("\n",l,"| one slope for clips 1,2,5:",b,"-> per clip",{c+1:round(float(A[c][b]),2) for c in A},"| best per clip",{c+1:(max(A[c],key=A[c].get),round(float(max(A[c].values())),2)) for c in A});print("    chosen on two clips, tested on the third:",{c+1:round(float(A[c][max(PF,key=lambda ab:np.mean([A[q][ab] for q in(0,1,4) if q!=c]))]),2) for c in(0,1,4)})
        Y=P.map(look,[(c,l,best[l]) for l in best for c in(0,1,4,3)],chunksize=1)
    pickle.dump((Z,best,Y),open("detect/caster_slope.pkl","wb"));print()
    for c,l,ab,o,x in Y:print("%-10s clip %d"%(l,c+1)," || ".join("%s: in place %+.2f, slid 95%% %+.2f max %+.2f, slid as good %.0f%%"%(s,*v[:3],100*v[3]) for s,v in o.items()))
    T=[]
    for c,l,ab,o,x in Y:
        if l!="near" or c==3:continue
        S,W,_,f0=x;g=cv2.createCLAHE(3,(8,8)).apply(cv2.imread(f"f/{f0}.png",0)[:,:787]);g=cv2.cvtColor(g,8);s=cv2.resize(np.where(W,S,0)[200:740,100:494],(787,1080));a=np.clip((s-1.5)/4,0,1)[...,None]*.85;q=np.hstack([g,(g*(1-a)+np.array([60,60,255])*a).astype(np.uint8)]);cv2.putText(q,"clip %d frame %d | red = hair from shadows, rising height"%(c+1,f0),(8,400),0,.9,(80,255,255),2);T.append(q[370:800])
    cv2.imwrite("nets/hair_from_shadows.png",np.vstack(T))
