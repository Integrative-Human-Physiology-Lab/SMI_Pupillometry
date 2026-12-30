s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/five_tricks.py").read();exec(s.split('\nif __name__=="__main__":')[0])
import cv2,os
if __name__=="__main__":
    R=pickle.load(open("detect/five_tricks.pkl","rb"));F_=R["grown"];Z=np.load("detect/_dir_tmp.npz");lo=Z["lo"];n=[3*len(x) for x in F_];print("grown lines: length px median %d, longest"%np.median(n),sorted(n)[-6:])
    r=np.random.default_rng(1);bad=[];good=[]
    for _ in range(4000):
        e=r.choice(ue);X=[rs(x) for x in FL[PK[e][0]] if len(x)>=12];i,j=r.integers(len(X),size=2)
        if i==j:continue
        d,k=cKDTree(X[j]).query(X[i]);u=int(d.argmin())
        if d.min()<2.5 and 5<=u<len(X[i])-5 and 5<=k[u]<len(X[j])-5:
            for y in(X[j][k[u]:][:5],X[j][:k[u]+1][::-1][:5]):
                z=np.vstack([X[i][u-4:u+1],y[1:]]);t=abs(np.degrees(np.arctan2(np.cross(z[4]-z[0],z[-1]-z[4]),(z[4]-z[0])@(z[-1]-z[4]))))
                if 12<t<60:bad.append(z)
            good.append(X[i][u-4:u+5])
        if len(bad)>500:break
    with ProcessPoolExecutor(12) as ex:
        go=lambda on,P,v:np.array([q for r_ in ex.map(sup,[(on,P[i:i+40],v) for i in range(0,len(P),40)]) for q in r_]);b,g=go(0,bad,ue),go(0,good,ue);print("T12 at crossings of traced lines: straight through %.2f, wrong turn (12-60 deg) %.2f, n %d/%d"%(np.median(g),np.median(b),len(g),len(b)))
        for th in(.05,.1,.15,.2):print("   cut below %.2f: wrong turns cut %.2f, straight lines cut %.2f"%(th,(b<th).mean(),(g<th).mean()))
        w=[go(0,[x[max(0,min(k-4,len(x)-9)):][:9] for k in range(4,max(5,len(x)-4),2)],ue) for x in F_];print("weakest place along each grown line: median %.2f; lines with a place under .10: %d of %d"%(np.median([q.min() for q in w]),sum(q.min()<.1 for q in w),len(F_)))
    O=pickle.load(open("detect/strand_all.pkl","rb"));Cc=np.concatenate([np.asarray(c,float) for c in O["C"]]);H=np.asarray(Da["H"]);k=[int(h) for h in H if 62020<=h<=62039];h=max(k,key=lambda f:O["OUT"][f]["corr"] if f in O["OUT"] else 0);X=np.concatenate([np.asarray(x,float) for x in O["OUT"][h]["X"]]);A=np.c_[Cc,np.ones(len(Cc))];w=np.ones(len(X))
    for _ in range(6):c=np.linalg.lstsq(A*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-A@c).T)/.7))
    I=cv2.imread(f"fresh2/{h}.png",0);T=lambda x:np.c_[x,np.ones(len(x))]@c;P=np.concatenate([T(x) for x in F_]);x0,y0=np.maximum(P.min(0)-20,0).astype(int);x1,y1=(P.max(0)+20).astype(int);x1=min(x1,787);Zm=2.;cla=cv2.createCLAHE(2.5,(6,6));a=cv2.cvtColor(cv2.resize(cla.apply(I[y0:y1,x0:x1]),None,fx=Zm,fy=Zm,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);bb=a.copy();Tp=cKDTree(np.concatenate([rs(l,1.) for l in R["joined"]]))
    for i,x in enumerate(F_):
        q=((T(x)-[x0,y0])*Zm);old=Tp.query(x)[0]<3
        for j in range(len(q)-1):cv2.line(bb,tuple((q[j]*8).round().astype(int).tolist()),tuple((q[j+1]*8).round().astype(int).tolist()),(255,200,60) if old[j] else (60,150,255),1,cv2.LINE_AA,3)
        m=q[len(q)//2];cv2.putText(bb,"G%d"%i,tuple(m.round().astype(int).tolist()),0,.45,(0,0,0),3,cv2.LINE_AA);cv2.putText(bb,"G%d"%i,tuple(m.round().astype(int).tolist()),0,.45,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite("nets/five_check.png",np.vstack([a,bb]) if a.shape[1]>1.3*a.shape[0] else np.hstack([a,bb]));print("frame",h,a.shape)
