# rough stroke -> Lash network ridge: 60 points, sideways search, smoothest bright path (same maths goes in the page)
from visible import *
def clean(p,f,R=16,lam=.04,n=60):
    A=cv2.GaussianBlur(cv2.imread(D+f"v/lashnet/{f}.png",0).astype(np.float32)/255,(0,0),1.2);q=rs(p,n)
    for _ in range(4):q[1:-1]=(q[:-2]+2*q[1:-1]+q[2:])/4
    d=np.gradient(q,axis=0);nn=np.c_[-d[:,1],d[:,0]]/np.maximum(np.hypot(*d.T),1e-6)[:,None];o=np.arange(-R,R+1);Z=q[:,None]+o[None,:,None]*nn[:,None];v=cv2.remap(A,Z[...,0].astype(np.float32),Z[...,1].astype(np.float32),1)-.0006*np.abs(o)
    c=v[0].copy();B=[]
    for i in range(1,n):
        t=c[None]-lam*np.abs(o[:,None]-o[None])-1e3*(np.abs(o[:,None]-o[None])>2);b=t.argmax(1);B.append(b);c=t.max(1)+v[i]
    k=[int(c.argmax())]
    for b in B[::-1]:k.append(int(b[k[-1]]))
    k=np.array(k[::-1]);w=q+o[k][:,None]*nn
    for _ in range(6):w[1:-1]=(w[:-2]+2*w[1:-1]+w[2:])/4
    return w,float(v[np.arange(n),k].mean())
if __name__=="__main__":
    R=[]
    for q in m.values():
        if q["kind"]!="lash":continue
        for k,v in q["keys"].items():
            f=int(k);p=np.array(v)-[900,0];w,s=clean(p,f);a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);N=cv2.cvtColor(cv2.imread(D+f"v/lashnet/{f}.png",0),8);C=p.mean(0);x0,y0=max(int(C[0])-90,0),max(int(C[1])-90,0);o=[]
            for g,ln in((a,0),(N,0),(a,1)):
                g=cv2.resize(g[y0:y0+180,x0:x0+180],None,fx=2.4,fy=2.4,interpolation=2)
                if ln:
                    for z,c in((p,(94,224,94)),(w,(255,120,255))):cv2.polylines(g,[((z-[x0,y0]+.5)*2.4).astype(np.int32)],0,c,1,16)
                o.append(g)
            cv2.putText(o[0],"%s f%d"%(q["name"],f-42699),(6,24),0,.7,(255,255,255),2);R.append(np.hstack(o));print(q["name"],f,"net under line %.2f"%s,"moved %.1f px"%np.hypot(*(w-rs(p,60)).T).mean())
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R)//2*2,2)]))
