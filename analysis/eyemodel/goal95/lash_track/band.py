from com import *
import itertools,time
BX,BY,BW,BH=900,0,960,1080      # wide crop, raw px
_F=None;_c={}
def full(c,f):
    global _F
    if _F is None:_F=np.load("../phone_map/full.npz")
    if (c,f) not in _c:
        a=CL[c][0]-OFF.get(CL[c][0],0);
        if ("v",c) not in _c:_c[("v",c)]=_F[str(a)]
        im=_c[("v",c)][f-a][BY:BY+BH,BX:BX+BW];_c[(c,f)]=np.clip(hp(im,14),-3.,1.2)   # bright skin glints count little
    return _c[(c,f)]
def warpT(h,cen,A,w,hh,s):      # template of size (w,hh) px around cen, deformed by A (frame i -> j), at scale 1/s, as it would look in j
    Ai=np.linalg.inv(A);x,y=np.meshgrid(np.arange(-w/2,w/2,s),np.arange(-hh/2,hh/2,s));p=np.stack([x,y],-1)@Ai.T;return cv2.remap(h,(p[...,0]+cen[0]).astype(np.float32),(p[...,1]+cen[1]).astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE)
def mat(r,sx,sy,k):a=np.radians(r);return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@np.array([[sx,k],[0,sy]])
def match(hi,hj,cen,w=300,hh=150,s=4,near=None,rad=None,R=(-24,-16,-8,0,8,16,24),SY=(.6,.75,.9,1.05,1.25,1.5),SX=(.94,1.06),SK=(-.25,0,.25)):
    J=cv2.resize(hj,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA);hb=cv2.GaussianBlur(hi,(0,0),s*.4);best=(-1,);
    for r,sy,sx,k in itertools.product(R,SY,SX,SK):
        A=mat(r,sx,sy,k);t=warpT(hb,cen,A,w,hh,s).astype(np.float32);q=cv2.matchTemplate(J,t,cv2.TM_CCOEFF_NORMED)
        if near is not None:
            y,x=np.mgrid[0:q.shape[0],0:q.shape[1]];q=np.where(np.hypot((x+t.shape[1]/2)*s-near[0],(y+t.shape[0]/2)*s-near[1])<rad,q,-1)
        m=q.max()
        if m>best[0]:v,u=np.unravel_index(q.argmax(),q.shape);best=(float(m),A,np.array([(u+t.shape[1]/2)*s,(v+t.shape[0]/2)*s]),(r,sy,sx,k))
    return best
def fine(hi,hj,cen,A,c2,w,hh):   # polish the 6 numbers at full detail
    a=cv2.GaussianBlur(hi,(0,0),1.5);b=cv2.GaussianBlur(hj,(0,0),1.5);x,y=np.meshgrid(np.arange(-w/2,w/2,3),np.arange(-hh/2,hh/2,3));P=np.stack([x.ravel(),y.ravel()],1);S=lambda I,Q:cv2.remap(I,Q[:,0].astype(np.float32)[None],Q[:,1].astype(np.float32)[None],1,borderMode=cv2.BORDER_REPLICATE)[0]
    T=S(a,P+cen);T=(T-T.mean())/T.std();f=lambda q:float((T*((v:=S(b,P@np.array([[q[0],q[1]],[q[2],q[3]]]).T+q[4:]))-v.mean())).mean()/(v.std()+1e-6))
    p=np.r_[A.ravel(),c2].astype(float);st=np.array([.05,.05,.05,.05,4,4.]);v0=f(p)
    while st[4]>.2:
        ok=False
        for k in range(6):
            for g in(1,-1):
                q=p.copy();q[k]+=g*st[k];v=f(q)
                if v>v0:v0,p,ok=v,q,True
        if not ok:st/=2
    return v0,p[:4].reshape(2,2),p[4:]
if __name__=="__main__":
    P=json.load(open("../../physics/data/partly.json"));LN=["K1","K2","K3","N4","N5"];L={int(g):{k:np.array(v,float)+[235-BX,-BY] for k,v in q.items() if k in LN} for g,q in P.items()};cl={50009:0,50041:0,42616:1,42955:2}
    for i,j in((50009,50041),(50041,50009),(50009,42616),(42616,42955),(50009,42955)):
        t=time.time();A=np.vstack(list(L[i].values()));cen=np.median(A,0)
        for w,hh in((300,150),(360,190)):
            b=match(full(cl[i],i),full(cl[j],j),cen,w,hh);v,M,c2=fine(full(cl[i],i),full(cl[j],j),cen,b[1],b[2],w,hh)
            e={}
            for k in LN:
                q=(L[i][k]-cen)@M.T+c2;D=np.linalg.norm(q[:,None]-L[j][k][None],axis=-1).min(1);e[k]=(round(float(np.median(D)),1),min(LN,key=lambda z:np.median(np.linalg.norm(q[:,None]-L[j][z][None],axis=-1).min(1))))
            print(i,"->",j,(w,hh),"score %.2f -> %.2f"%(b[0],v),b[3],"moved",(c2-cen).round().tolist(),"distance to hand line, nearest:",e,"%.0fs"%(time.time()-t),flush=True)
