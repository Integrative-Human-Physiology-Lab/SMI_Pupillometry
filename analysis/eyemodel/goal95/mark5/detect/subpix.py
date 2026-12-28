# sub-pixel line centres (Steger's idea: centre + width + unequal sides fitted, so a brighter side does not pull the line). profile averaged along the line, blurred bar + sloped background, least squares.  refine(img, pts) -> pts, shift, width, contrast, sd of the shift
import numpy as np,cv2
def mc(g,yx,order=3,mode="nearest"):return cv2.remap(np.asarray(g,np.float32),np.asarray(yx[1],np.float32)[None],np.asarray(yx[0],np.float32)[None],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)[0]
X=np.arange(-9,9.01,.5)
def normals(p):t=np.gradient(p,axis=0);t=np.stack([np.convolve(np.pad(t[:,k],3,mode="edge"),np.ones(7)/7,"valid") for k in(0,1)],1);t/=np.maximum(np.hypot(*t.T),1e-6)[:,None];return np.c_[-t[:,1],t[:,0]]
def refine(g,p,L=3.,it=12,noise=1.5,step=2.):
    n=normals(p);V=np.stack([mc(g,(p+s*n).T[::-1],order=3,mode="nearest") for s in X],1);w=np.exp(-.5*(np.arange(-9,10)*step/ (L*step))**2);w/=w.sum();V=np.stack([np.convolve(np.pad(V[:,j],9,mode="edge"),w,"valid") for j in range(len(X))],1)
    N=len(p);q=np.c_[np.zeros(N),np.full(N,2.)];W=np.exp(-.5*(X/6)**2)[None]
    def model(m,s):   # linear parts solved inside: offset, slope, step between the sides, depth
        G=np.exp(-.5*((X[None]-m[:,None])/s[:,None])**2);from scipy.special import erf;S=erf((X[None]-m[:,None])/(1.414*s[:,None]));B=np.stack([np.ones_like(G),np.broadcast_to(X[None]/9,G.shape),S,-G],2);BW=B*W[...,None];A=np.einsum("nxi,nxj->nij",BW,B)+1e-4*np.diag([1e-3,20,40,1e-3])[None];c=np.linalg.solve(A,np.einsum("nxi,nx->ni",BW,V)[...,None])[...,0];return np.einsum("nxi,ni->nx",B,c),c
    best=None
    for s0 in(1.5,2.2,3.2):
        for m0 in np.arange(-3,3.1,1):
            f,c=model(np.full(N,m0),np.full(N,s0));e=((V-f)**2*W).sum(1)+1e6*(c[:,3]<=0);best=(e,np.full(N,m0),np.full(N,s0)) if best is None else (np.minimum(e,best[0]),np.where(e<best[0],m0,best[1]),np.where(e<best[0],s0,best[2]))
    _,m,s=best;m=m.copy();s=s.copy()
    for _ in range(it):
        f,c=model(m,s);fm,_=model(m+.02,s);fs,_=model(m,s+.02);J=np.stack([(fm-f)/.02,(fs-f)/.02],2);JW=J*W[...,None];A=np.einsum("nxi,nxj->nij",JW,J)+np.array([[.5,0],[0,2.]]);d=np.linalg.solve(A,(np.einsum("nxi,nx->ni",JW,V-f)-np.c_[.0*m,.1*(s-2.2)])[...,None])[...,0];m=np.clip(m+np.clip(d[:,0],-.7,.7),-5,5);s=np.clip(s+np.clip(d[:,1],-.5,.5),.9,5)
    f,c=model(m,s);sd=np.sqrt(np.linalg.inv(A)[:,0,0]*(noise**2/(2*L))*2);return p+m[:,None]*n,m,s,c[:,3],sd
if __name__=="__main__":   # truth test: dark blurred curved hairs drawn into real pictures at known sub-pixel places, with noise; old whole-pixel snapping beside it
    import json;rng=np.random.default_rng(0);F=[f for _,f in json.load(open("frames.json"))];E={"old snap":[],"sub-pixel":[]};SD=[]
    for k in range(150):
        f=int(rng.choice(F));I=cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32);x0,y0=rng.uniform(250,620),rng.uniform(520,680);a=rng.uniform(.3,1.4);t=np.linspace(0,1,50);P=np.c_[x0+90*t*np.cos(a)+12*t*t,y0+90*t*np.sin(a)];yy,xx=np.mgrid[int(y0)-30:int(y0)+130,int(x0)-30:int(x0)+150];Q=np.c_[xx.ravel(),yy.ravel()].astype(float);d=np.full(len(Q),1e9)
        for u,v in zip(P[:-1],P[1:]):ab=v-u;q=np.clip(((Q-u)@ab)/(ab@ab),0,1);d=np.minimum(d,np.hypot(*(Q-u-q[:,None]*ab).T))
        w,al,b=rng.uniform(1.5,4.5),rng.uniform(.25,.6),rng.uniform(1.4,2.2);m=np.zeros(I.shape,np.float32);from scipy.special import erf;m[yy.ravel(),xx.ravel()]=al*.5*(erf((d+w/2)/(1.414*b))-erf((d-w/2)/(1.414*b)));J=I*(1-m)+rng.normal(0,1.5,I.shape);J=np.clip(J,0,255).round().astype(np.uint8);st=P+normals(P)*(rng.uniform(-2.5,2.5)+np.interp(t,[0,.5,1],rng.normal(0,.7,3)))[:,None]
        g=cv2.GaussianBlur(np.minimum(cv2.medianBlur(J,3),190).astype(np.float32),(0,0),.7);N=normals(P);r,_,_,_,sd=refine(g,st);E["sub-pixel"].append(((r-P)*N).sum(1)[5:-5]);SD.append(sd[5:-5])
        h=cv2.GaussianBlur(np.minimum(cv2.medianBlur(J,3),190).astype(np.float32),(0,0),1.5);h=np.log(cv2.GaussianBlur(h,(0,0),8)+4)-np.log(h+4);n=normals(st);s=np.arange(-6,7);V=cv2.GaussianBlur(np.stack([mc(h,(st+z*n).T[::-1],order=1) for z in s],1).astype(np.float32),(1,21),5);o=s[V.argmax(1)].astype(float);o=np.convolve(np.pad(o,5,mode="edge"),np.ones(11)/11,"valid");E["old snap"].append(((st+o[:,None]*n-P)*N).sum(1)[5:-5])
    for k,e in E.items():a=np.concatenate(e);print("%-10s mean |error| %.3f px, median %.3f, 90%% %.2f, bias %+.3f, within .2 px %.0f%%"%(k,abs(a).mean(),np.median(abs(a)),np.percentile(abs(a),90),np.median(a),100*(abs(a)<.2).mean()))
    a,s=np.concatenate(E["sub-pixel"]),np.concatenate(SD);q=np.quantile(s,[0,.25,.5,.75,1]);print("by own error bar:",[(round(float(np.median(s[(s>=u)&(s<=v)])),2),round(float(np.median(abs(a[(s>=u)&(s<=v)]))),3)) for u,v in zip(q[:-1],q[1:])])
