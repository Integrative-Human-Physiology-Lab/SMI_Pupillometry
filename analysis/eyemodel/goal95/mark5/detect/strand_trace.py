# lashes as single strands from SINGLE frames over time. Parts taken from: WhiskEras (Betting 2020 / whiskeras-2.0): Steger centre lines, linking, stitching (cone that narrows with distance, angle, darkness on the joining line, shared root goes to both);
# KnotResolver: ambiguous way through a crossing decided by agreement with the other frames. Ours: every frame mapped to one reference frame by the tracked lash motion, a strand must be seen AS ONE PIECE in at least MINF of the frames.
import numpy as np,cv2,pickle,sys
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
import motion_paths as M
X=np.arange(787);MINF=.5
def motion(nm,fr):
    D=M.D;z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);q=min(D,key=lambda f:abs(f-fr));t0=F.index(q);k=z["fb"]<1.;T=z["tr"][:,k].astype(float);P=T[t0];lid=cv2.GaussianBlur(D[q]["lid"].astype(np.float32)[None],(0,0),12)[0];dd=P[:,1]-np.interp(P[:,0],X,lid);s=(dd>-15)&(dd<150)&(P[:,0]<740);T=T[:,s];P=T[t0];m=P.mean(0);B=np.c_[P-m,np.ones(len(P))];C=[]
    for t in range(len(F)):
        w=np.ones(len(P))
        for _ in range(5):c=np.linalg.lstsq(B*w[:,None],T[t]*w[:,None],rcond=None)[0];w=1/np.maximum(1,np.hypot(*(T[t]-B@c).T)/1.5)
        C.append(c)
    return dict(F=F,t0=t0,lid=lid,m=m,C=C)
fwd=lambda G,t,p:np.c_[p-G["m"],np.ones(len(p))]@G["C"][t]
def inv(G,t,p):c=G["C"][t];return (p-c[2])@np.linalg.inv(c[:2])+G["m"]
def clean(I):
    I=I.astype(np.float32);b=cv2.medianBlur(I.astype(np.uint8),31).astype(np.float32);g=cv2.dilate(((I>b+45)).astype(np.uint8),np.ones((5,7),np.uint8));n,l,s,_=cv2.connectedComponentsWithStats(g);g=np.isin(l,[i for i in range(1,n) if s[i,4]<700]).astype(np.uint8);return cv2.inpaint(I.astype(np.uint8),g,5,cv2.INPAINT_TELEA).astype(np.float32)
def ridges(I,sg=2.2,lo=.35):
    """Steger: sub-pixel centre points of dark lines. x,y,direction,strength"""
    A=cv2.GaussianBlur(I,(0,0),sg);ky=lambda dx,dy:cv2.sepFilter2D(A,cv2.CV_32F,*[{0:np.array([0,1,0.]),1:np.array([-.5,0,.5]),2:np.array([1,-2,1.])}[d] for d in(dx,dy)])
    gx,gy,xx,yy,xy=ky(1,0),ky(0,1),ky(2,0),ky(0,2),ky(1,1);th=.5*np.arctan2(2*xy,xx-yy);nx,ny=np.cos(th),np.sin(th);l=xx*nx**2+2*xy*nx*ny+yy*ny**2;t=-(gx*nx+gy*ny)/np.where(np.abs(l)<1e-6,1e-6,l);px,py=t*nx,t*ny
    k=(l*sg**2>lo*5)&(np.abs(px)<=.6)&(np.abs(py)<=.6);y,x=np.nonzero(k);d=np.stack([-ny[k],nx[k]],1);d[d[:,1]<0]*=-1;return np.c_[x+px[k],y+py[k]],d,(l*sg**2)[k]
def linkpts(P,d,s,L=3.2,ang=25):
    """follow a line point to point, strongest first, both ways, mutual direction agreement; each point used once"""
    if len(P)<5:return []
    T=cKDTree(P);nb=T.query_ball_point(P,L);used=np.zeros(len(P),bool);ca=np.cos(np.radians(ang));out=[]
    for i in np.argsort(-s):
        if used[i]:continue
        used[i]=True;W=[]
        for sgn in(1,-1):
            c=i;v=d[i]*sgn;w=[]
            while True:
                b=None;bs=9e9
                for j in nb[c]:
                    if used[j]:continue
                    q=P[j]-P[c];n=np.hypot(*q)
                    if n<.3:used[j]=True;continue
                    a=q@v/n;e=abs(d[j]@v)
                    if a<.75 or e<ca:continue
                    f=n+2*np.arccos(min(1,e))+2*np.arccos(min(1,a))
                    if f<bs:b,bs=j,f
                if b is None:break
                v=.7*v+.3*(d[b] if d[b]@v>0 else -d[b]);v/=np.hypot(*v);used[b]=True;w.append(b);c=b
            W.append(w)
        c=W[1][::-1]+[i]+W[0]
        if len(c)>=8:p=P[c];p=p if p[-1,1]>=p[0,1] else p[::-1];out.append(p)
    return out
def ends(c,n=14):
    a=c[:n];b=c[-n:];f=lambda q:(lambda v:v/np.hypot(*v))(q[-1]-q[0]);return c[0],f(a),c[-1],f(b)
def stitch(S,I,bg,reach=45,cmin=7,cmax=20,cd=25,maxad=20):
    S=[s for s in S]
    def score(a,b):
        _,_,p,u=ends(a);q,v,_,_=ends(b);g=q-p;d=np.hypot(*g)
        if d>reach or g@u<-3:return 9e9
        be=np.degrees(np.arccos(np.clip(u@v,-1,1)))
        if be>maxad and d>4:return 9e9
        if d>4:
            cone=max(cmin,cmax-(cmax-cmin)*d/cd);o=max(np.degrees(np.arccos(np.clip(g@u/d,-1,1))),np.degrees(np.arccos(np.clip(g@v/d,-1,1))))
            if o>cone and min(abs(np.cross(u,g)),abs(np.cross(v,g)))>2:return 9e9
            t=np.linspace(0,1,int(d)+2)[:,None];h=p+t*g;z=map_coordinates(bg-I,[h[:,1],h[:,0]],order=1);r=np.r_[map_coordinates(bg-I,a[-14:].T[::-1],order=1),map_coordinates(bg-I,b[:14].T[::-1],order=1)]
            if z.min()<.35*np.median(r):return 9e9
            return d+.6*be+.6*o
        return d+.2*be
    while len(S)>1:
        E=[(score(a,b),i,j) for i,a in enumerate(S) for j,b in enumerate(S) if i!=j and np.hypot(*(b[0]-a[-1]))<=reach];E=[e for e in E if e[0]<9e8]
        if not E:break
        us=set();n=[];rm=set()
        for c,i,j in sorted(E):
            if i in us or j in us:continue
            us|={i,j};rm|={i,j};n.append(np.r_[S[i],S[j]])
        S=[s for i,s in enumerate(S) if i not in rm]+n
    return [s for s in S if np.hypot(*(s[-1]-s[0]))>=16]
def res(c,st=2.):
    c=cv2.blur(np.ascontiguousarray(c,np.float32)[:,None],(1,5))[:,0].astype(float) if len(c)>9 else c;l=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))];q=np.arange(0,l[-1],st);return np.c_[np.interp(q,l,c[:,0]),np.interp(q,l,c[:,1])]
def frame_strands(I,G,t,x0=235,x1=750):
    J=clean(I);bg=cv2.GaussianBlur(cv2.morphologyEx(cv2.GaussianBlur(J,(0,0),1.5),cv2.MORPH_CLOSE,np.ones((31,31))),(0,0),8);P,d,s=ridges(J);r=inv(G,t,P);h=r[:,1]-np.interp(r[:,0],X,G["lid"]);k=(r[:,0]>x0)&(r[:,0]<x1)&(h>-12)&(h<200);S=linkpts(P[k],d[k],s[k]);return [res(inv(G,t,c)) for c in stitch(S,J,bg)]
def consensus(A,tol=2.6,minf=MINF,minlen=22):
    """A: list per frame of strands in reference coordinates. candidates = all of them; support = share of frames where ONE strand covers >=85 % of it"""
    n=len(A);TR=[[(cKDTree(c),c) for c in a] for a in A];C=[(t,c) for t,a in enumerate(A) for c in a];sup=[]
    def support(c):
        k=0
        for a in TR:
            for T,q in a:
                if q[:,0].max()<c[:,0].min()-3 or q[:,0].min()>c[:,0].max()+3:continue
                if (T.query(c)[0]<tol).mean()>=.85:k+=1;break
        return k/n
    # also shortened versions of long candidates: the longest piece with enough support
    K=[]
    for t,c in C:
        best=None
        for f in(1,.85,.7,.55,.4):
            m=int(len(c)*f)
            if m*2<minlen:break
            for a in {0,(len(c)-m)//2,len(c)-m}:
                q=c[a:a+m];u=support(q)
                if u>=minf and (best is None or m*u>best[0]):best=(m*u,q,u)
            if best:break
        if best:K.append(best)
    K.sort(key=lambda k:-k[0]);out=[]
    for sc,c,u in K:
        if all((cKDTree(o).query(c)[0]<tol+.6).mean()<.7 for o,_ in out):out.append((c,u))
    return out
def trim(c,n=4,m=10,ang=28):
    """cut the little hooks at the ends (last 8 px turning away from the 20 px before)"""
    f=lambda q:(q[-1]-q[0])/max(np.hypot(*(q[-1]-q[0])),1e-6)
    for _ in range(2):
        if len(c)>n+m+2 and f(c[-n-1:])@f(c[-n-m:-n])<np.cos(np.radians(ang)):c=c[:-n]
        c=c[::-1]
    return c
def bridge(S,G,imgs,reach=75,minf=.5):
    """the hair UNDER a crossing: two pieces of one hair with another hair over the gap. joined when a smooth curve runs on from one to the other (small turn, no S bend) and stays dark all along in at least minf of the single frames"""
    S=[(trim(c),u) for c,u in S];DK=[]
    for I in imgs:J=clean(I);DK.append(cv2.GaussianBlur(cv2.morphologyEx(cv2.GaussianBlur(J,(0,0),1.5),cv2.MORPH_CLOSE,np.ones((31,31))),(0,0),8)-cv2.GaussianBlur(J,(0,0),1.))
    f=lambda q:(q[-1]-q[0])/max(np.hypot(*(q[-1]-q[0])),1e-6);val=lambda t,c:(lambda h:map_coordinates(DK[t],[h[:,1],h[:,0]],order=1,mode="nearest"))(fwd(G,t,c))
    while True:
        E=[]
        for i,(a,_) in enumerate(S):
            for j,(b,_) in enumerate(S):
                g=b[0]-a[-1];d=np.hypot(*g)
                if i==j or d>reach or d<1:continue
                n=min(12,len(a),len(b));u=f(a[-n:]);v=f(b[:n]);w=g/d;A=lambda x,y:np.degrees(np.arctan2(x[0]*y[1]-x[1]*y[0],x@y));p,q=A(u,w),A(w,v);t=p+q
                if abs(t)>25 or max(abs(p),abs(q))>18 or (p*q<0 and min(abs(p),abs(q))>7):continue
                z=np.linspace(0,1,max(4,int(d/2)))[1:-1,None];h=(2*z**3-3*z**2+1)*a[-1]+(z**3-2*z**2+z)*d*u+(-2*z**3+3*z**2)*b[0]+(z**3-z**2)*d*v
                ok=np.mean([np.percentile(val(k,h),10)>.5*min(np.median(val(k,a[-n:])),np.median(val(k,b[:n]))) for k in range(len(imgs))])
                if ok>=minf:E.append((abs(t)+abs(p-q)*.5+.15*d,i,j,h,ok))
        if not E:break
        _,i,j,h,ok=min(E,key=lambda e:e[0]);c=(np.r_[S[i][0],h,S[j][0]],min(S[i][1],S[j][1],ok));S=[s for k,s in enumerate(S) if k not in(i,j)]+[c]
    S.sort(key=lambda s:-len(s[0]));o=[]
    for c,u in S:
        if all((cKDTree(q).query(c)[0]<3.4).mean()<.75 for q,_ in o):o.append((c,u))
    return o
def run(imgs,G,mf=MINF,br=True):A=[frame_strands(I,G,t) for t,I in enumerate(imgs)];S=consensus(A,minf=mf);return A,bridge(S,G,imgs) if br else S
def draw(I,G,S,Z=3,x0=235,x1=750):
    im=M.cl.apply(I);l=G["lid"][x0:x1];y0=max(0,int(l.min())-50);y1=int(l.max())+190;g=cv2.cvtColor(cv2.resize(im[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);h=g.copy()
    for n,s in enumerate(S):
        c=s[0] if isinstance(s,tuple) else s;p=((c-[x0,y0])*Z).astype(np.int32);cv2.polylines(h,[p],False,(0,0,0),6,cv2.LINE_AA);cv2.polylines(h,[p],False,tuple(int(q) for q in cv2.cvtColor(np.uint8([[[(n*47)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]),3,cv2.LINE_AA)
    return np.vstack([g,h])
MOVE=.012
TRUE={}   # frame -> true hair positions of the last plant
def plant(imgs,G,seed):
    """known hairs in the real video's noise, motion and lid: 7 crossing pairs + 4 singles, every hair also turns a little by itself; 3 broad shadows as traps"""
    r=np.random.default_rng(seed);H,W=imgs[0].shape;yy,xx=np.mgrid[0:H,0:W].astype(np.float32);W2=[]
    for t,I in enumerate(imgs):h=fwd(G,t,np.c_[xx.ravel(),yy.ravel()]).astype(np.float32);W2.append(cv2.remap(I.astype(np.float32),h[:,0].reshape(H,W),h[:,1].reshape(H,W),cv2.INTER_LINEAR))
    med=np.median(W2,0).astype(np.float32);bg=cv2.GaussianBlur(cv2.morphologyEx(med,cv2.MORPH_CLOSE,np.ones((45,45))),(0,0),15);hair=[]
    def add(x,lean,L,cur,sg,dp):s=np.linspace(0,1,60);y=np.interp(x,X,G["lid"])-6;a=lean+cur*s;dx=np.cumsum(np.sin(a))*L/60;dy=np.cumsum(np.cos(a))*L/60;hair.append(dict(c=np.c_[x+dx,y+dy],sg=sg,dp=dp,w=r.normal(0,MOVE),ph=r.uniform(0,6)))
    for x in np.linspace(275,640,7)+r.uniform(-8,8,7):
        a=np.interp(x,[260,680],[.0,.8]);o=r.uniform(.2,.45);L=r.uniform(80,150);gap=np.sin(o)*L*r.uniform(.35,.6);add(x,a+o/2,L,r.uniform(-.1,.35),r.uniform(1.6,3.),r.uniform(.2,.45));add(x+gap,a-o/2,L*r.uniform(.8,1.1),r.uniform(-.1,.35),r.uniform(1.6,3.),r.uniform(.2,.45))
    for x in r.uniform(260,690,4):add(x,np.interp(x,[260,680],[0,.8]),r.uniform(50,120),r.uniform(-.1,.3),r.uniform(1.6,3.),r.uniform(.15,.35))
    out=[];TRUE.clear();T=len(imgs);shad=[(r.uniform(280,650),r.uniform(-.2,.6)) for _ in range(3)]
    for t in range(T):
        A=np.ones((H,W),np.float32)
        for h in hair:
            w=h["w"]*np.sin(2*np.pi*t/T+h["ph"]);c=h["c"]-h["c"][0];c=c@np.array([[np.cos(w),np.sin(w)],[-np.sin(w),np.cos(w)]])+h["c"][0];p=fwd(G,t,c);TRUE.setdefault(t,[]).append(p);m=np.zeros((H,W),np.uint8);cv2.polylines(m,[(p*16).astype(np.int32)],False,255,1,cv2.LINE_AA,4);b=cv2.GaussianBlur(m.astype(np.float32),(0,0),h["sg"]);A*=1-h["dp"]*np.clip(b/(255/(h["sg"]*2.5066)),0,1)
        for x,a in shad:
            y=np.interp(x,X,G["lid"]);m=np.zeros((H,W),np.uint8);cv2.line(m,(int(x),int(y)),(int(x+170*np.sin(a)),int(y+170*np.cos(a))),255,1);A*=1-.18*np.clip(cv2.GaussianBlur(m.astype(np.float32),(0,0),9)/(255/22.6),0,1)
        h=inv(G,t,np.c_[xx.ravel(),yy.ravel()]).astype(np.float32);n=imgs[t].astype(np.float32)-cv2.remap(med,h[:,0].reshape(H,W),h[:,1].reshape(H,W),cv2.INTER_LINEAR);out.append(np.clip(cv2.GaussianBlur(bg,(0,0),1)*A+np.clip(n,-12,12),0,255).astype(np.uint8))
    return out,[h["c"] for h in hair]
def score(S,Tr,tol=3.):
    """per true hair: share of its length on its best single strand; per strand: share on its own best hair (switch = less than 75 %)"""
    S=[s[0] if isinstance(s,tuple) else s for s in S];Tr=[res(c) for c in Tr]
    if not S:return np.zeros(len(Tr)),np.zeros(0)
    cov=np.array([max((cKDTree(s).query(c)[0]<tol).mean() for s in S) for c in Tr]);pu=np.array([max((cKDTree(c).query(s)[0]<tol).mean() for c in Tr) for s in S]);return cov,pu
if __name__=="__main__":
    W=("mt4a",50006),("mt4",50040);pic=[];R={}
    for nm,fr in W:
        G=motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];CV=[];PU=[];C1=[];P1=[]
        for sd in range(3):
            J,Tr=plant(I,G,sd);A,S=run(J,G);c,p=score(S,Tr);CV.append(c);PU.append(p);q=[score(a,Tr) for a in A];C1.append(np.mean([z[0].mean() for z in q]));P1.append(np.mean([(z[1]<.75).mean() for z in q]))
            if sd==0:pic.append(np.vstack([draw(J[G["t0"]],G,Tr),draw(J[G["t0"]],G,S)[draw(J[G["t0"]],G,S).shape[0]//2:]]))
        c=np.concatenate(CV);p=np.concatenate(PU);print(nm,"PLANT hairs",len(c),"| length found in one piece: mean %.2f, >=80 %%: %d"%(c.mean(),(c>=.8).sum()),"| strands",len(p),"wrong or switched %d"%(p<.75).sum(),"| one frame alone: length %.2f, wrong %.2f"%(np.mean(C1),np.mean(P1)),flush=True)
        A,S=run(I,G);R[nm]=dict(G=G,A=A,S=S);print(nm,"REAL strands",len(S),"lengths",sorted([2*len(c) for c,_ in S],reverse=True),"| pieces per frame %d"%np.mean([len(a) for a in A]),flush=True);cv2.imwrite(f"nets/strands_{nm}.png",draw(I[G["t0"]],G,S));cv2.imwrite(f"nets/strands_{nm}_plant.png",pic[-1])
    pickle.dump(R,open("detect/strands_video.pkl","wb"))
