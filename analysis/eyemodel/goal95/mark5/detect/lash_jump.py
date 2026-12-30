# tracer on the votes (one per opening, 12 directions), with Whisk-style jumps over crossings: go straight on up to 10 px, all exits looked at, turn <= 20 deg, direction kept from before the crossing. start >= .35, follow >= .28 (strict level: scrambled openings give ~0). control = scrambled openings, and confirmation in the other half
import pickle
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_round.py").read().split("def find(")[0];exec(s)
from scipy.ndimage import map_coordinates
HI,LO=.35,.28
def samp(V,x,th):   # vote at x (N,2 local) for direction th; direction read between the two nearest bins
    b=((th+np.pi/2)%np.pi)/np.pi*NB;q=b.astype(int)%NB;return map_coordinates(V.max(0) if V.ndim==2 else V,[q,x[:,1],x[:,0]],order=1,mode="constant") if False else V[q,np.clip(x[:,1].round().astype(int),0,H-1),np.clip(x[:,0].round().astype(int),0,W-1)]
turn=np.deg2rad(np.arange(-15,15.1,2.5));side=np.arange(-1.,1.1,.5)
def walk(V,p,th):
    P=[p];TH=[th];gap=0;J=0
    for _ in range(320):
        best=None
        for step in ([1.5] if not gap else [])+[0]:
            if step:
                t2=th+turn;c=p+step*np.stack([np.cos(t2),np.sin(t2)],1);v=samp(V,c,t2)-.10*np.abs(turn)/turn.max();k=int(v.argmax())
                if samp(V,c[k:k+1],t2[k:k+1])[0]>=LO:best=(c[k],t2[k],0);break
            else:   # jump: direction = mean over the last 8 px
                base=np.arctan2(*(P[-1]-P[max(0,len(P)-7)])[::-1]) if len(P)>4 else th;C2=[]
                for d in np.arange(2.5,10.1,1.):
                    for a in np.deg2rad(np.arange(-20,20.1,4)):
                        c=p+d*np.array([np.cos(base+a),np.sin(base+a)]);v=samp(V,np.stack([c,c+2*np.array([np.cos(base+a),np.sin(base+a)]),c+4*np.array([np.cos(base+a),np.sin(base+a)])]),np.full(3,base+a))
                        if v.min()>=LO:C2.append((v.mean()-.015*d-.2*abs(a)/.35,c,base+a))
                if C2:b_=max(C2,key=lambda q:q[0]);best=(b_[1],b_[2],1)
        if best is None:break
        p,th,j=best;J+=j;P.append(p);TH.append(th)
        if not(8<p[0]<W-8 and 8<p[1]<H-8):break
    return P,J
def trace(V):
    P_=V.max(0);used=np.zeros((H,W),bool);o=[];order=np.argwhere((P_>=HI)&bd&(dkA<28));order=order[np.argsort(-P_[order[:,0],order[:,1]])]
    for y,x in order:
        if used[y,x]:continue
        q=int(V[:,y,x].argmax());th=(q+.5)*np.pi/NB-np.pi/2;a,ja=walk(V,np.array([x,y],float),th);b_,jb=walk(V,np.array([x,y],float),th+np.pi);X=np.array(b_[::-1]+a[1:]);
        m=np.zeros((H,W),np.uint8);cv2.polylines(m,[X.round().astype(np.int32)],False,1,3);
        if len(X)<8 or np.hypot(*np.diff(X,axis=0).T).sum()<18:used[max(0,y-1):y+2,max(0,x-1):x+2]=1;continue
        inside=used[X[:,1].round().astype(int).clip(0,H-1),X[:,0].round().astype(int).clip(0,W-1)].mean();used|=m>0
        if inside>.5:continue
        o.append((X,ja+jb))
    return o
k0=np.zeros((H,W),np.uint8);[cv2.polylines(k0,[np.round(c-lo).astype(np.int32)],False,1,1) for c in C];dkA=cv2.distanceTransform(1-k0,cv2.DIST_L2,5)
def conf(X,V):x=gf(X,1.5,axis=0,mode="nearest");d=np.gradient(x,axis=0);th=np.arctan2(d[:,1],d[:,0]);D3=np.stack([cv2.dilate(v,K) for v in V]);return float((np.maximum.reduce([samp(D3,x,th+t) for t in(-.26,0,.26)])>=LO).mean())
TA=trace(VA);cA=np.array([conf(x,VB) for x,_ in TA]);TN=trace(NA);cN=np.array([conf(x,VB) for x,_ in TN]) if TN else np.zeros(0);ok=[(x+lo,j,c) for (x,j),c in zip(TA,cA) if c>=.6];ln=lambda x:np.hypot(*np.diff(x,axis=0).T).sum()
print("half 1: traces %d, confirmed (>= .6 of the length) in half 2: %d | scrambled: %d traces, confirmed %d"%(len(TA),len(ok),len(TN),(cN>=.6).sum()));print("lengths px 25/50/75/max",np.percentile([ln(x) for x,_,_ in ok],[25,50,75,100]).round().tolist(),"| with a jump: %d"%sum(j>0 for _,j,_ in ok))
def cover(c,T,r=2.5):
    from scipy.spatial import cKDTree;t=[cKDTree(x) for x in T];f=[(k.query(c)[0]<r).mean() for k in t];return max(f)
T=[x for x,_,_ in ok];cv=np.array([cover(np.asarray(c,float),T) for c in C]);cn=np.array([cover(c,T) for c in CN]);print("the 22 confirmed lashes: followed by ONE trace over >= 80 %% of their length: %d of 22 (mean %.2f); the 20: %d of 20 (mean %.2f)"%((cv>=.8).sum(),cv.mean(),(cn>=.8).sum(),cn.mean()));pickle.dump(dict(T=ok,lo=lo),open("detect/lash_jump.pkl","wb"))
h=62200;X=np.concatenate(OUT[h]["X"]);c=np.linalg.lstsq(np.c_[A,np.ones(len(A))],X,rcond=None)[0];I=cv2.createCLAHE(3,(6,6)).apply(cv2.imread(f"fresh2/{h}.png",0));x0,y0=(X.min(0)-40).astype(int).clip(0);Z=2.6;B=cv2.cvtColor(cv2.resize(I[y0:y0+330,x0:x0+560],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);O=B.copy()
for i,(x,j,_) in enumerate(ok):x=gf(x,2.5,axis=0,mode="nearest");col=cv2.cvtColor(np.uint8([[[int(i*67)%180,190,255]]]),cv2.COLOR_HSV2BGR)[0,0];cv2.polylines(O,[(((np.c_[x,np.ones(len(x))]@c)-[x0,y0])*Z*8).round().astype(np.int32)],False,tuple(int(v) for v in col),1,cv2.LINE_AA,3)
cv2.imwrite("nets/lash_jump.png",np.vstack([B,O]))
