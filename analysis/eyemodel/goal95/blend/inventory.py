"""ideas 188/189 (Valentin): lash inventory from the LOW LID frames, where lashes lie spread flat. four separate blinks. plain dark-line filter (no training, nothing learnt from open-eye frames), same tracer as always.
every blink's frames are laid on one reference frame by one affine map each (no flow, so lines cannot be pulled onto each other). a line of the reference is kept with the number of OTHER blinks that show a line there (4 px, 20 deg, >= 60 % of its length).
control: the same lines moved 10-26 px along the lid"""
import json,pickle,numpy as np,cv2;from move import M,TOP;from tracer import trace,on,an,rs;from scipy.spatial import cKDTree;from concurrent.futures import ProcessPoolExecutor
B="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/blend/";FR=json.load(open(M+"frames.json"));Fs={c:[f for k,f in FR if k==c] for c in range(5)}
LOW={0:[28,29,30,31],1:[20,23],2:[48,49,50,51],4:[32]};REF=(2,49)
def bank():
    o=[]
    for k in range(12):
        t=k*np.pi/12;y,x=np.mgrid[-14:15,-14:15].astype(np.float32);u=x*np.cos(t)+y*np.sin(t);v=-x*np.sin(t)+y*np.cos(t);r=[]
        for s in(1.1,1.8):g=(v*v/s**2-1)*np.exp(-v*v/2/s**2)*np.exp(-u*u/2/6**2);g=g-g.mean();g=-g/np.abs(g).sum();r.append(g.astype(np.float32))
        o.append(r)
    return o
def img(f):return cv2.imread(f"{M}f/{f}.png",0)
def lines(f):
    I=np.minimum(img(f),190).astype(np.float32);I=np.log(I+12);I=cv2.resize(I,(576,648),interpolation=cv2.INTER_AREA);I=I-cv2.GaussianBlur(I,(0,0),9);sd=np.sqrt(cv2.GaussianBlur(I*I,(0,0),14))+.02;I=np.clip(I/sd,-3,3);p=np.stack([np.max([cv2.filter2D(I,-1,-g) for g in r],0) for r in bank()])
    y=TOP[f][np.minimum((np.arange(576)/.6).astype(int),786)]*.6;yy=np.arange(648)[:,None];p[:,(yy<y[None]-3)|(yy>y[None]+170)]=0;p[:,:,469:]=0;p[:,642:]=0;p=np.clip(p/P0,0,1);return f,[np.asarray(l[0] if isinstance(l,tuple) else l)[:,:2].astype(float) for l in trace(p.astype(np.float32),hi=.6,lo=.33,mn=14)]
P0=1.0
def align(f,r):
    def pre(g,s):I=np.log(np.minimum(img(g),190).astype(np.float32)+12);return cv2.GaussianBlur(I,(0,0),s)-cv2.GaussianBlur(I,(0,0),18)
    x=np.arange(960);y=np.pad(TOP[r][:787],(0,173),mode="edge");yy=np.arange(1080)[:,None];m=(yy>y[None]-10)&(yy<y[None]+220)&(yy<1070)&(x[None]>8)&(x[None]<780);Y,X=np.nonzero(m);Y,X=Y[::7],X[::7];a,b=pre(r,4),pre(f,4);best=(-1,)
    dy0=float(np.mean(TOP[f][:787]-TOP[r][:787]));sl=lambda g:np.polyfit(np.arange(787),TOP[g][:787],1)[0]
    for rot in(0,np.arctan(sl(f))-np.arctan(sl(r))):
        for dx in range(-90,91,4):
            for dy in range(-50,51,4):
                c,s=np.cos(rot),np.sin(rot);xx=(X-400)*c-(Y-850)*s+400+dx;yq=(X-400)*s+(Y-850)*c+850+dy0+dy;k=(xx>5)&(xx<780)&(yq>5)&(yq<1068)
                if k.mean()<.6:continue
                q=np.corrcoef(a[Y[k],X[k]],b[yq[k].astype(int),xx[k].astype(int)])[0,1]
                if q>best[0]:best=(q,np.float32([[c,-s,400+dx-400*c+850*s],[s,c,850+dy0+dy-400*s-850*c]]))
    W=best[1];cc=best[0]
    for s in(4,2.5,1.5):
        try:cc,W=cv2.findTransformECC(pre(r,s),pre(f,s),W,cv2.MOTION_AFFINE,(3,300,1e-6),m.astype(np.uint8),5)
        except cv2.error:print("   fine step failed at",s)
    return W,cc
def inv(W,l):A=W[:,:2];return (l-W[:,2])@np.linalg.inv(A).T
def sup(x,P,t=4.):return on(np.concatenate(P),np.concatenate([an(l) for l in P]),cKDTree(np.concatenate(P)),x,an(x),t).mean() if P else 0.
if __name__=="__main__":
    r=Fs[REF[0]][REF[1]];al=[(c,i,Fs[c][i]) for c in LOW for i in LOW[c]]
    with ProcessPoolExecutor(8) as ex:L=dict(ex.map(lines,[f for *_,f in al]))
    A={};
    for c,i,f in al:
        W,cc=align(f,r) if f!=r else (np.float32([[1,0,0],[0,1,0]]),1.);A[f]=W;L[f]=[rs(inv(W,l)) for l in L[f]];L[f]=[l for l in L[f] if len(l)>12];print(f"clip {c} frame {i}: {len(L[f])} lines, picture fits the reference {cc:.2f}")
    y=TOP[r];t=np.array([1.,np.polyfit(np.arange(787),y[:787],1)[0]]);t/=np.hypot(*t);out=[];k=[];n0=len(L[r])
    for l in L[r]:
        s={c:max(sup(l,L[Fs[c][i]]) for i in LOW[c]) for c in LOW if c!=REF[0]};out.append((l,s))
        for d in(-26,-18,-10,10,18,26):k.append(sum(max(sup(l+t*d,L[Fs[c][i]]) for i in LOW[c])>=.6 for c in LOW if c!=REF[0]))
    n=np.array([sum(v>=.6 for v in s.values()) for _,s in out]);k=np.array(k);print("lines in the reference",n0)
    for q in(1,2,3):print(f"  come back in >= {q} of the 3 other blinks: {(n>=q).sum()} ({100*(n>=q).mean():.0f} %) | moved sideways (control) {100*(k>=q).mean():.0f} %")
    for c in LOW:
        if c!=REF[0]:print("  blink of clip",c,"shows",sum(s[c]>=.6 for _,s in out),"of",n0)
    keep=[(l,int(m)) for (l,_),m in zip(out,n) if m>=2];keep.sort(key=lambda q:q[0][np.argmin(np.abs(q[0][:,1]-np.interp(q[0][:,0],np.arange(787),y[:787]))),0]);pickle.dump(dict(ref=r,lines=keep,maps=A,all=out),open(B+"inventory.pkl","wb"));print("INVENTORY",len(keep))
    cl=cv2.createCLAHE(3,(8,8));pal=[(80,200,255),(120,230,120),(255,180,90),(210,140,255),(90,120,255),(230,230,90)];S=[]
    for c,i in((2,49),(0,30),(1,23),(4,32)):
        f=Fs[c][i];W=np.linalg.inv(np.vstack([A[f],[0,0,1]]))[:2] if 0 else A[f];a=cv2.cvtColor(cl.apply(img(f)),8);a=cv2.resize(a[:,:787],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);p=a.copy()
        for j,(l,m) in enumerate(keep):
            q=(l@W[:,:2].T+W[:,2])*2;cv2.polylines(a,[q.round().astype(np.int32)],False,pal[j%6],3,cv2.LINE_AA);e=q[np.argmax(q[:,1])]+[4,16+(j%2)*18]
            for cc,w in(((0,0,0),5),(pal[j%6],2)):cv2.putText(a,str(j+1),tuple(e.astype(int).tolist()),0,.7,cc,w,cv2.LINE_AA)
        y0=int(np.clip(TOP[f][:787].min()*2-60,0,1240));z=np.vstack([p[y0:y0+860],np.full((6,1574,3),90,np.uint8),a[y0:y0+860]]);cv2.putText(z,f"blink {(2,0,1,4).index(c)+1} (clip {c}, frame {i})",(16,46),0,1.3,(255,255,255),3);S.append(z)
    cv2.imwrite("inventory.png",np.vstack([np.hstack(S[:2]),np.hstack(S[2:])]))
