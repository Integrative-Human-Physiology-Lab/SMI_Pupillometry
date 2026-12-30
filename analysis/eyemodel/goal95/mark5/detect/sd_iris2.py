# iris shadows, pupil size matched: pupil edge measured on the lower and side rays (never under the lid), every lit frame stretched ring by ring (pupil edge to iris border) onto the frame's own pupil; test with planted shadows
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_iris import *
from scipy.ndimage import map_coordinates as mc
A=np.radians(np.arange(5,176,3));RL=98.
def edge(g,c):            # half-level radius along each ray, circle fit; c quarter px
    g=cv2.GaussianBlur(g,(0,0),.8);c=np.array(c,float);R=None
    for _ in range(3):
        n=np.arange(35,85,.25);X=c[0]+np.cos(A)[:,None]*n;Y=c[1]+np.sin(A)[:,None]*n;v=mc(g,[Y,X],order=1,mode="nearest");lo=np.median(v[:,:20]);r=[]
        for i,q in enumerate(v):
            d=np.diff(cv2.GaussianBlur(q[None],(0,0),3)[0]);k=int(d.argmax());hi=np.median(q[min(k+14,180):min(k+30,199)]) if k<165 else np.nan;h=np.where(q[max(k-20,0):k+20]>(lo+hi)/2)[0];r.append(n[max(k-20,0)+h[0]] if len(h) and hi-lo>12 and hi<110 else np.nan)
        r=np.array(r);ok=np.isfinite(r)&(np.abs(r-np.nanmedian(r))<6)
        if ok.sum()<25:return None
        M=np.c_[np.cos(A),np.sin(A),np.cos(2*A),np.sin(2*A),np.ones(len(A))][:, [0,1,4]];s=np.linalg.lstsq(M[ok],r[ok],rcond=None)[0];c=c+s[:2];R=s[2]
    return c[0],c[1],R,float(np.std(r[ok]-M[ok]@s))
def fit(k,e,t):           # lit frame k with pupil e -> target pupil t
    dx,dy=XX-t[0],YY-t[1];r=np.hypot(dx,dy)+1e-6;q=np.where(r<t[2],r*e[2]/t[2],e[2]+(r-t[2])*(RL-e[2])/(RL-t[2]));return cv2.remap(np.asarray(Q[k]).astype(np.float32),(e[0]+dx/r*q).astype(np.float32),(e[1]+dy/r*q).astype(np.float32),1)
def lit(f,t,op,q=60,m=160):
    i=np.arange(N);ok=(np.hypot(P[:,0]/4-t[0],P[:,1]/4-t[1])<5)&(OP>op+.04)&(np.abs(i-f)>1500);c=np.where(ok)[0];c=c[np.linspace(0,len(c)-1,min(m*2,len(c))).astype(int)] if len(c) else c;S=[]
    for k in c:
        e=edge(np.asarray(Q[k]).astype(np.float32),P[k]/4)
        if e and e[3]<.8 and abs(e[2]-t[2])<7:S.append(fit(k,e,t))
    return (np.percentile(np.stack(S),q,axis=0),len(S)) if len(S)>=20 else (None,len(S))
def left(g,R,t):
    r=np.hypot(XX-t[0],YY-t[1]);z=(r>t[2]+1.5)&(r<84);d=cv2.GaussianBlur(g,(0,0),.8)/np.maximum(cv2.GaussianBlur(R,(0,0),.8),3);lo=z&(YY>t[1]+.5*t[2]);return d/np.median(d[lo]),z,lo,r
if __name__=="__main__":
    T=[];rng=np.random.default_rng(0)
    for f in(42620,42622,42624,42630,42646,42948):
        g=np.asarray(Q[f]).astype(np.float32);t=edge(g,P[f]/4)
        if not t:print(f,"no pupil edge");continue
        R,n=lit(f,t,OP[f])
        if R is None:print(f,"radius %.1f, only %d lit frames"%(t[2],n));continue
        d,z,lo,r=left(g,R,t);near=lo&(r<t[2]+5);s="%d: radius %.1f (fit %.2f), %d lit frames | lower iris spread %.1f %%, first 5 px beside the pupil: %.1f %% off, spread %.1f %%"%(f,t[2],t[3],n,100*np.std(d[lo]),100*(np.median(d[near])-1),100*np.std(d[near]))
        for a in(.05,.1,.2):
            e=[]
            for _ in range(12):
                an=rng.uniform(.25*np.pi,.75*np.pi);x0,y0=t[0]+np.cos(an)*(t[2]+3),t[1]+np.sin(an)*(t[2]+3);p=np.exp(-((XX-x0)*np.sin(an)-(YY-y0)*np.cos(an))**2/2/4**2)*(np.abs((XX-x0)*np.cos(an)+(YY-y0)*np.sin(an))<14);h=g*(1-a*p);m=(p>.8)&z&(r<t[2]+6);d2,_,_,_=left(np.round(h),R,t);e.append(np.median(1-d2[m])-np.median(1-d[m]))
            s+=" | planted %d %%: read %.1f"%(100*a,100*np.mean(e))
        print(s,flush=True);x0,y0=max(int(t[0])-95,0),max(int(t[1])-90,0);w=(slice(y0,y0+175),slice(x0,x0+190));c=[cv2.resize(np.clip(v,0,255).astype(np.uint8)[w],(570,525),interpolation=2) for v in((g-8)*2,(R-8)*2,np.where(z,d*170,0))];h=np.hstack(c);[cv2.putText(h,q,(8+570*i,24),0,.7,255,2) for i,q in enumerate((f"clip 2 frame {f-42608}" if f<42900 else f"frame {f}","lit iris, pupil size matched","light left"))];T.append(h)
    if T:cv2.imwrite("nets/chk.png",np.vstack(T[:4]))
