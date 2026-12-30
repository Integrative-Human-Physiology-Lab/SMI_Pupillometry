# which lash casts the streak under lash 14 (clip 1)? each lash's OBSERVED line per frame, height root 1.36 -> tip h, 3 lamps, 2 rises; fit h on one half of the frames, distance to the streak on the other half. rivals: streak glued to the lid, streak = a shifted copy of the lash line itself (a second, blurred lash)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,cv2,gaze,fan_eye as E,shadow_heights as SH;from scipy.ndimage import gaussian_filter1d as gf
o,fr,off=pickle.load(open("detect/one_shadow.pkl","rb"));raw,_,_,q=o["50006:14"];LD=pickle.load(open("detect/layer_data.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[0];good=pickle.load(open("clean/detect/fan_data.pkl","rb"))[0];E.BALL[:]=np.array(E.G["T"][0])+[-2.78,0,0]
B={}
for i,f in enumerate(fr):
    if not np.isfinite(raw[i]).all() or raw[i].std()<.5 or f<49996:continue
    r=gf(raw[i],1);j=int(np.clip(r[:37].argmax(),1,35));p=off[j]+.5*(r[j-1]-r[j+1])/(r[j-1]-2*r[j]+r[j+1]-1e-9);Q=q[i][(q[i][:,0]>-900)&(np.arange(len(q[i]))>=6)]
    if len(Q)<6 or np.hypot(*np.diff(Q,axis=0).T).max()>25:continue
    d=np.gradient(Q,axis=0);t=np.c_[-d[:,1],d[:,0]]/np.hypot(*d.T)[:,None];t*=np.sign(t[:,:1]+1e-9);B[f]=SH.rs(Q+p*t,20)
F=sorted(B);print(len(F),"frames with a clear streak",F[0],F[-1]);h1,h2=F[:len(F)//2],F[len(F)//2:];H=np.arange(1.5,9.01,.1);u=np.linspace(0,1,24)
def dist(b,s):
    s=s[(s[:,0]>-900)]
    if len(s)<4:return 40.
    s=SH.rs(s,80);D=np.hypot(b[:,None,0]-s[None,:,0],b[:,None,1]-s[None,:,1]);return min(np.sqrt((D.min(1)[2:-2]**2).mean()),40.)
AX=dict(zip(F,gaze.clip_axes(0,F)));R=[]
for k in V:
    P={f:SH.rs(V[k][f] if V[k][f][0,1]<=V[k][f][-1,1] else V[k][f][::-1]) for f in F if f in V[k]}
    if sum(f in P for f in h1)<6 or sum(f in P for f in h2)<6:continue
    for l in("near","far","temporal"):
        for r in(1.,2.):
            T=np.array([[dist(B[f],SH.cast(E.lift(P[f],1.36+(h-1.36)*u**r),np.array(E.G["L"][l],float),AX[f])) if f in P else np.nan for f in F] for h in H]);a=np.array([f in h1 for f in F]);ja,jb=np.nanmean(T[:,a],1).argmin(),np.nanmean(T[:,~a],1).argmin();R.append((.5*(np.nanmean(T[ja,~a])+np.nanmean(T[jb,a])),k,l,r,H[ja],H[jb],np.nanmean(T[ja,a]),k in good))
R.sort(key=lambda x:x[0]);print("miss on unseen half px | lash | lamp | rise | height from 1st half, 2nd half | miss on own half | believable line")
for r in R[:14]:print("%.2f  %s %s %.0f  %.1f %.1f  %.2f %s"%r)
# rivals: rides with the lid line (shift), rides with each lash's picture line by a constant shift
lid=lambda f,x:np.interp(x,np.arange(787),np.asarray(LD[f]["lid"],float))
def rival(ref):
    o=[]
    for a,b in((h1,h2),(h2,h1)):
        a=[f for f in a if ref(f) is not None];b=[f for f in b if ref(f) is not None];S=np.mean([B[f]-ref(f) for f in a],0);o+=[dist(B[f],S+ref(f)) for f in b]
    return np.mean(o)
print("rides with the lid height: %.2f"%rival(lambda f:np.array([0,lid(f,400)])))
z=[]
for k in V:
    c={f:SH.rs(V[k][f] if V[k][f][0,1]<=V[k][f][-1,1] else V[k][f][::-1])[12] for f in F if f in V[k]}
    if min(sum(f in c for f in h1),sum(f in c for f in h2))>=6:z.append((rival(lambda f:c.get(f)),k))
z.sort();print("rides with a lash at a fixed shift, best:",[(round(a,2),k) for a,k in z[:5]]);
