"""Root line from the image: the LOWER ends of traced lashes (contrast >= 4, >= 25 px, lash evidence, end direction within 60 deg of the contact line's normal) as a height above the contact line, vs x."""
from gc_metric import *
from scipy.interpolate import UnivariateSpline
b=DA.border531(); xs=np.arange(len(b)); sl=np.gradient(b); E=[]
for c in traces("T")[0]:
    if c["alpha"]<.3 or c["len"]<25: continue
    P=c["P"]; hgt=(np.interp(P[:,0],xs,b)-P[:,1])/np.sqrt(1+np.interp(P[:,0],xs,sl)**2); k=0 if hgt[0]<hgt[-1] else -1; n=np.array([np.interp(P[k,0],xs,sl),-1.]); n/=np.linalg.norm(n); t=c["t"][k]
    if abs(t@n)>.5: E.append((P[k,0],hgt[k]))
E=np.array(E); print(len(E)); 
for a in range(0,1451,120): m=(E[:,0]>=a)&(E[:,0]<a+120); print(a,m.sum(),np.percentile(E[m,1],[10,25,50,75]).round(0) if m.sum()>2 else E[m,1].round(0))
np.save(OUT+"lower_ends.npy",E)
T=np.load(OUT+"stack_T.npz")["mean"]; s=2; im=cv2.cvtColor(cv2.resize(u8(T[:,800:1451]*1.2),None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); L=lambda a,c:cv2.polylines(im,[np.round((a-[800,0])*s).astype(np.int32)],False,c,1,cv2.LINE_AA); L(np.stack([xs,b],1),(0,0,255))
for c in traces("T")[1]: L(c["P"],(0,255,0) if c["ok"] and c["alpha"]>=.15 else (150,150,150))
for e in E: y=np.interp(e[0],xs,b); cv2.circle(im,(int((e[0]-800)*2),int((y-e[1]*np.sqrt(1+np.interp(e[0],xs,sl)**2))*2)),4,(0,165,255),1)
cv2.imwrite(REV+"nasal_T_newborder.png",im[260:1100])
