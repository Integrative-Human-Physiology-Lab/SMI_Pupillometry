# can the stripes be lash reflections in the tear film? max darkening = Fresnel(angle) * brightest surroundings / white of the eye
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from open3d import *
from feat import im
import cv2
from scipy.ndimage import map_coordinates as mc
S=json.load(open("detect/stripes2.json"))
def fres(t,n=1.336):
    s=np.arcsin(np.sin(t)/n);return .5*(((np.cos(t)-n*np.cos(s))/(np.cos(t)+n*np.cos(s)))**2+((n*np.cos(t)-np.cos(s))/(n*np.cos(t)+np.cos(s)))**2)
for k,v in S.items():
    for f in(9,16):
        P=rs(np.array(v[str(f)],float),12);X,_=lift(P,np.zeros(12));N=(X-T)/np.linalg.norm(X-T,axis=1)[:,None];Y,_=lift(P,np.full(12,3.));V=Y-X;V/=np.linalg.norm(V,axis=1)[:,None];t=np.arccos(np.clip((N*V).sum(1),0,1))
        a=cv2.GaussianBlur(im(42608+f).astype(float),(0,0),1);d=np.gradient(P,axis=0);n=np.c_[-d[:,1],d[:,0]];n/=np.linalg.norm(n,axis=1)[:,None]
        s=np.arange(-16,17);pr=np.median([mc(a,(p+s[:,None]*m)[:,::-1].T,order=1) for p,m in zip(P,n)],0);c=pr[13:20].min();l,r=pr[:13].max(),pr[20:].max()
        for L in(124.,197.):print(k,"frame",f,"darkening: vs mean of sides %.0f%%, vs darker side %.0f%%"%(100*(1-c/((l+r)/2)),100*(1-c/min(l,r))),"| view angle %.0f deg, Fresnel %.1f%%"%(np.degrees(np.median(t)),100*np.median(fres(t))),"| most a mirrored lash can darken %.0f%% (surroundings %d, white %d)"%(100*np.median(fres(t))*L/((l+r)/2),L,(l+r)/2))
sk=im(42624).astype(float);print("skin brightness in 16, percentiles 50/90/99 (rows<330):",np.percentile(sk[:330,:787],[50,90,99]).round().tolist())
