"""x4 views of a trace: image | image + curves | model | residual. usage gc_view.py tag [x0 y0 w h name]"""
from gc_common import *; import pickle
def view(tag,x0,y0,w,h,name,truth=None):
    f=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); I=f["I"]; k=5; sl=(slice(y0,y0+h),slice(x0,x0+w)); lo,hi=np.percentile(I[sl],[1,97]); z=lambda a:cv2.cvtColor(cv2.resize(u8((a[sl]-lo)/(hi-lo)*255),None,fx=k,fy=k,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    a=z(I); b=a.copy(); rng=np.random.default_rng(1)
    if truth is not None:
        for q in truth: cv2.polylines(b,[np.round(((q-[x0,y0])*k+k/2)*16).astype(np.int32)],False,(0,0,255),1,cv2.LINE_AA,4)
    for P,c in zip(f["P"],f["con"]):
        col=(0,255,255) if np.median(c)>=4 else (255,120,0); cv2.polylines(b,[np.round(((P-[x0,y0])*k+k/2)*16).astype(np.int32)],False,col,1,cv2.LINE_AA,4)
    r=cv2.cvtColor(cv2.resize(u8(128+5*(f["resid"][sl])),None,fx=k,fy=k,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR); cv2.imwrite(REV+name+".png",np.vstack([np.hstack([a,b]),np.hstack([z(f["model"]),r])]))
if __name__=="__main__":
    t=sys.argv[1]
    for nm,b in dict(nasal=(940,180,200,150),temporal=(0,150,200,150),central=(700,130,200,150)).items(): view(t,*b,f"trace_{t}_{nm}")
