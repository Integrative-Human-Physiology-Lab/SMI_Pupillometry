"""visible runs of a synthetic truth strand (split out of gc_floor.py so it can be imported)"""
from gc_metric import *
def visruns(q,v,m,lo=.10):
    """visible (own opacity >= lo), in-mask runs of a truth strand, >= 20 px"""
    P=resample(q); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; o=np.interp(np.linspace(0,d[-1],len(P)),d,v); k=np.round(P).astype(int); ok=(o>=lo)&(k[:,0]>=2)&(k[:,0]<m.shape[1]-2)&(k[:,1]>=2)&(k[:,1]<m.shape[0]-2); ok[ok]=m[k[ok,1],k[ok,0]]; out=[]; i=0; ok=cv2.morphologyEx(ok.astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,9),np.uint8))[0]>0
    while i<len(P):
        if not ok[i]: i+=1; continue
        j=i
        while j<len(P) and ok[j]: j+=1
        if j-i>=20: out.append(P[i:j])
        i=j
    return out
