# Does each version's shadow (exact lines from the page, hand-tuned heights) land on real dark stripes, frames 4-11?
# strength = how much darker the line is than the picture 9 px to either side (% of local grey). Control: the same shadow moved sideways by 12-60 px.
import json,numpy as np,cv2
from scipy.ndimage import map_coordinates as mc
R=json.load(open("detect/shadow_lines.json"));P=json.load(open("detect/pairs_before.json"));SH=np.r_[np.arange(-60,-11,4),np.arange(12,61,4)]
def rs(q,s=2):
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];u=np.arange(0,d[-1],s);return np.c_[np.interp(u,d,q[:,0]),np.interp(u,d,q[:,1])]
G={}
for f in R:
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.5);bad=cv2.dilate((g>125).astype(np.uint8),np.ones((15,15)))
    for p in P:
        for q in p["f"][f].values():cv2.polylines(bad,[(np.array(q)-[900,0]).astype(np.int32)],False,1,21)
    G[f]=(g,bad)
def one(f,L,dx=0,only=None):
    g,bad=G[f];V=[];n=0
    for q in L:
        q=np.array([z for z in q if z],float)
        if len(q)<4:continue
        q=rs(q-[900,0])+[0,0];t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None]+1e-9;N=np.c_[-t[:,1],t[:,0]];q=q+[dx,0]
        s=lambda o:mc(g,(q+o*N).T[::-1],order=1,mode="nearest");ok=(q[:,0]>10)&(q[:,0]<775)&(q[:,1]>10)&(q[:,1]<1070)&(mc(bad.astype(float),q.T[::-1],order=0,mode="nearest")==0);a=(s(9)+s(-9))/2
        V.append(((a-s(0))/a*100)[ok]);n+=len(q)
    v=np.concatenate(V) if V else np.array([]);return v
def row(L):   # L: frame -> lines
    a=[];b=[]
    for f in L:
        v=one(f,L[f])
        if len(v)<12:continue
        a.append(v.mean());c=[one(f,L[f],d) for d in SH];b.append([x.mean() if len(x)>=12 else np.nan for x in c])
    if not a:return None
    c=np.nanmean(b,0);return dict(here=round(float(np.mean(a)),2),moved=round(float(np.nanmean(c)),2),sd=round(float(np.nanstd(c)),2),beats=round(float(np.nanmean(np.mean(a)>c)*100)),frames=len(a),px=int(np.mean([len(one(f,L[f]))*2 for f in L])))
if __name__=="__main__":
    r0=R["42615"];out={}
    for i,t in enumerate(r0["tt"]):out["T: "+t]=row({f:R[f]["o"]["T"][i] for f in R})
    for j,k in enumerate(("18","?","19")):
        for i,t in enumerate(r0["tt"]):out[f"T: {t} | only {k}"]=row({f:[R[f]["o"]["T"][i][j]] for f in R})
    for i,t in enumerate(r0["kt"]):
        n=1e9 if i==0 else (3 if "splits" in t else 2) if "one hair" not in t or "splits" in t else 1
        if "one hair" in t and "splits" in t:n=2
        out["K: "+t]=row({f:R[f]["o"]["K"][i][:int(min(n,99))] for f in R})
    for k,v in out.items():print(f"{k:58s}",v)
    json.dump(out,open("detect/shadow_scores.json","w"),indent=1)
    # picture: real stripes enhanced, without and with the predicted lines
    g=G["42615"][0];e=np.clip(128+(g/cv2.GaussianBlur(g,(0,0),14)-1)*900,0,255).astype(np.uint8);A=cv2.cvtColor(e[480:960,80:787],8);B=A.copy()
    for q in R["42615"]["o"]["T"][0]:cv2.polylines(B,[(np.array([z for z in q if z])-[980,480]).astype(np.int32)],False,(217,122,255),1,cv2.LINE_AA)
    for q in R["42615"]["o"]["K"][4][:2]:cv2.polylines(B,[(np.array([z for z in q if z])-[980,480]).astype(np.int32)],False,(74,224,255),1,cv2.LINE_AA)
    cv2.imwrite("nets/chk.png",np.hstack([A,B]))
