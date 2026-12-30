# all lash lines carried through each clip and snapped to the dark line -> detect/fan_data.pkl {clip: {line: {frame: pts}}}, doubles removed
# who is in front where two tracked lines cross? centre brightness close to line A's own brightness beside the crossing, or to line B's. 0 = A in front, 1 = B. Repeatable over separate frames?
import json,numpy as np,cv2,pickle,sys
from scipy.ndimage import map_coordinates as mc
from collections import defaultdict
J=json.load(open("lines.json"));T=J["tracks"];CL={f:c for c,f in json.load(open("frames.json"))};L=defaultdict(dict)
sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import lash_all as LA
def ridge(f):
    g=cv2.GaussianBlur(np.minimum(cv2.medianBlur(cv2.imread(f"f/{f}.png",0),3),190).astype(np.float32),(0,0),1.5);return np.log(cv2.GaussianBlur(g,(0,0),8)+4)-np.log(g+4)
def res(p,m=2.):
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];g=np.r_[True,np.diff(d)>1e-6];n=max(int(d[-1]/m),2);s=np.linspace(0,d[-1],n);return np.c_[np.interp(s,d[g],p[g,0]),np.interp(s,d[g],p[g,1])]
HP={int(f) for l in J["lines"] for f in [l["frame"]] if int(f) in CL};by=defaultdict(list)
for l in J["lines"]:
    p=np.array(l["pts"],float)
    if int(l["frame"]) in CL and len(p)>4:by[int(l["frame"])].append((str(l["line"])+("" if l.get("n") is None else ""),res(p[:,:2]-[900,0])))
print("lines per drawn frame:",{f:len(v) for f,v in sorted(by.items())})
E_={}
for f0,ls in by.items():
    for h in [q for q in CL if CL[q]==CL[f0]]:
        m=LA.fld(f0,h)
        if m is None:continue
        if h not in E_:E_[h]=ridge(h)
        for ln,p in ls:
            i=np.clip(np.round(p).astype(int),0,[786,1079]);q=np.c_[m[0][i[:,1],i[:,0]],m[1][i[:,1],i[:,0]]].astype(float)
            if not np.isfinite(q).all() or q[:,0].min()<20 or q[:,0].max()>765 or q[:,1].min()<20 or q[:,1].max()>1060:continue
            q=np.c_[[np.convolve(np.pad(q[:,k],3,mode="edge"),np.ones(7)/7,"valid") for k in(0,1)]].T;t=np.gradient(q,axis=0);t/=np.maximum(np.hypot(*t.T),1e-6)[:,None];n=np.c_[-t[:,1],t[:,0]];sh=np.arange(-6,7);V=np.stack([mc(E_[h],(q+s*n).T[::-1],order=1) for s in sh],1);V=cv2.GaussianBlur(V.astype(np.float32),(1,21),5);o=sh[V.argmax(1)].astype(float);o=np.convolve(np.pad(o,5,mode="edge"),np.ones(11)/11,"valid");q=q+o[:,None]*n
            if np.mean(mc(E_[h],q.T[::-1],order=1)>.03)>.7:L[h]["%d:%s"%(f0,ln)]=q
print(len(L),"frames,",sum(len(v) for v in L.values()),"line pictures")

O=defaultdict(lambda:defaultdict(dict))
for f,V in L.items():
    for k,p in V.items():O[CL[f]][k][f]=p
def md(a,b):
    o=[]
    for f in list(set(a)&set(b))[::3]:
        d=np.hypot(a[f][:,None,0]-b[f][None,:,0],a[f][:,None,1]-b[f][None,:,1]);o.append(min((d.min(1)<3).mean(),1.) if len(a[f])<len(b[f]) else (d.min(0)<3).mean())
    return np.median(o) if o else 0
W={}
for c,V in O.items():
    n=max(len({f for v in V.values() for f in v}),1);ks=sorted([k for k in V if len(V[k])>=.5*n],key=lambda k:-sum(len(p) for p in V[k].values()));keep=[]
    for k in ks:
        if all(md(V[k],V[q])<.5 for q in keep):keep.append(k)
    W[c]={k:V[k] for k in keep};print("clip",c+1,"frames",n,"lines",len(V),"-> long enough",len(ks),"-> different",len(keep),"| length px",[int(2*np.median([len(p) for p in V[k].values()])) for k in keep])
pickle.dump(W,open("detect/fan_data.pkl","wb"))
