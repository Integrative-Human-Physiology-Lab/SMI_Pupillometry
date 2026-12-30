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
def dens(p):d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];g=np.r_[True,np.diff(d)>1e-6];s=np.arange(0,d[-1],1.);return np.c_[np.interp(s,d[g],p[g,0]),np.interp(s,d[g],p[g,1])]
M=defaultdict(list)
for f,V in L.items():
    if f not in CL:continue
    g=cv2.imread(f"f/{f}.png",0)
    if g is None:continue
    g=np.log(cv2.GaussianBlur(np.minimum(cv2.medianBlur(g,3),190).astype(np.float32),(0,0),1)+4);D={k:dens(p) for k,p in V.items()};ks=sorted(D)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:
            if a.split(':')[0]!=b.split(':')[0]:continue
            A,B=D[a],D[b]
            if len(A)<45 or len(B)<45 or A[:,0].max()<B[:,0].min() or B[:,0].max()<A[:,0].min():continue
            d=np.hypot(A[:,None,0]-B[None,:,0],A[:,None,1]-B[None,:,1]);u,v=np.unravel_index(d.argmin(),d.shape)
            if d[u,v]>1.2 or min(u,v,len(A)-1-u,len(B)-1-v)<20:continue
            ta,tb=A[u+8]-A[u-8],B[v+8]-B[v-8];an=np.degrees(np.arccos(np.clip(abs(ta@tb)/np.linalg.norm(ta)/np.linalg.norm(tb),0,1)))
            if an<20:continue
            s=lambda p:mc(g,p.T[::-1],order=1);w=max(8,int(6/np.sin(np.radians(an))));w=min(w,14);ia=np.r_[s(A[u-w-6:u-w]),s(A[u+w:u+w+6])];ib=np.r_[s(B[v-w-6:v-w]),s(B[v+w:v+w+6])]
            if len(ia)<8 or len(ib)<8:continue
            c=s(np.array([(A[u]+B[v])/2+[x,y] for x in(-1,0,1) for y in(-1,0,1)])).mean();M[CL[f],a,b].append((f,float(c),float(np.median(ia)),float(np.median(ib)),float(an),*A[u]))
R=[]
for k,v in M.items():
    v=np.array(v)
    if len(v)<8:continue
    e=v[np.argsort(v[:,0])];bl=(np.arange(len(e))//2)%2;h=[e[bl==q] for q in(0,1)];df=[np.median(x[:,3]-x[:,2]) for x in h];fr=[np.median(x[:,1]-(x[:,2]+x[:,3])/2) for x in h];R.append((k,len(e),*df,*fr,np.median(e[:,4]),e[len(e)//2]))
print(len(M),"crossings seen,",len(R),"in 8+ frames");X=np.array([r[2:6] for r in R]) if R else np.zeros((0,4))
if len(X)>4:
    print("brightness difference of the two lines repeats: corr %.2f"%np.corrcoef(X[:,0],X[:,1])[0,1],"| crossing against their mean repeats: corr %.2f"%np.corrcoef(X[:,2],X[:,3])[0,1]);g=np.minimum(abs(X[:,0]),abs(X[:,1]))>.12;print("crossings where the lines differ enough:",g.sum())
    q=np.stack([X[:,2]/X[:,0],X[:,3]/X[:,1]],1)[g]+.5;print("front index (0 = first line, 1 = second), two frame sets:");kk=[r for r,z in zip(R,g) if z]
    for r,z in zip(kk,q):print("  clip %d lines %s x %s"%(r[0][0]+1,*r[0][1:]),"%d frames, angle %.0f:"%(r[1],r[6]),"%.2f %.2f"%tuple(z),"darker than both" if max(r[4],r[5])<-abs(np.mean(r[2:4]))/2-.03 else "")
    cl=((q<.35).all(1)|((q>.65)&(q<1.35)).all(1))&(q>-.35).all(1);print("clear and same answer in both sets: %d of %d"%(cl.sum(),g.sum()));dk=[max(r[4],r[5])<-abs(np.mean(r[2:4]))/2-.03 for r in R];print("crossing darker than either line: %d of %d (blurred or see-through lines add up)"%(sum(dk),len(dk)))
pickle.dump((dict(M),R),open("detect/crossings.pkl","wb"))
