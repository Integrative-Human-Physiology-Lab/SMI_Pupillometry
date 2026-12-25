"""Can single lashes be matched between the OPEN set (f531) and the CLOSED set by root order along the margin? Order-preserving alignment (dynamic programming) of root arc position s and
lateral lean of the root segment (motion along the margin tangent per mm, first 2.5 mm: free of contact when closed). A constant offset of s is searched (+-1.2 mm).
Null 1: the lean values shuffled among the closed lashes (same roots); null 2: closed set displaced by 1.5-3 mm. The SAME offset search runs for every null (L24)."""
from gc_metric import *
R=np.load(OUT+"rootline.npz"); RP,RS=R["P"],R["s"]; tan=np.gradient(RP,axis=0); tan/=np.linalg.norm(tan,axis=1,keepdims=True)
def feat(X,lo=0.):
    out=[]
    for P in X:
        L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; k=int(np.linalg.norm(RP-P[0],axis=1).argmin()); q=np.array([np.interp(min(lo+2.5,L[-1]),L,P[:,j]) for j in range(3)]); p0=np.array([np.interp(lo,L,P[:,j]) for j in range(3)]); d=q-p0; out.append((RS[k],d@tan[k]/max(np.linalg.norm(d),.3),L[-1],np.linalg.norm(RP[k]-P[0])))
    return np.array(out)
z=np.load(OUT+"strands3d_T.npz"); good=(z["rooted"]&(z["contrast"]>=8)&(z["hidden_share"]<.35)&(~z["clump"])) if len(sys.argv)<2 else (z["rooted"]&(z["contrast"]>=4)); Op=feat(z["P3"][good]); print("open rooted, clear, single:",good.sum())
def rx(P,d): a=np.radians(d); c,s=np.cos(a),np.sin(a); return P@np.array([[1,0,0],[0,c,-s],[0,s,c]]).T
def dp(a,b,ss=.12,sl=.12,gap=1.5):
    a=a[np.argsort(a[:,0])]; b=b[np.argsort(b[:,0])]; C=((a[:,None,0]-b[None,:,0])/ss)**2/2+((a[:,None,1]-b[None,:,1])/sl)**2/2; n,m=C.shape; D=np.zeros((n+1,m+1)); D[1:,0]=gap*np.arange(1,n+1)
    for i in range(1,n+1):
        for j in range(1,m+1): D[i,j]=min(D[i-1,j-1]+C[i-1,j-1],D[i-1,j]+gap,D[i,j-1])
    return D[n,m]
def best(a,b): e=[(dp(a,b+[o,0,0,0]),o) for o in np.arange(-1.2,1.21,.1)]; return min(e)
rng=np.random.default_rng(0); O={}
for tag in ("crop_ph_p0.35","crop_ph_p0.2","csh_led"):
    X=np.load(OUT+f"../closed/strands3d_{tag}.npz")["upper_pts_lidO_mm"].astype(float); al=[]
    for sg in (-4.01,0,4.01): Y=rx(X,sg); al.append((np.median(np.linalg.norm(RP[:,None]-Y[None,:,0],axis=2).min(0)),sg))
    d,sg=min(al); Cl=feat(rx(X,sg)); lo,hi=np.percentile(Cl[:,0],[2,98]); a=Op[(Op[:,0]>lo)&(Op[:,0]<hi)]; s0,o0=best(a,Cl); n1=[]; n2=[]
    for _ in range(60): c=Cl.copy(); c[:,1]=rng.permutation(c[:,1]); n1.append(best(a,c)[0])
    for o in np.r_[np.arange(-3,-1.4,.3),np.arange(1.5,3.1,.3)]: c=Cl.copy(); c[:,0]+=o; k=(a[:,0]>lo+max(o,0))&(a[:,0]<hi+min(o,0)); n2.append(best(a[k],c)[0]/max(k.sum(),1))
    O[tag]=dict(open_n=len(a),closed_n=len(Cl),root_dist_mm=float(d),lid_rot=sg,cost=float(s0),offset_mm=float(o0),null_shuffle=[float(x) for x in np.percentile(n1,[5,50,95])],p_shuffle=float((np.array(n1)<=s0).mean()),cost_per_lash=float(s0/len(a)),null_shift_per_lash=[float(x) for x in np.percentile(n2,[5,50,95])],closed_length=np.percentile(Cl[:,2],[10,50,90]).round(2).tolist()); print(tag,O[tag],flush=True)
json.dump(O,open(OUT+"tie_open_closed%s.json"%("_loose" if len(sys.argv)>1 else ""),"w"),indent=1)
