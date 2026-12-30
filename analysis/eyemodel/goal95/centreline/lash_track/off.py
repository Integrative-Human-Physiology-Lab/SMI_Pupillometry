import numpy as np,cv2,json
Z=np.load("../phone_map/full.npz");P=json.load(open("../../physics/data/partly.json"));LN=["K1","K2","K3","N4","N5"]
print({k:list(v)[:12] if isinstance(v,dict) else type(v) for k,v in P.items()})
key={"50009":"49993","50041":"49993","42616":"42609","42642":"42609","42955":"42943"}
def rs(p,n=40):
    p=np.array(p,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];q=np.linspace(0,s[-1],n);return np.stack([np.interp(q,s,p[:,k]) for k in(0,1)],1)
for g,c in key.items():
    if g not in P:continue
    I=cv2.GaussianBlur(np.log(Z[c][int(g)-int(c)].astype(np.float32)+5),(0,0),1.2);D=I-cv2.GaussianBlur(I,(0,0),10)
    f=lambda L,dx,dy:cv2.remap(D,(L[:,0]+235+dx).astype(np.float32)[None],(L[:,1]+dy).astype(np.float32)[None],1).mean()
    r=[]
    for ls in [[k] for k in LN]+[LN]:
        b=min((np.mean([f(rs(P[g][k]),dx,dy) for k in ls]),dx,dy) for dx in range(-24,25) for dy in (range(-1,1) if len(ls)==1 else range(-12,13)));r.append(("all" if len(ls)>1 else ls[0],"now %.3f best %.3f at dx %d dy %d"%(np.mean([f(rs(P[g][k]),0,0) for k in ls]),*b)))
    print(g,r)
