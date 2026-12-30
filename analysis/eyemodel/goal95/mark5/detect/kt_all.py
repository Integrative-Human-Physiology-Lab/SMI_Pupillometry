# ALL K x T versions (clip 2, 90 x 60 = 5400) against the new shadow map (#132). RULE, written before the run: each clump is straight from root height h0 to tip height h1 (one value for all frames), lamp near or far, no other freedom. Heights and versions are chosen on frames 4-10, scored on frames 11-18 (Dice with the blue, visible white only).
# Null: the same whole search with both clumps moved sideways or mirrored. Supported if the real place beats every fake on the unseen frames.
import sys,json,itertools;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,shadow_engine as SE
from multiprocessing import Pool
SE.T_=np.array(SE.G["T"][1]);H=json.load(open("detect/hairs.json"));FR=list(range(42612,42627));TR=[f for f in FR if f<=42618];TE=[f for f in FR if f>42618];S=4;X0,X1,Y0,Y1=230,560,420,740
h0s=(.7,1.4,2.1);h1s=np.arange(0,9.1,.6)
M={}
for f in FR:
    z=np.load(f"detect/maps/sb_{f}.npz");s=lambda a:cv2.resize(a[Y0:Y1,X0:X1].astype(np.float32),None,fx=1/S,fy=1/S,interpolation=cv2.INTER_AREA);b=s(z["shadow"]);v=1-s(z["lash"]);x=np.arange(X0,X1)[None]
    M[f]=(b,(v>.6).astype(np.float32))
KEY=["A","B","C","D","E","F"];NV={k:min(len(H[str(f)][k]) for f in FR) for k in KEY}
def stripe(f,k,i,h0,h1,l,dx,mir,c):
    p=np.array(H[str(f)][k][i],float);q=np.c_[(2*c[f]-p[:,0] if mir else p[:,0])+dx,p[:,1]];w=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];w/=w[-1];r=SE.cast(q,h0+(h1-h0)*w,SE.LAMP[l]);r=r[np.isfinite(r).all(1)];m=np.zeros(M[f][0].shape,np.uint8)
    if len(r)>1:cv2.polylines(m,[np.round((r-[900+X0,Y0])/S*16).astype(np.int32)],False,255,3,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),.8)
def dice(m,fr,W):          # m: frames x pixels
    j=[FR.index(f) for f in fr];a=m[...,j,:]*W[1][j];b=W[0][j]*W[1][j];return (2*np.minimum(a,b).sum((-1,-2))/(a.sum((-1,-2))+b.sum((-1,-2))+1e-6))
def job(a):
    l,dx,mir=a;W=(np.stack([M[f][0].ravel() for f in FR]),np.stack([M[f][1].ravel() for f in FR]));c={f:np.concatenate([np.array(H[str(f)][k][0],float)[:,0] for k in KEY]).mean() for f in FR};best={}
    # per clump: every version with every height, gain on the training frames
    for ks in("ABC","DEF"):
        R=[]
        for h0 in h0s:
            for h1 in h1s:
                st={(k,i):np.stack([stripe(f,k,i,h0,h1,l,dx,mir,c).ravel() for f in FR]) for k in ks for i in range(NV[k])}
                for v in itertools.product(*[range(NV[k]) for k in ks]):
                    m=np.maximum.reduce([st[k,i] for k,i in zip(ks,v)]);j=[FR.index(f) for f in TR];g=(np.minimum(m,W[0])-.5*np.maximum(m-W[0],0))[j]*W[1][j];R.append((float(g.sum()),v,h0,h1,m))
                R.sort(key=lambda r:-r[0]);seen={};K=[]
                for r in R:
                    if seen.get(r[1],0)<2:seen[r[1]]=seen.get(r[1],0)+1;K.append(r)
                R=K
        best[ks]=R
    P=[]
    for r in best["ABC"]:
        d=np.stack([t[4] for t in best["DEF"]]);m=np.maximum(d,r[4][None]);s=dice(m,TR,W)
        for i in range(len(s)):P.append((float(s[i]),r[1],r[2],r[3],best["DEF"][i][1],best["DEF"][i][2],best["DEF"][i][3]))
    P.sort(key=lambda p:-p[0]);g={(r[1],r[2],r[3]):r[4] for ks in best for r in best[ks][:0]};kd={(r[1],r[2],r[3]):r[4] for r in best["ABC"]};td={(r[1],r[2],r[3]):r[4] for r in best["DEF"]}
    o=[p+(float(dice(np.maximum(kd[p[1:4]],td[p[4:7]]),TE,W)),) for p in P[:200]];return a,len({(p[1],p[4]) for p in P}),o
if __name__=="__main__":
    print("versions",NV,"K",NV["A"]*NV["B"]*NV["C"],"T",NV["D"]*NV["E"]*NV["F"],flush=True)
    J=[(l,0,0) for l in("near","far")]+[(l,d,0) for l in("near","far") for d in(25,-25,50,-50,80,-80)]+[(l,d,1) for l in("near","far") for d in(0,40,-40)]
    with Pool(3) as Q:R=Q.map(job,J,chunksize=1)
    import pickle;pickle.dump(R,open("detect/kt_all.pkl","wb"))
    for a,n,o in sorted(R,key=lambda r:-r[2][0][-1]):print("%-4s shift %4d mirror %d | pairs %d | best on 4-10: %.3f, on 11-18: %.3f | K %s heights %.1f-%.1f, T %s heights %.1f-%.1f"%(*a,n,o[0][0],o[0][-1],*o[0][1:4],*o[0][4:7]))
