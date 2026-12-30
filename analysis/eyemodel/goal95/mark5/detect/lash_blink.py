# per-blink move, tested on many openings. fan (depth, mean shape) learned from OTHER openings; each lash's place in this opening from the FIRST n frames of it; scored on the later frames (at least 3 frames after). control: place from another opening
import sys,pickle,numpy as np
t=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/a_lash_clean.py").read().replace("strand_all.pkl","strand_grow.pkl")
g={"__name__":"x"};sys.argv=["x",".7"]
for f in("lash3d_long3","lash_modes","lash_modes2","lash_roots","lash_clean"):
    q=open(f"detect/a_{f}.py").read().replace("strand_all.pkl","strand_grow.pkl")
    for a in("lash3d_long3","lash_modes2","lash_modes","lash_roots","lash_clean"):q=q.replace(f"detect/a_{a}.py",f"detect/g_{a}.py")
    open(f"detect/g_{f}.py","w").write(q)
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/g_lash_clean.py").read().split('\nif __name__=="__main__":')[0],g)
L,O,N,H=g["L"],g["O"],g["N"],np.array(g["H"]);OUT=g["OUT"];ep=np.r_[0,np.cumsum(np.diff(H)>2)];M=g["overlap"](g["C"]);EX=(np.maximum(M,M.T)>=.15)|np.eye(L,dtype=bool);XF,Bz=g["MODELS"]["plate (affine), depth"];BZ=g["BZ"];lstw=g["lstw"]
# places are measured from each frame's own base; grown frames have a base taken from the neighbour, so first bring every frame to one common base (its best affine of all lashes)
ue=np.unique(ep);nn=np.bincount(ep);r=np.random.default_rng(0);p=r.permutation(len(ue));E=np.zeros_like(O);print("frames",len(H),"openings",len(ue),"| >= 8 frames:",(nn>=8).sum(),">= 15:",(nn>=15).sum(),flush=True)
for i in range(5):
    te=np.isin(ep,ue[p[i::5]]);tr=np.nonzero(~te)[0]
    w_=np.concatenate([r.permutation(np.nonzero((ep==k)&~te)[0])[:6] for k in ue if ((ep==k)&~te).any()]);b=g["fitr"](np.sort(w_),XF,Bz,seeds=2);te=np.nonzero(te)[0];X=np.concatenate([XF(te),N[te]*np.einsum("hpk,hk->hp",Bz,b[1])[None,...,None]],-1);y=O[te]-np.einsum("hpk,hk->hp",BZ,b[2])
    for h in range(L):w=~EX[h];q=lstw(X[:,w].reshape(len(te),-1,8),y[:,w].reshape(len(te),-1),np.diag([.3]*6+[1.5]*2));E[te,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
f=lambda e:"%.2f / %.2f"%(np.abs(e).mean(),np.median(np.abs(e)));print("one fixed fan, all frames:",f(E))
pickle.dump(dict(E=E,H=H,ep=ep),open("detect/lash_blink.pkl","wb"))
for n0 in(1,2,3,5,8):
    a=[];c=[];z=[];per=[];K=[k for k in ue if nn[k]>=n0+5]
    for k in K:
        j=np.nonzero(ep==k)[0];tr=j[:n0];te=j[H[j]>=H[tr[-1]]+3]
        if not len(te):continue
        o=np.median(E[tr],0);q=np.nonzero(ep==r.choice([v for v in K if v!=k]))[0][:n0];a.append(np.abs(E[te]).reshape(-1));c.append(np.abs(E[te]-o).reshape(-1));z.append(np.abs(E[te]-np.median(E[q],0)).reshape(-1));per.append(np.abs(E[te]-o).mean())
    cc=np.concatenate;s=lambda v:"%.2f / %.2f"%(cc(v).mean(),np.median(cc(v)));print("place from the first %d frames, later frames of %d openings: fixed fan %s | WITH MOVE %s | move of another opening %s | openings under .3 px %d, under .2 px %d, best %.2f, worst %.2f"%(n0,len(per),s(a),s(c),s(z),(np.array(per)<.3).sum(),(np.array(per)<.2).sum(),min(per),max(per)),flush=True)
# how fast does it change inside an opening
for d in(1,2,3,5,10,20,40):
    v=[np.abs(E[i]-E[j]).mean() for i in range(len(H)) for j in np.nonzero((H==H[i]+d)&(ep==ep[i]))[0]]
    if len(v)>5:print("   same opening, %d frames apart: %.2f px (%d pairs)"%(d,np.mean(v),len(v)))
