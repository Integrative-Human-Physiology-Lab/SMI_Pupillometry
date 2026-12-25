"""known-answer tests of gc_consensus: two crossing arcs + a parallel neighbour 7 px away; each stack adds position noise, random breaks, and in a minority of stacks a WRONG swap at the crossing"""
from gc_consensus import *
import time
x=np.arange(0,120.); A=np.stack([x+50,60+.004*(x-60)**2],1); Bc=np.stack([110+.25*(x-60),x+10],1); C=A+[0,-7]; tr=[resample(q) for q in (A,Bc,C)]; rs=np.random.default_rng(0)
def one(swap,brk,sd=.4,bias=.4):
    out=[]; ic=int(np.linalg.norm(tr[0][:,None]-tr[1][None],axis=2).min(1).argmin()); jc=int(np.linalg.norm(tr[1]-tr[0][ic],axis=1).argmin()); cs=[np.r_[tr[0][:ic],tr[1][jc:]],np.r_[tr[1][:jc],tr[0][ic:]],tr[2]] if swap else tr
    for c in cs:
        n=cv2.GaussianBlur(rs.normal(size=(1,len(c))),(0,0),5)[0]; n=n/n.std()*sd+rs.normal(0,bias); t=tang(c); q=c+n[:,None]*np.stack([-t[:,1],t[:,0]],1)
        if rs.random()<brk: k=int(rs.integers(25,len(q)-25)); out+= [q[:k-2],q[k+2:]]
        else: out.append(q)
    return out
def err(cs): d=[seg_dist(t,c["P"]) [0] for t in tr for c in [min(cs,key=lambda c:seg_dist(t,c["P"])[0].mean())]]; return np.concatenate(d)
for sw,br in ((0,0),(.3,.3),(.3,.6),(.7,0)):
    for N in (1,3,9,17):
        E=[];L=[]
        for _ in range(12): c=consensus([one(rs.random()<sw,br) for _ in range(N)]); E.append(err(c).mean()); L.append(len(c))
        print(f"swap {sw} break {br} N {N:2d}: 12 draws, mean err median {np.median(E):.2f} worst {max(E):.2f}, exactly 3 curves in {np.mean(np.array(L)==3)*100:.0f} %",flush=True)
t0=time.time(); ok,al=traces("S1"); base=[c["P"] for c in al]; c=consensus([base]); print("S1 alone: in",len(base),"out",len(c),"px",sum(map(len,base)),sum(len(q["P"]) for q in c),f"{time.time()-t0:.0f}s")
