"""Path and tilt of the real upper lid EDGE in 3D blinks (Multiface meshes, 12 people, 30 fps, head frame, mm; y up, z forward).
Edge = border points of the eye opening (same mesh points in everyone). Tilt = side-view angle of the lid skin just above the edge (edge -> 2 and 3 rows up).
Replaces lid_real3d.py, whose points sat on the wrong surface. Usage: python -I lid_edge3d.py <MULTIFACE_blink folder> -> lid_edge3d.npz / .png"""
import sys,glob,os,collections,numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D=sys.argv[1]; dirs=sorted(d for d in glob.glob(D+"/data/*") if os.path.isdir(d))
def load(d):
    V=np.array([np.fromfile(p,np.float32).reshape(-1,3) for p in sorted(glob.glob(d+"/**/*.bin",recursive=True))]); o=sorted(glob.glob(d+"/**/*.obj",recursive=True))[0]
    return V,np.array([[int(q.split("/")[0])-1 for q in l.split()[1:4]] for l in open(o) if l.startswith("f ")])
ALL=[load(d) for d in dirs]; F=ALL[0][1]; print("same faces in all:",all(np.array_equal(F,f) for _,f in ALL)); N=ALL[0][0].shape[1]
nb=collections.defaultdict(set)
for t in F:
    for a in t: nb[a]|=set(t)-{a}
UP={"a":[6372,6371,6370,6369,6406,6405,6404,6403,6402,6401,6400,6399]}; LO={"a":[6378,6379,6380,6381,6382,6383,6384,6385,6386,6387,6388]}
M=np.mean([v.mean(0) for v,_ in ALL],0)                      # mean face
def walk(sg):                                                 # the opening border as an ordered loop on the other side: border = points of the big filler triangles
    c=collections.Counter()
    for V,_ in ALL:
        v=np.median(V,0); k=(v[:,0]*sg>8)&(v[:,0]*sg<58)&(v[:,1]>20)&(v[:,1]<58)&(v[:,2]>0); g=F[k[F].all(1)]; L=np.max([np.linalg.norm(v[g[:,i]]-v[g[:,(i+1)%3]],axis=1) for i in range(3)],0); c.update(np.unique(g[L>7]))
    return np.array([i for i,n in c.items() if n>=4])
B=walk(-1); P=M[B]*[-1,1,1]; up=np.array([M[i] for i in UP["a"]]); lo=np.array([M[i] for i in LO["a"]])
dU=np.linalg.norm(P[:,None]-up[None],axis=2).min(1); dL=np.linalg.norm(P[:,None]-lo[None],axis=2).min(1); near=np.minimum(dU,dL)<4
UP["b"]=sorted(B[near&(dU<dL)],key=lambda i:-M[i,0]); LO["b"]=sorted(B[near&(dU>=dL)],key=lambda i:-M[i,0]); UP={k:[int(i) for i in v] for k,v in UP.items()}; LO={k:[int(i) for i in v] for k,v in LO.items()}
print("other eye upper",UP["b"],"lower",LO["b"])
def ringup(E):                                                # rows of skin above the edge: step to the neighbour highest on the closed lid
    seen=set(E); rows=[list(E)]; T=np.mean([V[np.argmin(V[:,E,1].mean(1))] for V,_ in ALL],0)
    for _ in range(4):
        r=[]
        for i in rows[-1]:
            c=[j for j in nb[i] if j not in seen] or [i]; r.append(max(c,key=lambda j:(T[j,1]-T[i,1])-1.2*abs(T[j,0]-T[i,0])))
        rows.append(r); seen|=set(r)
    return np.array(rows)
R={s:ringup(UP[s]) for s in "ab"}; fig,ax=plt.subplots(3,4,figsize=(17,13)); store={}; out=[]
for a,d,(V,_) in zip(ax.flat,dirs,ALL):
    who=os.path.basename(d).split("_")[0]
    for s,sg in (("a",1),("b",-1)):
        cx=lambda I:[n for n,i in enumerate(I) if 24<abs(M[i,0])<40]; mid=cx(UP[s]); e=V[:,R[s][0][mid]].mean(1); lo=V[:,[LO[s][n] for n in cx(LO[s])]].mean(1); gap=e[:,1]-lo[:,1]; op=np.argsort(-gap)[:max(3,len(gap)//10)]; O=np.median(e[op],0); cl=gap.argmin(); drop=O[1]-e[:,1]
        up=[V[:,R[s][k][mid]].mean(1)-e for k in (2,3)]; A=[np.degrees(np.unwrap(np.arctan2(u[:,2],u[:,1]))) for u in up]; A=[x-np.median(x[op]) for x in A]
        k=drop>1.5; fit=[np.polyfit(drop[k],x[k],1)[0] if k.sum()>4 else np.nan for x in A]
        side=(e[:,0]-O[0])*sg; fw=e[:,2]-O[2]; half=np.abs(drop-drop[cl]/2)<drop[cl]*.15
        out.append((np.median(gap[op]),gap[cl],drop[cl],side[cl],fw[half].mean() if half.any() else np.nan,fw[cl],A[0][cl],A[1][cl],fit[0],fit[1])); store[who+s]=np.c_[drop,side,fw,A[0],A[1],gap]
        a.plot(drop,A[1],".",c="C0" if sg>0 else "C1",ms=5,label="turn, deg"); a.plot(drop,fw*10,"x",c="C0" if sg>0 else "C1",ms=3,alpha=.5,label="forward, mm x10")
    a.plot([0,12],[0,-12*4.8],"k--",lw=.7); a.plot([0,12],[0,12*4.8],"k--",lw=.7); a.set_title(who); a.set_xlabel("lid drop, mm"); a.grid(alpha=.3)
ax.flat[0].legend(fontsize=7)
print("open gap | smallest gap | drop | sideways out+ | forward half way | forward closed | turn (row2,row3) deg | deg per mm (row2,row3)")
O=np.array(out)
for i,r in enumerate(O): print(os.path.basename(dirs[i//2]).split("_")[0],"ab"[i%2],np.round(r,1))
print("median",np.nanmedian(O,0).round(2)); print("spread",np.nanstd(O,0).round(2)); fig.tight_layout(); fig.savefig(D+"/lid_edge3d.png",dpi=60); np.savez(D+"/lid_edge3d.npz",**store)
