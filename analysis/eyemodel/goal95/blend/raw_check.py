"""check WITHOUT any tracing: lashes remembered from other frames, laid on frame f; how dark are the RAW pixels under them, against the same curves pushed sideways? no network, no learnt map in the measure.
caution: movement (flow) uses the picture of f, so this shows that the lines lie on dark lines, not that each is one whole lash"""
from vote import *
OFF=np.arange(-10,11,1.)
def prof(a):
    f,P=a;I=cv2.GaussianBlur(np.minimum(cv2.imread(f"{M}f/{f}.png",0),190).astype(np.float32),(0,0),.7);I=np.log(I+12);r=[]
    for i,q,x in P:
        if q<.4 or len(x)<10 or x[:,0].max()>775:continue
        t=tang(x);n=np.c_[-t[:,1],t[:,0]];p=x[:,None]+OFF[None,:,None]*n[:,None];v=cv2.remap(I,p[...,0].astype(np.float32),p[...,1].astype(np.float32),1).mean(0);r.append(v-v.mean())
    return f,np.array(r).reshape(-1,len(OFF))
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor;C=[int(x) for x in sys.argv[1:]]
    with ProcessPoolExecutor(8) as ex:
        P=dict(ex.map(mem,[(c,w,f) for c,f in FR if c in C for w in("forward","backward")],chunksize=4));R=dict(ex.map(prof,[(f,P[c,w,f]) for c,f in FR if c in C for w in("forward",)]))
    z={int(f):t.mean() for f,t in zip(*[np.load(B+"top.npz")[k] for k in("f","top")])}
    for c in C:
        F=[f for k,f in FR if k==c and len(R[f])];q=np.quantile([z[f] for f in F],[1/3,2/3])
        for nm,G in(("lid high (open)",[f for f in F if z[f]<=q[0]]),("lid middle",[f for f in F if q[0]<z[f]<=q[1]]),("lid low",[f for f in F if z[f]>q[1]])):
            V=np.concatenate([R[f] for f in G]);k=V[:,3:18].argmin(1)-7;print("clip %d %-16s frames %2d lashes %4d | darker than beside (4-8 px): %.1f %% | darkest within 2 px of the line: %.2f (guessing .33)"%(c,nm,len(G),len(V),100*(1-np.exp(V[:,10].mean()-V[:,[2,3,4,5,6,14,15,16,17,18]].mean())),(abs(k)<=2).mean()),flush=True)
    print("RAWDONE")
