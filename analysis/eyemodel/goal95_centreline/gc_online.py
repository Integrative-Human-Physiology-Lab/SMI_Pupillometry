"""IS THE LINE ON A DARK LINE OF ITS OWN IMAGE?  Model-free check per 12 px piece: mean profile across the line (+-9 px, linear trend removed). off = distance to the nearest dark minimum, depth = how much darker
the line itself is than its flanks 5-8 px away (grey). A piece is ON if a minimum lies within 1.5 px and is >= 2 grey deep. Used as a check beside the scores, never to drop lines from them."""
from gc_metric import *
U=np.arange(-9,9.01,.5)
def prof(I,P,n=12):
    P=resample(np.asarray(P,float)); t=tang(P); N=np.stack([-t[:,1],t[:,0]],1); Q=P[:,None]+U[None,:,None]*N[:,None]; V=cv2.remap(I.astype(np.float32),Q[...,0].astype(np.float32),Q[...,1].astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE); out=[]
    for a in range(0,max(1,len(P)-n+1),n):
        v=V[a:a+n].mean(0); fl=(np.abs(U)>=5)&(np.abs(U)<=8); v=v-np.polyval(np.polyfit(U[fl],v[fl],1),U); k=np.flatnonzero((v[1:-1]<=v[:-2])&(v[1:-1]<=v[2:])&(v[1:-1]<-2))+1; out.append((U[k][np.abs(U[k]).argmin()] if len(k) else 99.,-v[len(U)//2],len(P[a:a+n])))
    return np.array(out)
def on(I,Ps): r=np.concatenate([prof(I,p) for p in Ps]); w=r[:,2]; return (w*(np.abs(r[:,0])<=1.5)).sum()/w.sum(),(w*(np.abs(r[:,0])>3)).sum()/w.sum(),np.median(np.abs(r[:,0])[np.abs(r[:,0])<=3]) if (np.abs(r[:,0])<=3).any() else np.nan
def arm(fmt,gs="bacde",halves=("1","2")):
    """companion check of T1: every half's lines on that half's own stack, all stretches pooled"""
    R=[];S=[];px=0
    for g in gs:
        for h in halves:
            I=np.load(OUT+f"stack_K{g}{h}.npz")["mean"]; P=[c["P"] for c in traces("K"+fmt.format(g=g,h=h))[0]]
            if P: R+=[prof(I,p) for p in P]; S+=[prof(I,p+np.array([dx,0])) for p in P for dx in (-14,-10,10,14)]; px+=sum(map(len,P))
    f=lambda r:(100*(r[:,2]*(np.abs(r[:,0])<=1.5)).sum()/r[:,2].sum(),100*(r[:,2]*(np.abs(r[:,0])>3)).sum()/r[:,2].sum()); a,b=f(np.concatenate(R)),f(np.concatenate(S)); print(f"   on a dark line {a[0]:.0f} % (shifted {b[0]:.0f} %), none within 3 px {a[1]:.0f} % (shifted {b[1]:.0f} %), traced px {px}",flush=True)
if __name__=="__main__":
    for f in sys.argv[1:]:
        for g in "bacde":
            I=np.load(OUT+f"stack_K{g}.npz")["mean"]; d=pickle.load(open(OUT+f"trace_{f.format(g=g)}.pkl","rb")); P=[p for p,c in zip(d["P"],d["con"]) if np.median(c)>=4 and len(p)>=20]; r=on(I,P); s=[on(I,[p+np.array([dx,0]) for p in P])[0] for dx in (-14,-10,10,14)]; print(f"{f} {g}: lines {len(P)} px {sum(map(len,P))} | on a dark line {100*r[0]:.0f} % (shifted lines {100*np.mean(s):.0f} %), none within 3 px {100*r[1]:.0f} %, median offset of the rest {r[2]:.2f} px",flush=True)
