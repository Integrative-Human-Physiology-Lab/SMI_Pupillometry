"""Closing clips with the lash clump held still: own loader of raw frames + the clump maps (maps_dev_clips1235.pkl), grey stacks per stretch and half at 1 px. The held-out clip 63449-63530 (clip index 3) is
refused here. Reference = crop coordinates of frame 50009 (raw x - 900, raw y). -> stack_K<stretch><half>.npz ; usage: gc_clump.py build"""
from gc_metric import *
CL={0:(49993,49993),1:(42609,42609),2:(42943,42943),4:(42700,42700)}; BX=900; SPM=40; X0,Y0,WW,HH=386,518,380,260
GR=dict(b=(0,range(49995,50017)),a=(0,range(50030,50050)),c=(1,range(42612,42621)),d=(2,range(42950,42958)),e=(4,range(42702,42731))); NAME=dict(b="clip1_before",a="clip1_after",c="clip2",d="clip3",e="clip5")
MID={g:list(f)[len(f)//2] for g,(c,f) in GR.items()}; _Z=[None,{}]
def vid(c):
    assert c in CL,"held-out clip"
    if _Z[0] is None: _Z[0]=np.load(OUT+"phone_map/full.npz")
    if c not in _Z[1]: _Z[1][c]=_Z[0][str(CL[c][1])]
    return _Z[1][c]
def raw(c,f): return vid(c)[f-CL[c][0]].astype(np.float32)
DM=pickle.load(open(OUT+"lash_track/maps_dev_clips1235.pkl","rb"))
class Map:
    """reference (crop px) -> raw full-frame px of frame f; affine_only drops the local part"""
    def __init__(s,c,f,affine_only=False): s.A,s.c,s.c2,s.R=[np.asarray(v,float) for v in DM[c][f]]; s.ao=affine_only
    def __call__(s,p):
        p=np.asarray(p,float); q=(p-s.c)@s.A.T+s.c2
        if not s.ao: m=(p.reshape(-1,2)/SPM).astype(np.float32); q=q+np.stack([cv2.remap(s.R[...,k].astype(np.float32),m[:,0][None],m[:,1][None],1,borderMode=cv2.BORDER_REPLICATE)[0] if len(m)<30000 else np.concatenate([cv2.remap(s.R[...,k].astype(np.float32),a[:,0][None],a[:,1][None],1,borderMode=cv2.BORDER_REPLICATE)[0] for a in np.array_split(m,1+len(m)//30000)]) for k in (0,1)],1).reshape(p.shape)
        return q+[BX,0]
    def inv(s,y,n=30):
        Ai=np.linalg.inv(s.A).T; x=(np.asarray(y,float)-[BX,0]-s.c2)@Ai+s.c
        for _ in range(n): x=x-.7*((s(x)-y)@Ai)
        return x
gx,gy=np.meshgrid(X0+np.arange(WW),Y0+np.arange(HH)); GP=np.stack([gx,gy],-1).reshape(-1,2).astype(float)
def warp(c,f,ao=False): q=Map(c,f,ao)(GP).reshape(HH,WW,2).astype(np.float32); return cv2.remap(raw(c,f),q[...,0],q[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def halves(g): f=list(GR[g][1]); h=len(f)//2; return {"":f,"1":f[:h],"2":f[h:],"o":f[::2],"v":f[1::2]}
def stack(c,fr,ao=False): I=np.sort(np.stack([warp(c,f,ao) for f in fr]),0); k=len(fr)//5; return I[k:len(fr)-k].mean(0)
def mask(I): m=~DA.sparkle(I,np.zeros(I.shape,bool)); m[:4]=m[-4:]=0; m[:,:4]=m[:,-4:]=0; return m
if __name__=="__main__":
    F=[]
    for g,(c,_) in GR.items():
        for h,fr in halves(g).items():
            for ao in (False,True):
                if ao and h: continue
                I=stack(c,fr,ao); np.savez_compressed(OUT+f"stack_K{g}{h}{'A' if ao else ''}.npz",mean=I.astype(np.float32),mask=mask(I),frames=list(fr))
                if not ao: F.append((g,h,I))
        S={h:I for q,h,I in F if q==g}; hp=lambda a:a-cv2.GaussianBlur(a,(0,0),12); n=(hp(S["1"])-hp(S["2"]))/2; print(NAME[g],"frames",len(halves(g)[""]),"level",S[""].mean().round(0),"| half difference / 2: first-second",n[8:-8,8:-8].std().round(2),"odd-even",((hp(S["o"])-hp(S["v"]))/2)[8:-8,8:-8].std().round(2),"grey | mask",mask(S[""]).mean().round(2))
    # check of the maps' inverse and of the grid convention: warped stack against the coordinator's stack
    P=pickle.load(open(OUT+"lash_track/clump_stacks.pkl","rb")); a=P["out"]["clip1 before blink"][0][::3,::3]; b=np.log(np.clip(next(I for g,h,I in F if g=="b" and h==""),4,255)); b=b-cv2.GaussianBlur(b,(0,0),25); print("same picture as clump_stacks.pkl: correlation",np.corrcoef(np.nan_to_num(a).ravel(),b.ravel())[0,1].round(3)); m=Map(1,42616); x=GP[::997]; print("inverse error px",np.abs(m.inv(m(x))-x).max().round(3))
