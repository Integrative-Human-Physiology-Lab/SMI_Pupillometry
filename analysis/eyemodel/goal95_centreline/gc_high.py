"""HIGH-LID VIEW of clip 3 (42963-42969, middle 42966) and the way there from 42955, own work, the clump maps are NOT used.
steps: motion between neighbouring frames of the lash band by a 6-number affine fit started from EVERY shift on a grid (not from a guess), so a rival match shows up: score = correlation of the background-free
pictures over the lash band; rival = best score of a solution that ends > 12 px away.     stack: 42963-42969 put on 42966 with the same kind of fit -> stack_Kh.npz (window raw x 1290-1684, y 270-640)"""
from gc_clump import *
from scipy.ndimage import maximum_filter
HX,HY,HW,HH2=1290,270,394,370; HF=range(42963,42970)
def hp(a): b=cv2.GaussianBlur(a,(0,0),10); s=np.sqrt(cv2.GaussianBlur((a-b)**2,(0,0),14))+3; return ((a-b)/s).astype(np.float32)
def clean(a): m=DA.sparkle(a,np.zeros(a.shape,bool)); return cv2.inpaint(np.clip(a,0,255).astype(np.uint8),m.astype(np.uint8),3,cv2.INPAINT_TELEA).astype(np.float32),~m
def cor(T,A,I,w,sh):
    J=cv2.warpAffine(I,A.astype(np.float32),sh,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0); k=w>0; a,b=T[k],J[k]; return float(np.corrcoef(a,b)[0,1])
def match(Ta,Ib,poly,rng=(-110,110,-130,60),top=12):
    """affine (2x3, a -> b, raw px) of the lash band 'poly' from picture a to picture b; all local maxima of the shift search are refined"""
    x0,y0=np.floor(poly.min(0)).astype(int); x1,y1=np.ceil(poly.max(0)).astype(int); T=Ta[y0:y1,x0:x1]; w=np.zeros(T.shape,np.uint8); cv2.fillPoly(w,[np.round(poly-[x0,y0]).astype(np.int32)],1); X0_,Y0_=max(x0+rng[0],0),max(y0+rng[2],0); S=Ib[Y0_:min(y1+rng[3],Ib.shape[0]),X0_:min(x1+rng[1],1686)]
    r=cv2.matchTemplate(S,T,cv2.TM_CCORR_NORMED,mask=w.astype(np.float32)); r[~np.isfinite(r)]=-1; pk=np.argwhere((r==maximum_filter(r,9))); pk=sorted(pk,key=lambda p:-r[p[0],p[1]])[:top]; out=[]; c=poly.mean(0)
    for py,px in pk:
        A=np.array([[1,0,px+X0_],[0,1,py+Y0_]],np.float32)
        try: _,A=cv2.findTransformECC(T,Ib,A,cv2.MOTION_AFFINE,(3,60,1e-5),cv2.dilate(cv2.warpAffine(w,A,(Ib.shape[1],Ib.shape[0]),flags=cv2.INTER_NEAREST),np.ones((9,9),np.uint8)),5)
        except cv2.error: continue
        B=A.copy(); B[:,2]-=A[:,:2]@[x0,y0]
        if abs(np.linalg.det(A[:,:2])-1)>.35: continue
        out.append((cor(T,A,Ib,w,(T.shape[1],T.shape[0])),B,B[:,:2]@c+B[:,2]-c))
    if not out: raise RuntimeError('no match')
    out.sort(key=lambda o:-o[0]); best=out[0]; riv=[o for o in out if np.linalg.norm(o[2]-best[2])>12]; return best,(riv[0] if riv else None)
ap=lambda A,p:np.asarray(p,float)@A[:,:2].T+A[:,2]
# lash band in 42955 (raw px): from the dense clump to the outer arc, skin above and eye below left out as far as possible
BAND=np.array([[1330,425],[1460,455],[1600,470],[1625,500],[1600,560],[1570,640],[1500,620],[1400,590],[1335,530]],float)
if __name__=="__main__":
    P={f:clean(raw(2,f)) for f in range(42955,42970)}; H={f:hp(a) for f,(a,_) in P.items()}; pol=BAND; tot=np.array([[1,0,0],[0,1,0]],float); W={42955:tot}
    for f in range(42955,42969):
        b,r=match(H[f],H[f+1],pol); back,_=match(H[f+1],H[f],ap(b[1],pol)); c=pol.mean(0); rt=np.abs(ap(back[1],ap(b[1],pol))-pol).max()
        print(f"{f}->{f+1}: shift {b[2].round(1)} score {b[0]:.3f} | rival {r[0]:.3f} at {r[2].round(0)}" if r else f"{f} no rival {b[0]:.3f}",f"| there and back {rt:.1f} px | scale {np.linalg.det(b[1][:,:2]):.2f}",flush=True)
        A=b[1]; tot=np.hstack([A[:,:2]@tot[:,:2],(A[:,:2]@tot[:,2]+A[:,2])[:,None]]); W[f+1]=tot; pol=ap(A,pol)
    b,r=match(H[42955],H[42966],BAND); print("one jump 42955->42966",b[2].round(1),round(b[0],3),"rival",(round(r[0],3),r[2].round(0)) if r else None,"| chain",(ap(W[42966],BAND.mean(0)[None])-BAND.mean(0)).round(1)); pickle.dump(W,open(OUT+"high_steps.pkl","wb"))
    # stack on 42966
    hb=ap(W[42966],BAND); gx,gy=np.meshgrid(HX+np.arange(HW),HY+np.arange(HH2)); L=[]
    for f in HF:
        A=np.array([[1,0,0],[0,1,0]],np.float32) if f==42966 else match(H[42966],H[f],hb,(-12,12,-12,12),1)[0][1]; q=(np.stack([gx,gy],-1).reshape(-1,2)@A[:,:2].T+A[:,2]).reshape(HH2,HW,2).astype(np.float32); L.append(cv2.remap(raw(2,f),q[...,0],q[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)); print(f,"shift to 42966",(ap(A,hb.mean(0)[None])-hb.mean(0)).round(2))
    for h,ix in {"":range(7),"1":range(0,3),"2":range(4,7)}.items():
        I=np.median(np.stack([L[i] for i in ix]),0).astype(np.float32); m=mask(I); m[:,HW-2:]=0; np.savez_compressed(OUT+f"stack_Kh{h}.npz",mean=I,mask=m,frames=[HF[i] for i in ix]); print("stack",h,"noise",(hp(I)).std().round(2),"mask",m.mean().round(2))
