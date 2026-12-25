"""Step 1a: which frames of the whole recording show the f531 lid pose? Quarter-res cache (fullrec/q4_gray.npy), lash band only:
high-passed NCC against g48686 after the best integer+subpixel shift (phase correlation). Output candidates.npz."""
import numpy as np, cv2
LM="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT=LM+"goal95/centreline/"
Q=np.load(LM+"fullrec/q4_gray.npy",mmap_mode="r"); phi=np.load(LM+"closure/lid_phi.npy"); b=np.load(LM+"fullrec/f531_border.npy")
F=48686; x0,x1=(235+60)//4,(235+1400)//4; H=150
xs=np.arange(x0,x1); bq=np.interp(xs*4+1.5-235,np.arange(len(b)),b)/4; yy=np.arange(H)[:,None]; m=((yy>=bq[None]-55)&(yy<=bq[None]+2))
mf=cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8),borderValue=0).astype(np.float32)
def hp(a): a=a.astype(np.float32); return a-cv2.GaussianBlur(a,(0,0),4)
R=hp(Q[F][:H,x0:x1])*mf; Rs=R.std()
fin=np.isfinite(phi); d=np.abs(phi-phi[F]); idx=np.where(fin&(d<2.5))[0]; print(len(idx),"frames within 2.5 deg of",phi[F])
out=[]
for g in idx:
    A=hp(Q[g][:H,x0:x1])*mf; (tx,ty),_=cv2.phaseCorrelate(R,A); tx,ty=np.clip([tx,ty],-6,6)
    W=cv2.warpAffine(A,np.float32([[1,0,tx],[0,1,ty]]),(A.shape[1],A.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); s=mf>0
    out.append((g,phi[g]-phi[F],tx*4,ty*4,np.corrcoef(W[s],R[s])[0,1],np.corrcoef(A[s],R[s])[0,1]))
o=np.array(out); np.savez(OUT+"candidates.npz",o=o,cols=["g","dphi","tx","ty","ncc_shift","ncc_raw"])
for t in (.98,.97,.96,.95,.93,.9,.85): print(t,(o[:,4]>t).sum(), "excluding +-60:",((o[:,4]>t)&(abs(o[:,0]-F)>60)).sum())
print(np.round(o[abs(o[:,0]-F)<40],3))
k=np.argsort(-np.where(abs(o[:,0]-F)>60,o[:,4],0))[:40]; print(np.round(o[k],3))
