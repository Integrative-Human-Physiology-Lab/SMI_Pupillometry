"""stack of 42953-42957 on 42955 (raw window x 1290-1684, y 400-660), own fits, no clump map -> stack_Kl.npz; and the jump 42958 -> 42959 tested a second way (42957 -> 42959, 42957 -> 42960)"""
from gc_high import *
H={f:hp(clean(raw(2,f))[0]) for f in range(42953,42961)}; LX,LY,LW,LH=1290,400,394,260; gx,gy=np.meshgrid(LX+np.arange(LW),LY+np.arange(LH)); L=[]
for f in range(42953,42958):
    A=np.array([[1,0,0],[0,1,0]],np.float32) if f==42955 else match(H[42955],H[f],BAND,(-14,14,-14,14),1)[0][1]; q=(np.stack([gx,gy],-1).reshape(-1,2)@A[:,:2].T+A[:,2]).reshape(LH,LW,2).astype(np.float32); L.append(cv2.remap(raw(2,f),q[...,0],q[...,1],cv2.INTER_CUBIC))
I=np.median(np.stack(L),0).astype(np.float32); np.savez_compressed(OUT+"stack_Kl.npz",mean=I,mask=mask(I),frames=list(range(42953,42958)))
W=pickle.load(open(OUT+"high_steps.pkl","rb")); c=BAND.mean(0)
for a,b in ((42957,42959),(42957,42960),(42958,42960)):
    pol=ap(W[a],BAND); m,r=match(H[a],H[b],pol); print(a,"->",b,"shift",m[2].round(1),"score",round(m[0],3),"rival",(round(r[0],3),r[2].round(0)),"| chain says",(ap(W[b],BAND)-pol).mean(0).round(1),"largest corner difference",np.linalg.norm(ap(m[1],pol)-ap(W[b],BAND),axis=1).max().round(1))
