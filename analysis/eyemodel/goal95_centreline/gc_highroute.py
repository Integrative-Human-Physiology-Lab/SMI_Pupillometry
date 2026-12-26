from gc_highfig import *
W=pickle.load(open(OUT+"high_steps.pkl","rb")); H={f:hp(clean(raw(2,f))[0]) for f in range(42955,42967)}
def comp(B,A): return np.hstack([B[:,:2]@A[:,:2],(B[:,:2]@A[:,2]+B[:,2])[:,None]])
inv=lambda A:np.hstack([np.linalg.inv(A[:,:2]),-(np.linalg.inv(A[:,:2])@A[:,2])[:,None]])
rt={"every step":W[42966]}
for a,b in ((42957,42959),(42957,42960),(42956,42959)):
    m,r=match(H[a],H[b],ap(W[a],BAND)); rt[f"{a} to {b} direct"]=comp(comp(W[42966],inv(W[b])),comp(m[1],W[a])); print(a,b,"score",round(m[0],3),"rival",round(r[0],3) if r else None)
L=dict(lines("L_l",[1290,400])); HL=dict(lines("H_h",[HX,HY])); I=np.load(OUT+"stack_Kh.npz")["mean"]; D=ST.ridge(I,2.5)["lam"] if "ST" in globals() else None
use=[k for k in (43,60,68,45,62,35,78,69,44,29,15,9) if k in L]; F=[pan(I,0,30,394,290,3,ttl="42966")]
arc=np.concatenate([HL[k] for k in (93,83,86) if k in HL])
for n,A in rt.items():
    print(n,"mean shift",(ap(A,BAND)-BAND).mean(0).round(1),"| carried big arc to the high arc: median",np.median(seg_dist(ap(A,L[60]),arc)[0]).round(1) if 60 in L else None,"| scale",A[:,:2].round(2).tolist()); F.append(pan(I,0,30,394,290,3,[(k,ap(A,L[k])-[HX,HY]) for k in use],n))
cv2.imwrite(OUT+"REVIEW/_routes.png",np.vstack([np.hstack(F[:2]),np.hstack(F[2:4])]))
