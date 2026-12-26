"""HOW WELL DO THE FRAMES OF THE SLOW PASSAGES TIE TO CLIP 3? Lash band of 42957 (low) and of 42960 / 42966 (high) searched in every passage frame, and each passage frame to the next (gc_high.match: one 6-number
motion, full search, best rival > 12 px away). -> tie.pkl"""
import os
from gc_high import *
from multiprocessing import Pool
cv2.setNumThreads(2)
SL={}
for p in (0,1):
    z=np.load(OUT+f"slow_frames_{p}.npz")
    for k in z.files: SL.update({int(k)+i:(p,k,i) for i in range(len(z[k]))}); 
_z={}
z=np.load(OUT+"slow_b_0.npz"); SL.update({43390+i:("b","43390",i) for i in range(len(z["43390"]))})
for p in (0,1):
    if os.path.exists(OUT+f"br_{p}.npz"):
        for k in np.load(OUT+f"br_{p}.npz").files: SL.setdefault(int(k),("br%d"%p,k,0))
    if os.path.exists(OUT+f"ev_{p}.npz"):
        z=np.load(OUT+f"ev_{p}.npz")
        for k in z.files: SL.update({int(k)+i:("ev%d"%p,k,i) for i in range(len(z[k]))})
def slow(g):
    p,k,i=SL[g]
    if (p,k) not in _z: _z[p,k]=np.load(OUT+("slow_b_0.npz" if p=="b" else f"{p[:2]}_{p[2]}.npz" if str(p)[:2] in ("br","ev") else f"slow_frames_{p}.npz"))[k]
    return _z[p,k][i].astype(np.float32)
def fr(g): return raw(2,g) if 42943<=g<=43008 else raw(1,g) if 42609<=g<=42650 else slow(g)
_h={}
def H_(g):
    if g not in _h:
        if len(_h)>40: _h.clear()
        _h[g]=hp(clean(fr(g))[0])
    return _h[g]
W3=pickle.load(open(OUT+"high_steps.pkl","rb")); INV=lambda A:np.linalg.inv(np.vstack([A,[0,0,1]]))[:2]; CMP=lambda B,A:np.hstack([B[:,:2]@A[:,:2],(B[:,:2]@A[:,2]+B[:,2])[:,None]])
HB=BAND+[24,-83.3]; BD={42957:ap(W3[42957],BAND),42966:np.array([ap(CMP(W3[42966],INV(W3[42959])),[p])[0] for p in ap(W3[42959],BAND)])}; BD[42966]=np.array([[1354,342],[1484,372],[1614,384],[1672,402],[1660,462],[1600,540],[1524,525],[1424,500],[1359,447]],float); BD[42960]=ap(CMP(W3[42960],INV(W3[42966])),BD[42966])
RG=(-160,160,-160,160)
def one(a):
    r,g=a
    try: b,v=match(H_(r),H_(g),BD[r],RG,14)
    except Exception as e: return a,None
    return a,(b[0],b[1],b[2],v[0] if v else 0.)
P=[(1814,1834),(18160,18178),(36158,36180),(43194,43212),(43394,43418),(55843,55854),(56620,56640),(62111,62121),(62396,62407),(42612,42625)]
if __name__=="__main__":
    J=[(r,g) for a,b in P for g in range(a,b+1) if g in SL or 42609<=g<=42650 for r in (42957,42960,42966)]; print(len(J),"matches",flush=True)
    with Pool(3) as p: R=dict(p.imap_unordered(one,J,chunksize=4))
    pickle.dump(R,open(OUT+"tie.pkl","wb")); phi=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/lid_phi.npy")
    for a,b in P:
        print("passage",a,b)
        for g in range(a,b+1):
            if (42957,g) in R: print("  ",g,f"{phi[g]:.1f}"," | ".join(f"{r}: {R[r,g][0]:.2f} (rival {R[r,g][3]:.2f}) at {R[r,g][2].round(0)}" if R[r,g] else "none" for r in (42957,42960,42966)))
