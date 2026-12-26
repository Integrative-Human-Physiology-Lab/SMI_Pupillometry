"""ARC A IN CLIP 2 (42612-42630), independent of the clump maps: frame-to-frame motion of the lash band with rivals (as in gc_high.py), and the pictures"""
from gc_highfig import *
n=len(vid(1)); print("clip 2 frames",42609,42609+n-1); fr=range(42612,min(42630,42609+n)); H={f:hp(clean(raw(1,f))[0]) for f in fr}; H3=hp(clean(raw(2,42955))[0]); W={}
b,r=match(H3,H[42616],BAND,(-60,60,-60,60)); print("clip 3 42955 -> clip 2 42616: shift",b[2].round(1),"score",round(b[0],3),"rival",(round(r[0],3),r[2].round(0)) if r else None); W[42616]=b[1]; pol=ap(b[1],BAND)
for f in range(42616,fr[-1]):
    b,r=match(H[f],H[f+1],pol); print(f"{f}->{f+1} shift {b[2].round(1)} score {b[0]:.3f} rival {r[0] if r else 0:.3f}",flush=True); A=b[1]; P=W[f]; W[f+1]=np.hstack([A[:,:2]@P[:,:2],(A[:,:2]@P[:,2]+A[:,2])[:,None]]); pol=ap(A,pol)
pickle.dump(W,open(OUT+"clip2_steps.pkl","wb")); J=json.load(open(OUT+"clump_lines.json")); A3=[l for l in J["lines"] if l["line"]==27][0]["views"]["clip3"]["xy"]; F=[]
for f in (42616,42618,42620,42622,42624,42626):
    q=ap(W[f],A3); y=int(np.clip(q[:,1].mean()-100,0,850)); F.append(np.hstack([pan(raw(1,f),1290,y,394,200,2.4,ttl=str(f)),pan(raw(1,f),1290,y,394,200,2.4,[(27,q)])]))
cv2.imwrite(OUT+"REVIEW/_clip2A.png",np.vstack([np.hstack(F[i:i+2]) for i in (0,2,4)]))
