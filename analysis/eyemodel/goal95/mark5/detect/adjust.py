# how small an adjustment keeps Valentin's match over frames? (1) score the two settings; (2) keep the shape and heights fixed, allow only a small shift of the whole predicted shadow per frame
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from c2fit_core import *
Q={}
for n in("42615","42621"):c=json.load(open(f"saved/live_clip2_{n}_valentin.json"))["cast"];Q[n]=([c[k] for k in("top","bottom","bulge","tilt","up")],c["lamp"]);print(n,Q[n])
for n,(q,l) in Q.items():
    print("setting made at",n)
    for f in range(42613,42627):
        a,b=beats(f,q,l);B=max(((val(f,q,l,off=(dx,dy))-.012*np.hypot(dx,dy)),dx,dy) for dx in range(-24,25,3) for dy in range(-24,25,3));M=max(((val(f,q,l,mir=True,off=(dx,dy))-.012*np.hypot(dx,dy)),dx,dy) for dx in range(-24,25,3) for dy in range(-24,25,3));print("  frame %2d as is %.2f beats %.0f%% | after a small shift (%+d,%+d) %.2f | mirrored clump after its best shift (%+d,%+d) %.2f"%(f-42608,a,b,B[1],B[2],B[0],M[1],M[2],M[0]))
R=[];n="42621";q,l=Q[n];c=dict(zip(("top","bottom","bulge","tilt","up"),q),lamp=l)
for f in(42615,42621,42625):
    a=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8);z=2;X=(200,350,720,0);u=cv2.resize(a[X[1]:X[1]+340,X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=u.copy();k=lambda p:((np.asarray(p)-X[:2]+.5)*z).astype(np.int32)
    for s in shadow(f,c):
        s=s[np.isfinite(s).all(1)]
        if len(s)>1:cv2.polylines(e,[k(s)],0,(230,240,95),1,16)
    cv2.putText(u,"frame %d"%(f-42608),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack(R))
