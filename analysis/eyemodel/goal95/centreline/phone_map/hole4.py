import io,contextlib,cv2
exec(open("hole2.py").read().split("sh=lambda")[0])
V=np.load("full.npz")["49993"];HS=np.linspace(.3,8,24)
def img(f):
    im=V[f-49993-1:f-49993+2].astype(np.float32).mean(0);L=-np.log(np.clip((np.minimum(im,235)-14)/241,.01,1))/.45;return cv2.GaussianBlur(L,(0,0),1.5)
def contrast(I,c):   # inside minus ring, + = bright patch
    m=np.zeros(I.shape,np.uint8);cv2.fillPoly(m,[c.round().astype(np.int32)],1)
    if m.sum()<60:return np.nan
    e=cv2.erode(m,np.ones((5,5),np.uint8));e=e if e.sum()>30 else m;r=cv2.dilate(m,np.ones((19,19),np.uint8))-cv2.dilate(m,np.ones((5,5),np.uint8));return float(I[r>0].mean()-I[e>0].mean())
def scan(L,hole,I):
    u=(hole[:,1]-hole[:,1].min())/np.ptp(hole[:,1]);out=[]
    for a in HS:
        for b in HS:
            if not a<=b<=4*a:continue
            c=cast(L,lift(hole,a+(b-a)*u))
            if np.isfinite(c).all() and c[:,1].min()>HB and c[:,0].min()>1165:out.append((contrast(I,c),a,b,c))
    out=[o for o in out if np.isfinite(o[0])];return max(out,key=lambda o:o[0]) if out else None
I=img(50045);HB=600-20;P0=contrast(I,P);print("contrast of the patch he marked %.3f"%P0)
B2=[cv2.polylines]
rg=np.random.default_rng(1);U=np.linspace(-1,1,6)
for l in("LED_N_near","LED_N_far","other_unit_N","other_unit_T","T_mirror"):
    q=scan(LT[l],H2,I);
    if not q:print(l,"no landing on the visible white");continue
    nul=[]
    for k in range(60):   # same hole moved/mirrored: is a bright landing special?
        h=H2.copy();h=(h-h.mean(0))*[rg.choice([-1,1]),1]+h.mean(0)+[rg.uniform(-90,110),rg.uniform(-25,45)];z=scan(LT[l],h,I)
        if z:nul.append(z[0])
    print(l,"best contrast %.3f heights %.1f-%.1f mm centre"%(q[0],q[1],q[2]),q[3].mean(0).round().tolist(),"| random holes: median %.3f p95 %.3f, share as good %.2f (n %d)"%(np.median(nul),np.percentile(nul,95),np.mean(np.array(nul)>=q[0]),len(nul)),flush=True)
    if l=="LED_N_near":N=q
x0,y0,w,h,s=1160,520,360,250,4;g=np.clip((np.minimum(V[51:54].astype(np.float32).mean(0)[y0:y0+h,x0:x0+w],170)-20)/150*255,0,255).astype(np.uint8);g=cv2.createCLAHE(3.,(4,4)).apply(g);a=cv2.cvtColor(cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
pl=lambda c,col:cv2.polylines(b,[((c-[x0,y0]+.5)*s).astype(int)],True,col,3,16);pl(H2,(60,216,255));pl(P,(255,255,255));pl(N[3],(255,184,92))
for i,(t,c) in enumerate([("Yellow: your hole",(60,216,255)),("White: patch you marked",(255,255,255)),("Blue: where the nose LED could put it",(255,184,92))]):cv2.putText(b,t,(12,900+i*34),0,.9,(0,0,0),6,16);cv2.putText(b,t,(12,900+i*34),0,.9,c,2,16)
cv2.imwrite("SHOW_hole_patch.png",np.vstack([a,b]))
