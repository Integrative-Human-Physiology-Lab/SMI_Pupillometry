# clump detector v2: solid dark cores (wider than one lash) in the lash-aligned mean picture grow over their holes; from v1, whole lash area of clip 1, not told where K is: holes of the finder map that keep their shape over the frames (in lash coordinates) are joined over shared walls; growth stops at gaps that do not keep it. null: holes tested at a wrong place. score at the end only: overlap with K drawn by Valentin
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/hole_kinds2_cpu.py").read();a=s.index("allp=np.concatenate");i=s.index("def aff(f)");j=s.index("left=np.vstack")
exec(s[:a].rstrip(";"));allX=X[h0];x0,y0=np.maximum(allX.min(0)-40,0).astype(int);x1,y1=(allX.max(0)+40).astype(int);x1=min(x1,787);y1=min(y1,1080);W,H=x1-x0,y1-y0;off=np.array([x0,y0])
exec(s[i:j]);left=np.vstack([o(q[k]) for k in(8,7,14)]);right=np.vstack([o(q[k]) for k in(17,11)]+[o(q[15])]);t24=q[24] if q[24][0,0]<q[24][-1,0] else q[24][::-1];K=np.zeros((H,W),np.uint8);cv2.fillPoly(K,[(np.vstack([left,t24,right[::-1]])-off).round().astype(np.int32)],1);K=K>0
print("area",W,H,"K",int(K.sum()),"px")
def shape(A,l2,s2,m2,far=(0,0)):
    yy,xx=np.nonzero(A);a=len(yy);b=0
    for dy in range(-6,7,2):
        for dx in range(-6,7,2):
            y,x=yy+dy+far[0],xx+dx+far[1];g=(y>=0)&(y<H)&(x>=0)&(x<W)
            if g.sum()<a*.9:continue
            n=np.bincount(l2[y[g],x[g]],minlength=m2);n[0]=0;k=n.argmax()
            if n[k]:b=max(b,n[k]/(a+s2[k,4]-n[k]))
    return b

from scipy import ndimage as nd
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
Z=[]
for f in F:
    I=cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32);c=aff(f);yy,xx=np.mgrid[y0:y1,x0:x1].astype(float);m=np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)],1)@c;Z.append(cv2.remap(np.minimum(I,190),m[:,0].reshape(H,W).astype(np.float32),m[:,1].reshape(H,W).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
Z=np.array(Z);sm=lambda a,s:cv2.GaussianBlur(a,(0,0),s);lg=np.log(Z+12);A_=np.median(lg,0).astype(np.float32);md=np.median(np.array([P[f] for f in F]),0)
bg=cv2.GaussianBlur(cv2.morphologyEx(sm(A_,1.5),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61))),(0,0),12);Dk=np.maximum(bg-sm(A_,1.),0)
pts=(allX-off).round().astype(int);ok=(pts[:,0]>=0)&(pts[:,0]<W)&(pts[:,1]>=0)&(pts[:,1]<H);on=Dk[pts[ok,1],pts[ok,0]]
def iou(a,b):return (a&b).sum()/max((a|b).sum(),1)
r=np.random.default_rng(1);yk,xk=np.nonzero(K);KS=[]      # chance: K's outline at other places inside the lash zone
zone=cv2.dilate((md>.3).astype(np.uint8),np.ones((9,9)))>0
while len(KS)<200:
    fl=r.random()<.5;a=np.deg2rad(r.uniform(-25,25));x=(xk-xk.mean())*(-1 if fl else 1);y=yk-yk.mean();X2=(np.cos(a)*x-np.sin(a)*y+r.uniform(40,W-40)).round().astype(int);Y2=(np.sin(a)*x+np.cos(a)*y+r.uniform(40,H-40)).round().astype(int);g=(X2>=0)&(X2<W)&(Y2>=0)&(Y2<H)
    if g.mean()<.97:continue
    B=np.zeros((H,W),bool);B[Y2[g],X2[g]]=1;B=nd.binary_closing(B)
    if zone[B].mean()<.5 or iou(B,K)>.2:continue
    KS.append(B)
best=None
for qv in(.25,.4,.55):
    th=np.quantile(on,qv);dark=(Dk>th);dark=nd.binary_opening(dark,iterations=1);dt=nd.distance_transform_edt(dark);one=np.median(dt[pts[ok,1],pts[ok,0]])
    for wid in(5,7):
        pk=peak_local_max(sm(dt.astype(np.float32),1.5),min_distance=12,threshold_abs=wid,exclude_border=False)
        if len(pk)<2:continue
        fill=dark.copy();lab_h,nh=nd.label(~dark);sz=nd.sum(np.ones_like(lab_h),lab_h,range(1,nh+1));tb=set(np.unique(np.r_[lab_h[0],lab_h[-1],lab_h[:,0],lab_h[:,-1]]));holes=[k for k in range(1,nh+1) if k not in tb and 40<=sz[k-1]<=4000]
        for k in holes:fill|=lab_h==k
        mk=np.zeros((H,W),int);mk[pk[:,0],pk[:,1]]=np.arange(1,len(pk)+1);ws=watershed(-dt,mk,mask=fill);S=[ws==k for k in range(1,len(pk)+1)]
        # neighbours share a hole or a wide solid neck -> one clump
        par=list(range(len(pk)))
        def find(a):
            while par[a]!=a:a=par[a]
            return a
        for a in range(len(pk)):
            for b in range(a+1,len(pk)):
                ed=nd.binary_dilation(S[a],iterations=2)&nd.binary_dilation(S[b],iterations=2)
                if ed.sum()>8 and dt[ed].max()>.75*min(dt[tuple(pk[a])],dt[tuple(pk[b])]):par[find(a)]=find(b)
        G={}
        for a in range(len(pk)):G.setdefault(find(a),np.zeros((H,W),bool));G[find(a)]|=S[a]
        C_=[g for g in G.values() if g.sum()>800];sc=[iou(g,K) for g in C_]
        if not C_:continue
        ch=np.array([max(iou(g,B) for g in C_) for B in KS]);j=int(np.argmax(sc));print("darkness limit %.0f %%, core half-width %d px: lash half-width %.1f, cores %d, holes %d, clumps %d (sizes %s) | best match with K %.2f (inside K %.2f, K covered %.2f) | K outline elsewhere: median %.2f, 95 %% %.2f"%(100*qv,wid,one,len(pk),len(holes),len(C_),sorted([int(g.sum()) for g in C_],reverse=True)[:6],sc[j],(C_[j]&K).sum()/C_[j].sum(),(C_[j]&K).sum()/K.sum(),np.median(ch),np.quantile(ch,.95)))
        if best is None or sc[j]>best[0]:best=(sc[j],qv,wid,C_,dark)
I=np.exp(A_)-12;I=np.clip((I-I.min())/(np.percentile(I,97)-I.min())*255,0,255).astype(np.uint8);C=cv2.cvtColor(I,cv2.COLOR_GRAY2BGR);z=C.copy()
for n,g in enumerate(best[3]):z[g]=cv2.cvtColor(np.uint8([[[(n*37)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]
z=cv2.addWeighted(C,.55,z,.45,0);cn,_=cv2.findContours(K.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);z=cv2.resize(z,None,fx=2,fy=2);cv2.drawContours(z,[c*2 for c in cn],-1,(255,255,255),2);cv2.imwrite("nets/clump_find2.png",np.vstack([cv2.resize(C,None,fx=2,fy=2),z]));print("shown:",best[:3])
