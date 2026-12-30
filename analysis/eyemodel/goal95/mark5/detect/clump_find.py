# clump detector v1, whole lash area of clip 1, not told where K is: holes of the finder map that keep their shape over the frames (in lash coordinates) are joined over shared walls; growth stops at gaps that do not keep it. null: holes tested at a wrong place. score at the end only: overlap with K drawn by Valentin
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
from concurrent.futures import ThreadPoolExecutor
r=np.random.default_rng(0);best=None
near=np.zeros((H,W),np.uint8)
for p in P.values():near|=(p>.4).astype(np.uint8)
near=cv2.dilate(near,np.ones((15,15)))>0
for t in(.3,.4,.5):
    LB={f:cv2.connectedComponentsWithStats((P[f]<=t).astype(np.uint8),connectivity=4) for f in F};m,lab,st,ce=LB[h0];ids=[k for k in range(1,m) if 60<=st[k,4]<=4000 and near[lab==k].mean()>.9]
    def one(k):
        A=lab==k;v=[shape(A,LB[f][1],LB[f][2],LB[f][0]) for f in F if f!=h0];n=[]
        for _ in range(3):
            g=r.choice([-1,1],2)*r.integers(18,40,2);n.append(np.mean([shape(A,LB[f][1],LB[f][2],LB[f][0],g) for f in F if f!=h0]))
        return np.mean(v),np.mean(n)
    with ThreadPoolExecutor(12) as ex:V=np.array(list(ex.map(one,ids)))
    th=np.quantile(V[:,1],.95);ok=V[:,0]>th;inK=np.array([K[lab==k].mean()>.7 for k in ids])
    print("line strength %.1f: %d holes, shape kept %.2f, at a wrong place %.2f, limit %.2f -> %d kept | holes inside K %d, kept %d; outside kept %.2f"%(t,len(ids),V[:,0].mean(),V[:,1].mean(),th,ok.sum(),inK.sum(),(ok&inK).sum(),ok[~inK].mean()))
    # join over shared walls: walls <= 9 px wide with a line over the whole shared side in most frames
    D_=[cv2.dilate((lab==k).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0 for k in ids];med=np.median(np.array([P[f] for f in F]),0);par=list(range(len(ids)))
    def find(a):
        while par[a]!=a:a=par[a]
        return a
    for a in range(len(ids)):
        for b in range(a+1,len(ids)):
            if ok[a] and ok[b]:
                w=D_[a]&D_[b]
                if w.sum()>40 and med[w].max()>t:par[find(a)]=find(b)
    G={}
    for a in range(len(ids)):
        if ok[a]:G.setdefault(find(a),[]).append(a)
    out=np.zeros((H,W),int);S=[]
    for n,(g,mem) in enumerate(sorted(G.items(),key=lambda q:-len(q[1])),1):
        A=np.zeros((H,W),np.uint8)
        for a in mem:A|=(lab==ids[a]).astype(np.uint8)
        A=cv2.morphologyEx(A,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))>0;out[A]=n;S.append((len(mem),int(A.sum()),(A&K).sum()/(A|K).sum(),(A&K).sum()/A.sum(),(A&K).sum()/K.sum()))
    e=max(S,key=lambda z:z[2]);print("   structures %d (2 or more holes: %d), largest holds %d holes, %d px | best match with K: %d holes, overlap %.2f, share of it inside K %.2f, share of K covered %.2f"%(len(S),sum(z[0]>1 for z in S),S[0][0],S[0][1],*[e[0],e[2],e[3],e[4]]))
    if best is None or e[2]>best[0]:best=(e[2],t,out)
I=cv2.imread(f"f/{h0}.png",0)[y0:y1,x0:x1];I=np.clip(I.astype(float)*1.6+20,0,255).astype(np.uint8);C=cv2.cvtColor(I,cv2.COLOR_GRAY2BGR);z=C.copy();r2=np.random.default_rng(3)
for n in range(1,best[2].max()+1):z[best[2]==n]=cv2.cvtColor(np.uint8([[[(n*47)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]
z=cv2.addWeighted(C,.6,z,.4,0);cn,_=cv2.findContours(K.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);z=cv2.resize(z,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);cv2.drawContours(z,[c*2 for c in cn],-1,(255,255,255),2);cv2.imwrite("nets/clump_find1.png",np.vstack([cv2.resize(C,None,fx=2,fy=2),z]) if W>H*1.3 else np.hstack([cv2.resize(C,None,fx=2,fy=2),z]));print("best",best[:2])
