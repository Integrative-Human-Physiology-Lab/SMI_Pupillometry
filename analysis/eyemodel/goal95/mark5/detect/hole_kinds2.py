import json,numpy as np,cv2,pickle,sys
sys.path[:0]=["D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet","C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"]
import mc2_gpu;mc2_gpu.acquire("hole kinds");import torch,dirnet as dn
sd=torch.load("D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/dirnet_60.pt",map_location="cuda");net=dn.Net([v.shape[0] for v in sd.values() if v.dim()==4][0]).cuda().eval();net.load_state_dict(sd)
D=pickle.load(open("detect/strand_all.pkl","rb"));cl=pickle.load(open("detect/strand_em.pkl","rb"))["clip"];F=[int(f) for f in D["G0"]["F"]];X={f:np.concatenate([np.asarray(x[t]) for x in cl["X"]]) for t,f in enumerate(F)};print("frames",F);h0=50040 if 50040 in X else min(X,key=lambda f:abs(f-50040))
LS=json.load(open("lines.json"))["lines"];q={l["line"]:np.array(l["pts"],float)-[900,0] for l in LS if l["frame"]==50040};o=lambda a:a if a[0,1]<a[-1,1] else a[::-1];allp=np.concatenate([q[i] for i in(8,7,14,17,11,15,24)]);x0,y0=(allp.min(0)-60).astype(int);x1,y1=(allp.max(0)+70).astype(int);x1=min(x1,787);W,H=x1-x0,y1-y0
def aff(f):   # frame -> 50040
    Q=np.c_[X[h0],np.ones(len(X[h0]))];w=np.ones(len(Q))
    for _ in range(6):c=np.linalg.lstsq(Q*w[:,None],X[f]*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X[f]-Q@c).T)/.7))
    return c
P={};lid={}
for f in F:
    I=cv2.imread(f"f/{f}.png",0)[:,:787];J=cv2.resize(I,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA);h,w=J.shape;x=np.pad(J,((0,(-h)%8),(0,(-w)%8)),mode="reflect").astype(np.float32)/255
    with torch.no_grad():p=net(dn.norm(torch.from_numpy(x)[None,None].cuda())).sigmoid().amax(1)[0].cpu().numpy()[:h,:w]
    p=cv2.resize(p,(787,I.shape[0]));c=aff(f);yy,xx=np.mgrid[y0:y1,x0:x1].astype(float);m=np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)],1)@c;P[f]=cv2.remap(p,m[:,0].reshape(H,W).astype(np.float32),m[:,1].reshape(H,W).astype(np.float32),cv2.INTER_LINEAR);lid[f]=X[f][:,1].mean()-X[h0][:,1].mean()
mc2_gpu.release()
left=np.vstack([o(q[i]) for i in(8,7,14)]);right=np.vstack([o(q[i]) for i in(17,11)]+[o(q[15])]);t24=q[24] if q[24][0,0]<q[24][-1,0] else q[24][::-1];off=np.array([x0,y0]);M=np.zeros((H,W),np.uint8);cv2.fillPoly(M,[(np.vstack([left,t24,right[::-1]])-off).round().astype(np.int32)],1);R=np.zeros((H,W),np.uint8);r15=o(q[15]);cv2.fillPoly(R,[(np.vstack([r15,t24,(r15+[45,-8])[::-1]])-off).round().astype(np.int32)],1);R[M>0]=0
lab_=lambda p,t:cv2.connectedComponentsWithStats((p<=t).astype(np.uint8),connectivity=4)
for t in(.3,.4,.5):
    m,lab,st,ce=lab_(P[h0],t);out={"inside K":[],"K / trident":[]};L2={f:lab_(P[f],t) for f in F}
    for i in range(1,m):
        A=lab==i;a=int(st[i,4])
        if not 80<=a<=4000:continue
        k="inside K" if (A&(M>0)).sum()>.7*a else "K / trident" if (A&(R>0)).sum()>.5*a else None
        if not k:continue
        s=[]
        for f in F:
            if f==h0:continue
            m2,l2,s2,_=L2[f];b=0
            for dy in range(-6,7,2):
                for dx in range(-6,7,2):
                    B=np.zeros_like(A);yy,xx=np.nonzero(A);yy2,xx2=yy+dy,xx+dx;g=(yy2>=0)&(yy2<H)&(xx2>=0)&(xx2<W);n=np.bincount(l2[yy2[g],xx2[g]],minlength=m2);n[0]=0;j=n.argmax()
                    if n[j]:b=max(b,n[j]/(a+s2[j,4]-n[j]))
            s.append((abs(f-h0),b))
        s=np.array(s);out[k].append((a,(ce[i]+off).round().astype(int).tolist(),[round(float(s[(s[:,0]>=u)&(s[:,0]<=v),1].mean()),2) for u,v in((1,2),(3,5),(6,9))],round(float((s[:,1]>.5).mean()),2)))
    print("line strength over %.1f"%t)
    for k,v in out.items():
        print("  %s: %d gaps"%(k,len(v)),"| mean overlap with own shape 1-2 / 3-5 / 6-9 frames away",np.round(np.mean([z[2] for z in v],0),2) if v else "-","| (size, place, overlaps, share of frames over .5)",v)
pickle.dump(dict(P=P,off=off,M=M,R=R,h0=h0),open("detect/hole_kinds.pkl","wb"))
