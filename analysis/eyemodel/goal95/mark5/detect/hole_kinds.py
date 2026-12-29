# Valentin #169: gaps inside K against the gap between K and the trident (right of 15). shape change against time, frames around 50006 and 50040. K's outline closed by its own lines; same place, same tool, only the kind differs. control: distance matched by using gap size as well
import json,numpy as np,cv2,pickle,os
Z=np.load("detect/_dir_tmp.npz");HG=Z["HG"];PR=Z["PR"].max(1);lo=Z["lo"];S=pickle.load(open("detect/strand_all.pkl","rb"));C=np.concatenate([np.asarray(c,float) for c in S["C"]]);LS=json.load(open("lines.json"))["lines"];H,W=PR.shape[1:]
def tocommon(h,p):
    X=np.concatenate([np.asarray(x,float) for x in S["OUT"][h]["X"]]);Q=np.c_[X,np.ones(len(X))];w=np.ones(len(X))
    for _ in range(6):c=np.linalg.lstsq(Q*w[:,None],C*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(C-Q@c).T)/.7))
    return np.c_[p,np.ones(len(p))]@c-lo
print("frames near:",[int(h) for h in HG if 49985<h<50060])
def gaps(P,thr=90):
    w=(P>thr).astype(np.uint8);m,lab,st,ce=cv2.connectedComponentsWithStats(1-w,connectivity=4);return lab,st,ce,m
for h0 in(50006,50040):
    if h0 not in HG:
        near=HG[np.argmin(abs(HG-h0))];print(h0,"not among the good frames, nearest",near);continue
    k0=int(np.nonzero(HG==h0)[0][0]);q={l["line"]:tocommon(h0,np.array(l["pts"],float)-[900,0]) for l in LS if l["frame"]==h0};o=lambda a:a if a[0,1]<a[-1,1] else a[::-1]
    left=np.vstack([o(q[i]) for i in(8,7,14)]);right=np.vstack([o(q[i]) for i in(17,11,15)]);poly=np.vstack([left,o(q[24]) if q[24][0,0]<q[24][-1,0] else q[24][::-1],right[::-1]]);M=np.zeros((H,W),np.uint8);cv2.fillPoly(M,[poly.round().astype(np.int32)],1)
    tr=right+[0,0];R=np.zeros((H,W),np.uint8);band=np.vstack([right,(right+[34,-6])[::-1]]);cv2.fillPoly(R,[band.round().astype(np.int32)],1);R[M>0]=0
    F=[k for k in range(len(HG)) if abs(HG[k]-h0)<=16];lab,st,ce,m=gaps(PR[k0]);res={"inside K":[],"between K and trident":[]}
    for i in range(1,m):
        A=lab==i;a=st[i,4]
        if not 25<=a<=2500:continue
        kind="inside K" if (A&(M>0)).sum()>.7*a else "between K and trident" if (A&(R>0)).sum()>.5*a else None
        if kind is None:continue
        s=[]
        for k in F:
            if k==k0:continue
            G=PR[k]<=90;best=0;y0,x0=np.argwhere(A).min(0);y1,x1=np.argwhere(A).max(0)+1
            l2,s2,_,m2=gaps(PR[k])
            for dy in range(-6,7,2):
                for dx in range(-6,7,2):
                    B=np.roll(A,(dy,dx),(0,1));ids=np.bincount(l2[B],minlength=m2);ids[0]=0;j=ids.argmax()
                    if j==0:continue
                    it=ids[j];best=max(best,it/(a+s2[j,4]-it))
            s.append((abs(int(HG[k])-h0),best))
        res[kind].append((int(a),np.round(ce[i]).astype(int).tolist(),np.array(s)))
    for kind,v in res.items():
        print(h0,kind,"gaps:",len(v))
        for a,c,s in v:print("    size %4d at %s: overlap with its own shape, 1-3 frames away %.2f, 4-8 %.2f, 9-16 %.2f"%(a,c,*[np.mean(s[(s[:,0]>=x)&(s[:,0]<=y),1]) if ((s[:,0]>=x)&(s[:,0]<=y)).any() else np.nan for x,y in((1,3),(4,8),(9,16))]))
