# Valentin's clump K (lines 8, 26, 7, 15, 24, 11, 17, 14) against the finder and the holes, frames 50006 and 50040
import json,numpy as np,cv2,sys,os
from scipy.spatial import cKDTree
sys.path[:0]=["D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet","C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"]
import mc2_gpu;mc2_gpu.acquire("K compare");import torch,dirnet as dn
sd=torch.load("D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/dirnet_60.pt",map_location="cuda");net=dn.Net([v.shape[0] for v in sd.values() if v.dim()==4][0]).cuda().eval();net.load_state_dict(sd)
LS=json.load(open("lines.json"))["lines"];KS=[8,26,7,15,24,11,17,14];rows=[]
def rs(x,n=1.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
for h in(50006,50040):
    I=cv2.imread(f"f/{h}.png",0)[:,:787];K={q["line"]:rs(np.array(q["pts"],float)-[900,0]) for q in LS if q["frame"]==h and q["line"] in KS};A=np.concatenate(list(K.values()));x0,y0=(A.min(0)-45).astype(int).clip(0);x1,y1=(A.max(0)+45).astype(int);x1=min(x1,787)
    z=.6;J=cv2.resize(I,None,fx=z,fy=z,interpolation=cv2.INTER_AREA);H,W=J.shape;x=np.pad(J,((0,(-H)%8),(0,(-W)%8)),mode="reflect").astype(np.float32)/255
    with torch.no_grad():p=net(dn.norm(torch.from_numpy(x)[None,None].cuda())).sigmoid().amax(1)[0].cpu().numpy()[:H,:W]
    p=cv2.resize(p,(787,I.shape[0]));w=(p>.35).astype(np.uint8);m,lab,st,ce=cv2.connectedComponentsWithStats(1-w,connectivity=4);Z=3.2;c=lambda im:cv2.resize(im[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC);a=cv2.cvtColor(np.clip(c(I).astype(float)*1.6,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR);b=a.copy();d=a.copy()
    T=cKDTree(np.argwhere(w)[:,::-1]);cov={k:float((T.query(v)[0]<2).mean()) for k,v in K.items()}
    for i,(k,v) in enumerate(K.items()):
        q=((v-[x0,y0])*Z);cl=tuple(int(t) for t in cv2.cvtColor(np.uint8([[[i*22,190,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(b,[(q*8).round().astype(np.int32)],False,cl,2,cv2.LINE_AA,3);u=tuple(int(t) for t in q[len(q)//2]);cv2.putText(b,str(k),u,0,.7,(0,0,0),4,cv2.LINE_AA);cv2.putText(b,str(k),u,0,.7,cl,2,cv2.LINE_AA)
    pc=c(p).clip(0,1)[...,None];d=d*(1-.8*pc)+np.array([40,220,255])*.8*pc;hull=cv2.convexHull(A.astype(np.float32));n=0
    for i in range(1,m):
        if 30<=st[i,4]<=2500 and cv2.pointPolygonTest(hull,tuple(float(t) for t in ce[i]),True)>-4:
            n+=1;g=cv2.resize((lab[y0:y1,x0:x1]==i).astype(np.uint8),None,fx=Z,fy=Z,interpolation=cv2.INTER_NEAREST)>0;d[g]=d[g]*.45+np.array([200,120,40])*.55
    o=np.hstack([a,b,d.clip(0,255).astype(np.uint8)]);o=cv2.copyMakeBorder(o,34,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(o,f"frame {h} | video | your clump K | finder (yellow) and gaps it closes in (blue)",(8,24),0,.7,(255,255,255),1,cv2.LINE_AA);rows.append(o);X=[(i,j) for i in K for j in K if i<j and cKDTree(K[i]).query(K[j])[0].min()<2.5];print(h,"lines in K",len(K),"| lines that touch in the picture (< 2.5 px):",X,"| finder covers",{k:round(v,2) for k,v in cov.items()},"mean %.2f"%np.mean(list(cov.values())),"| gaps inside K:",n)
mc2_gpu.release();W=max(r.shape[1] for r in rows);cv2.imwrite("nets/k_compare.png",np.vstack([cv2.copyMakeBorder(r,0,0,0,W-r.shape[1],cv2.BORDER_CONSTANT) for r in rows]))
