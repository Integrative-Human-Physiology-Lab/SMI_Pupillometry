# do the two independent dark layers (frames 8-11 and 13-17) show the same pattern? masked correlation over all shifts, after removing the smooth part; same for the eye layers; control = mirrored
import numpy as np,cv2
L={k:np.load("detect/layers_%s.npz"%k) for k in("c1a","c1b","8-11","13-17")};a=b=L["c1a"]
def hp(x,ok):
    w=ok.astype(np.float32);f=lambda s:cv2.GaussianBlur((x*w).astype(np.float32),(0,0),s)/(cv2.GaussianBlur(w,(0,0),s)+1e-3);return f(1.5)-f(12)
def best(A,oa,B,ob):
    A=np.where(oa,A,0);B=np.where(ob,B,0);R=[];H,W=A.shape;h2,w2=B.shape
    for dy in range(-50,51):
        for dx in range(-50,51):
            y0,y1=max(0,-dy),min(H,h2-dy);x0,x1=max(0,-dx),min(W,w2-dx)
            if y1-y0<25 or x1-x0<60:continue
            m=oa[y0:y1,x0:x1]&ob[y0+dy:y1+dy,x0+dx:x1+dx]
            if m.sum()<.35*oa.sum():continue
            u=A[y0:y1,x0:x1][m];v=B[y0+dy:y1+dy,x0+dx:x1+dx][m];R.append((np.corrcoef(u,v)[0,1],dx,dy))
    R.sort(reverse=True);r=np.array(R);far=r[(abs(r[:,1]-r[0,1])>8)|(abs(r[:,2]-r[0,2])>15)];ra,rb=a["roi"],b["roi"]
    return "best %.2f at move (%d,%d) px 9->16 | best elsewhere %.2f | median %.2f"%(r[0,0],2*r[0,1]+rb[0]-ra[0],2*r[0,2]+rb[1]-ra[1],far[0,0] if len(far) else -1,np.median(r[:,0]))

er=lambda o:cv2.erode(o.astype(np.uint8),np.ones((7,7)))>0
for p,q in(("c1a","c1b"),("c1a","13-17"),("c1b","13-17"),("c1a","8-11"),("c1b","8-11")):
    a,b=L[p],L[q]
    for k in("M","E"):
        A,B=hp(a[k],a["ok"]),hp(b[k],b["ok"]);oa,ob=er(a["ok"]),er(b["ok"]);print(p,"vs",q,{"M":"DARK","E":"eye "}[k],best(A,oa,B,ob).replace("9->16",""),"| mirrored",best(A[:,::-1],oa[:,::-1],B,ob).split("|")[0].split(" at ")[0])
