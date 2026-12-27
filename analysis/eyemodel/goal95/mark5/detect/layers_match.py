# do the two independent dark layers (frames 8-11 and 13-17) show the same pattern? masked correlation over all shifts, after removing the smooth part; same for the eye layers; control = mirrored
import numpy as np,cv2
a,b=np.load("detect/layers_8-11.npz"),np.load("detect/layers_13-17.npz")
def hp(x,ok):
    w=ok.astype(np.float32);f=lambda s:cv2.GaussianBlur((x*w).astype(np.float32),(0,0),s)/(cv2.GaussianBlur(w,(0,0),s)+1e-3);return f(1.5)-f(12)
def best(A,oa,B,ob):
    A=np.where(oa,A,0);B=np.where(ob,B,0);R=[];H,W=A.shape;h2,w2=B.shape
    for dy in range(-45,46):
        for dx in range(-35,36):
            y0,y1=max(0,-dy),min(H,h2-dy);x0,x1=max(0,-dx),min(W,w2-dx)
            if y1-y0<25 or x1-x0<60:continue
            m=oa[y0:y1,x0:x1]&ob[y0+dy:y1+dy,x0+dx:x1+dx]
            if m.sum()<.35*oa.sum():continue
            u=A[y0:y1,x0:x1][m];v=B[y0+dy:y1+dy,x0+dx:x1+dx][m];R.append((np.corrcoef(u,v)[0,1],dx,dy))
    R.sort(reverse=True);r=np.array(R);far=r[(abs(r[:,1]-r[0,1])>8)|(abs(r[:,2]-r[0,2])>15)];ra,rb=a["roi"],b["roi"]
    return "best %.2f at move (%d,%d) px 9->16 | best elsewhere %.2f | median %.2f"%(r[0,0],2*r[0,1]+rb[0]-ra[0],2*r[0,2]+rb[1]-ra[1],far[0,0] if len(far) else -1,np.median(r[:,0]))
for k in("M","E","y"):
    A,B=hp(a[k],a["ok"]),hp(b[k],b["ok"]);er=lambda o:cv2.erode(o.astype(np.uint8),np.ones((7,7)))>0;oa,ob=er(a["ok"]),er(b["ok"])
    print({"M":"dark layer","E":"eye layer","y":"raw frames 9,16"}[k],best(A,oa,B,ob),"| MIRRORED control:",best(A[:,::-1],oa[:,::-1],B,ob))
