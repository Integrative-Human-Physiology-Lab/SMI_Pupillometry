# change of line direction over 4 frames, after following the lashes; averaged along the line (9 px), only where a clear line exists in both frames
from show2 import *;import views as V
os.makedirs(D+"v/dirchange",exist_ok=True)
def ori(f):
    l,g=logim(im(f));l=cv2.GaussianBlur(l,(0,0),2);gx,gy=cv2.Sobel(l,5,1,0),cv2.Sobel(l,5,0,1);b=lambda a:cv2.GaussianBlur(a,(0,0),8);return b(gx*gx-gy*gy),b(2*gx*gy),b(gx*gx+gy*gy)
if __name__=="__main__":
    S=[int(q) for q in sys.argv[1:]]
    for i,(c,f) in enumerate(V.L):
        if S and f not in S:continue
        a=im(f);o=None
        for st in(4,-4,3,-3,2,-2):
            j=i+st
            if 0<=j<len(V.L) and V.L[j][0]==c and V.G["state"][i]==2 and V.G["state"][j]==2:break
        else:j=None
        if j is not None:
            y,x=np.mgrid[0:1080,0:960].astype(np.float32);hx,hy=V.field(2*i+1,x+900,y);u,v=V.field(2*j,hx,hy);A=ori(f);B_=[cv2.remap(q,(u-900).astype(np.float32),v.astype(np.float32),1) for q in ori(V.L[j][1])]
            d=np.degrees(.5*np.arctan2(A[0]*B_[1]-A[1]*B_[0],A[0]*B_[0]+A[1]*B_[1]))*np.sign(j-i);co=np.minimum(np.hypot(A[0],A[1])/(A[2]+1e-5),np.hypot(B_[0],B_[1])/(B_[2]+1e-5));e=np.minimum(A[2],B_[2]);w=np.clip((co-.35)*3,0,1)*np.clip(e/.03,0,1);t=np.clip(d/15,-1,1)*w
            o=np.repeat((a*.9)[...,None],3,2);w=np.abs(t)[...,None]*.75;o=o*(1-w)+np.where(t[...,None]>0,np.array([40,140,255.]),np.array([255,140,40.]))*w;o[:,W-3:]=0;o=o.clip(0,255).astype(np.uint8)
        if o is None:o=np.full((1080,960),40,np.uint8);cv2.putText(o,"Not available in this frame",(230,600),0,1.1,230,2,16)
        cv2.imwrite(D+f"v/dirchange/{f}.png",o)
