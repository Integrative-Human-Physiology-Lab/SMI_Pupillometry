from show2 import *;import views as V,warnings;warnings.filterwarnings("ignore");k,n=int(sys.argv[1]),int(sys.argv[2]);OUT={q:D+"v/"+q for q in("clumpshadow","dirchange")}
for q in list(OUT.values())+[D+"detect/maps"]:os.makedirs(q,exist_ok=True)
def ori(f):
    l,g=logim(im(f));l=cv2.GaussianBlur(l,(0,0),2);gx,gy=cv2.Sobel(l,5,1,0),cv2.Sobel(l,5,0,1);b=lambda a:cv2.GaussianBlur(a,(0,0),4);c,s=b(gx*gx-gy*gy),b(2*gx*gy);return c,s,b(gx*gx+gy*gy)
for i,(c,f) in list(enumerate(V.L))[k::n]:
    s_,c_,F=maps(f);np.savez_compressed(D+f"detect/maps/{f}.npz",shadow=(s_*255).astype(np.uint8),clump=(c_*255).astype(np.uint8));cv2.imwrite(OUT["clumpshadow"]+f"/{f}.png",over(f))
    j=i+1 if i+1<len(V.L) and V.L[i+1][0]==c else i-1;o=None
    if V.G["state"][i] and V.G["state"][j]:
        y,x=np.mgrid[0:1080,0:960].astype(np.float32);hx,hy=V.field(2*i+1,x+900,y);u,v=V.field(2*j,hx,hy);A=ori(f);h=V.L[j][1];B_=[cv2.remap(q,(u-900).astype(np.float32),v.astype(np.float32),1) for q in ori(h)];d=.5*np.arctan2(A[1]*B_[0]-A[0]*B_[1],A[0]*B_[0]+A[1]*B_[1]);d=np.degrees(d)*(1 if j>i else -1)*-1
        co=np.minimum(np.hypot(A[0],A[1])/(A[2]+1e-4),np.hypot(B_[0],B_[1])/(B_[2]+1e-4));w=np.clip((co-.3)*2,0,1)*np.clip(F["line"]/.05,0,1);t=np.clip(d/12,-1,1)*w;o=np.repeat((im(f)*.8)[...,None],3,2);w=np.abs(t)[...,None]*.8;o=o*(1-w)+np.where(t[...,None]>0,np.array([40,140,255.]),np.array([255,140,40.]))*w;o[:,W-3:]=0;o=o.clip(0,255).astype(np.uint8)
    if o is None:o=np.full((1080,960),40,np.uint8);cv2.putText(o,"The lashes are hidden in this frame",(150,600),0,1.1,230,2,16)
    cv2.imwrite(OUT["dirchange"]+f"/{f}.png",o)
print("done",k)
