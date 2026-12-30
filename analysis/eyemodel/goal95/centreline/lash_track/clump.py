# hold the clump still (frame-50009 coordinates), stack frames per group: median = clump, spread = what slides behind it
from link import *
D=pickle.load(open("maps_dev_clips1235.pkl","rb"));o_=np.array(O[0][2],float);Z=3
x0,y0=(o_-[190,130]).astype(int);w,h=380,260
gx,gy=np.meshgrid(x0+np.arange(w*Z)/Z,y0+np.arange(h*Z)/Z);GP=np.stack([gx,gy],-1).reshape(-1,2)
def warp(c,f):
    im=full_raw(c,f).astype(np.float32);m_=Map(*D[c][f]);q=np.vstack([m_(a) for a in np.array_split(GP,40)]).reshape(h*Z,w*Z,2).astype(np.float32)
    I=cv2.remap(im,q[...,0],q[...,1],cv2.INTER_CUBIC,borderValue=np.nan);L=np.log(np.clip(I,4,255));return L
groups={"clip1 before blink":(0,range(49995,50017)),"clip1 after blink":(0,range(50030,50050)),"clip2 lid higher":(1,range(42612,42621)),"clip3 lid higher":(2,range(42950,42958)),"clip5":(4,range(42702,42731))}
out={}
for n,(c,fr) in groups.items():
    ref=None;K=[]
    for f in fr:
        L=warp(c,f);b=cv2.GaussianBlur(np.nan_to_num(L,nan=4.),(0,0),25*Z);K.append(L-b)
    K=np.array(K);out[n]=(np.nanmedian(K,0),np.nanstd(K,0),K[len(K)//2]);print(n,len(K),"frames, spread median %.3f"%np.nanmedian(out[n][1]),flush=True)
pickle.dump(dict(out=out,x0=x0,y0=y0,Z=Z),open("clump_stacks.pkl","wb"))
G=lambda a,lo,hi:cv2.cvtColor((np.clip((np.nan_to_num(a)-lo)/(hi-lo),0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
R=[]
for n,(m,s,one) in out.items():
    r=[G(one,-.6,.4),G(m,-.6,.4),G(s,0,.25)]
    for a,t in zip(r,(n+": one frame","clump held still, stack","what moves (bright)")):cv2.putText(a,t,(10,34),0,1,(80,255,255),2)
    R.append(np.hstack(r))
cv2.imwrite("clump_stacks.png",cv2.resize(np.vstack(R),None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA))
