# Shadow outline from SINGLE frames (no averaging over a moving lid): local darkness against the lit white, light spatial smoothing only. -> detect/outline_single.npz
import numpy as np,cv2
from skimage.morphology import remove_small_objects
def dark(g,sm=2.0):
    m=cv2.medianBlur(np.clip(g,0,255).astype(np.uint8),5).astype(np.float32);s=cv2.GaussianBlur(np.minimum(m,170),(0,0),sm);k=cv2.resize(s[:,:787],None,fx=.25,fy=.25,interpolation=3);H,W_=k.shape;E=np.zeros_like(k)
    P=cv2.copyMakeBorder(k,10,10,12,12,cv2.BORDER_REFLECT);V=np.lib.stride_tricks.sliding_window_view(P,(21,25)).reshape(H,W_,-1);E=np.percentile(V,85,axis=2).astype(np.float32);E=cv2.resize(cv2.GaussianBlur(E,(0,0),4),(787,s.shape[0]),interpolation=3);return s,1-s[:,:787]/E
if __name__=="__main__":
    O={};W=[];z=1.75
    for f,y0 in((42618,440),(42624,340),(42640,500)):
        g=cv2.imread(f"f/{f}.png",0).astype(np.float32);s,d=dark(g);O[str(f)]=d.astype(np.float32);x0,x1,y1=285,785,y0+330
        c=cv2.createCLAHE(3,(8,8)).apply(np.clip(g*1.4,0,255).astype(np.uint8))[y0:y1,x0:x1];a=cv2.resize(cv2.cvtColor(c,8),None,fx=z,fy=z,interpolation=2);b=a.copy()
        for t,col in((.08,(255,200,80)),(.14,(80,200,255)),(.20,(80,80,255))):
            k=remove_small_objects(d>t,200);big=(cv2.resize(k[y0:y1,x0:x1].astype(np.float32),None,fx=z,fy=z,interpolation=1)>.5).astype(np.uint8);cs,_=cv2.findContours(big,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE);cv2.drawContours(b,cs,-1,col,2,16)
        for im,t in((a,"frame %d, single"%(f-42608)),(b,"outline: 8 / 14 / 20 % darker")):cv2.putText(im,t,(10,28),0,.75,(0,0,0),5,16);cv2.putText(im,t,(10,28),0,.75,(255,255,255),2,16)
        W.append(np.hstack([a,b]))
    # noise of a single frame against the next one while the lid stands still (9/10, 32/33)
    for p,q in((42617,42618),(42639,42640)):
        A,B=[dark(cv2.imread(f"f/{f}.png",0).astype(np.float32))[1][560:760,300:780] for f in(p,q)];print("frames",p-42608,q-42608,"same place, difference in darkness: typical %.1f %%"%(100*np.median(abs(A-B))*1.48),"| overlap of the 14 %% outline %.2f"%((A>.14)&(B>.14)).sum().__truediv__(((A>.14)|(B>.14)).sum()))
    np.savez_compressed("detect/outline_single.npz",**O);cv2.imwrite("nets/outline_single.png",np.vstack(W))
