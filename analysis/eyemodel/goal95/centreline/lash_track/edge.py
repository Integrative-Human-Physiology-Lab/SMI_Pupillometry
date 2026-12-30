from export2 import *
def st(c,fr,ref):
    A=[];r=full_raw(c,ref).astype(np.float32)
    for f in fr:
        im=full_raw(c,f).astype(np.float32);W_=np.eye(2,3,dtype=np.float32)
        try:_,W_=cv2.findTransformECC(cv2.GaussianBlur(r,(0,0),2)[300:900,100:860],cv2.GaussianBlur(im,(0,0),2)[300:900,100:860],W_,cv2.MOTION_TRANSLATION,(3,60,1e-4));A.append(cv2.warpAffine(im,W_,(im.shape[1],im.shape[0]),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP))
        except cv2.error:pass
    print(ref,len(A));return np.median(A,0)
for c,fr,ref in((2,range(42963,42970),42966),(1,range(42621,42625),42622)):
    m=st(c,fr,ref);np.save(f"_edge{ref}.npy",m);u=np.clip(m,0,200)/200*255;u=cv2.createCLAHE(2,(8,8)).apply(u.astype(np.uint8));z=cv2.resize(u[250:1000,60:900],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC);z=cv2.cvtColor(z,cv2.COLOR_GRAY2BGR)
    for t in range(100,900,100):cv2.putText(z,str(t),(int((t-60)*1.6),18),0,.6,(0,255,255),2)
    for t in range(300,1000,100):cv2.putText(z,str(t),(0,int((t-250)*1.6)),0,.6,(0,255,255),2)
    cv2.imwrite(f"edge{ref}.png",z)
