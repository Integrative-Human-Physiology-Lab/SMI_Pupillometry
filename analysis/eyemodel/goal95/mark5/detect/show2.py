from show import *;from skimage.morphology import remove_small_objects as rso
def maps(f):
    F,X,p,eye,g=run(f);q=prob(X,M["nodir"]);B=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s);pup=cv2.dilate((p[2]>.5).astype(np.uint8),np.ones((15,15)))>0;lash=B(p[3],2);y,x=np.mgrid[:1080,:960]
    c=B(q[1],2)*(lash>.35)*~pup;w=B(F["wide"],2);s=B(q[2],3)*np.clip((w-.018)/.02,0,1)*eye*~pup*(B(q[1],3)<.55);lo=np.zeros_like(eye)
    top=np.where(eye.any(0),eye.argmax(0),1080);s[y<top[None]+8]=0;g2=cv2.dilate(g.astype(np.uint8),np.ones((9,9)))>0;s[g2]=0;c[g2]=0;s[:,W-12:]=0;c[:,W-6:]=0
    e8=eye.copy();bot=1080-np.where(eye.any(0),eye[::-1].argmax(0),1080);s[y>bot[None]-45]=0        # lower lid line
    ir=(p[1]>.5)|(p[2]>.5);ir=cv2.morphologyEx(ir.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((61,61)));ed=cv2.morphologyEx(ir,cv2.MORPH_GRADIENT,np.ones((37,37),np.uint8))>0
    if (p[2]>.5).sum()>8000:s[ed]=0                                                                 # iris edge, only where the pupil is in view and the iris outline can be trusted
    S=rso(s>.3,250);C=rso(c>.4,150);return s*S,c*C,F
def over(f):
    s,c,F=maps(f);a=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(np.minimum(im(f),190)),8).astype(np.float32)
    for m,k in((c,(60,230,60)),(s,(255,130,20))):w=np.clip(m*1.3,0,1)[...,None]*.6;a=a*(1-w)+np.array(k)*w
    return a.astype(np.uint8)
if __name__=="__main__":
    v=[]
    for f in map(int,sys.argv[2:]):o=over(f)[300:900,60:790];cv2.putText(o,str(f),(8,26),0,.9,(80,255,255),2);v.append(cv2.resize(o,None,fx=.85,fy=.85))
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(v[i:i+3]) for i in range(0,len(v),3)]))
