import cv2,numpy as np,sys
cl=cv2.createCLAHE(3.,(8,8));R=[]
for f in map(int,sys.argv[2:]):
    a=cl.apply(np.minimum(cv2.imread(f"f/{f}.png",0),190))[380:760,100:760];b=cv2.imread(f"v/irisnet/{f}.png")[380:760,100:760];r=np.hstack([cv2.cvtColor(a,8),b]);cv2.putText(r,str(f),(8,24),0,.7,(80,255,255),2);R.append(r)
cv2.imwrite(sys.argv[1],np.vstack(R))
