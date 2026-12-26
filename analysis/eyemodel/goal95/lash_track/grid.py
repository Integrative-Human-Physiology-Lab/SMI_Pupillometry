from com import *
import sys
c=int(sys.argv[1]);f=int(sys.argv[2]);x0,y0,w,h=map(int,sys.argv[3:7]);z=int(sys.argv[7]);V=raw(c);im=V[f-CL[c][0]][y0-CL[c][2]:,x0-X0:][:h,:w].astype(float);lo,hi=np.percentile(im,[1,97]);g=np.clip((im-lo)/(hi-lo)*255,0,255).astype(np.uint8);g=cv2.createCLAHE(2.,(4,4)).apply(g)
a=cv2.cvtColor(cv2.resize(g,(w*z,h*z),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
for x in range((x0//20+1)*20,x0+w,20):cv2.line(a,((x-x0)*z,0),((x-x0)*z,h*z),(120,120,0) if x%100 else (0,200,255),1);cv2.putText(a,str(x),((x-x0)*z+2,12),0,.42,(0,255,255),1)
for y in range((y0//20+1)*20,y0+h,20):cv2.line(a,(0,(y-y0)*z),(w*z,(y-y0)*z),(120,120,0) if y%100 else (0,200,255),1);cv2.putText(a,str(y),(2,(y-y0)*z-2),0,.42,(0,255,255),1)
cv2.imwrite(sys.argv[8],a)
