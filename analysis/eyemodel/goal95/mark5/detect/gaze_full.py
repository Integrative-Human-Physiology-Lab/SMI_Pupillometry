# full pictures of a few frames per clip with the iris border predicted from the pupil centre (ball centre + 9.9 mm pupil depth), and the pupil centre itself
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import cv2,numpy as np,os,fan_eye as E,gaze
W={42615:1,42640:1,42960:2,43005:2,42703:4,42712:4,42720:4,42730:4};c=cv2.VideoCapture("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4");i=0;os.makedirs("gaze_full",exist_ok=True)
while i<=max(W) and not os.path.exists("gaze_full/42730.png"):
    if not c.grab():break
    if i in W:cv2.imwrite(f"gaze_full/{i}.png",cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2GRAY))
    i+=1
im=[]
for f,k in W.items():
    I=cv2.imread(f"gaze_full/{f}.png",0);a=cv2.imread(f"f/{f}.png",0)
    if f==42615:print("full",I.shape,"crop offset check",abs(I[:a.shape[0],900:900+787].astype(int)-a[:,:787]).mean())
    E.BALL[:]=np.array(E.G["T"][k])+[-2.78,0,0];v=cv2.cvtColor(np.clip(I*1.5,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR);ax=gaze.axis(f) if gaze.axis(f) is not None else np.array([0,0,-1.]);u=np.cross(ax,[0,1,0]);u/=np.linalg.norm(u);w=np.cross(ax,u);t=np.linspace(0,6.3,160)[:,None];q=E.cam(10.48*ax+5.85*(np.cos(t)*u+np.sin(t)*w))+[900,0];cv2.polylines(v,[np.round(q).astype(np.int32)],False,(0,0,255),4,16);p=gaze.ZP[f];cv2.circle(v,(int(p[0]),int(p[1])),9,(0,255,255),-1);cv2.putText(v,f"clip {k+1}  {f}  {np.degrees(np.arcsin(ax[0])):.0f}/{np.degrees(np.arcsin(ax[1])):.0f} deg",(30,60),0,1.8,(255,255,255),4,16);im.append(cv2.resize(v,(480,int(480*I.shape[0]/I.shape[1])),interpolation=cv2.INTER_AREA))
cv2.imwrite("nets/gaze_full.png",np.vstack([np.hstack(im[a:a+4]) if len(im[a:a+4])==4 else np.hstack(im[a:]+[np.zeros_like(im[0])]*(4-len(im[a:]))) for a in range(0,len(im),4)]))
