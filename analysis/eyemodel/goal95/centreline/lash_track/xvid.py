import numpy as np,cv2,subprocess,shutil,os
z=np.load("_x56275.npy");cl=cv2.createCLAHE(2,(8,8));x0,y0,w,h=1300,350,370,350;s=2.8
def im(f):
    u=np.clip(z[f-56275].astype(np.float32),0,195)/195*255;u=cl.apply(u.astype(np.uint8))[y0:y0+h,x0:x0+w]
    return cv2.cvtColor(cv2.resize(u,(1036,980),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
def lab(q,t,at,to,c):
    q=q.copy();a,b=[tuple(int((v-o)*s) for v,o in zip(p,(x0,y0))) for p in(at,to)];cv2.line(q,a,b,c,2,16);cv2.circle(q,b,6,c,-1,16);cv2.circle(q,a,27,(20,20,20),-1,16);cv2.circle(q,a,27,c,3,16);m=cv2.getTextSize(t,0,1.2,3)[0];cv2.putText(q,t,(a[0]-m[0]//2,a[1]+m[1]//2),0,1.2,c,3,16);return q
def bar(q,t):
    b=np.full((60,q.shape[1],3),24,np.uint8);cv2.putText(b,t,(16,41),0,1,(255,255,255),2,16);return np.vstack([b,q])
Y=(60,216,255);C=(255,230,120)
A=lab(im(56292),"X",(1560,450),(1491,516),Y);B=im(56295)
for t,at,to in(("1",(1370,520),(1420,452)),("2",(1450,560),(1456,446)),("3",(1560,560),(1511,476)),("4",(1620,440),(1573,471))):B=lab(B,t,at,to,C)
seq=[bar(A,"Lid low: this is lash X")]*75
P=list(range(56292,56296))
for _ in range(2):
    for f in P:seq+=[bar(im(f),"Lid going up: follow X")]*24
    if _==0:
        for f in P[::-1]:seq+=[bar(im(f),"Lid going down (backwards)")]*24
seq+=[bar(B,"Lid high: which one is X?")]*125
H,W=seq[0].shape[:2]
p=subprocess.Popen([shutil.which("ffmpeg"),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","25","-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart","lashX_video.mp4"],stdin=subprocess.PIPE)
for q in seq:p.stdin.write(q.tobytes())
p.stdin.close();print(p.wait(),len(seq)/25,"s",W,H,os.path.getsize("lashX_video.mp4"));cv2.imwrite("x1.png",np.hstack([seq[0],seq[-1]]))
