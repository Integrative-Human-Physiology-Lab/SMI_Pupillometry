from export2 import *
import subprocess,shutil
x0,y0,w,h=330,260,456,520;s=2
cl=cv2.createCLAHE(2,(8,8));F={}
for f in range(42949,42974):
    im=np.clip(full_raw(2,f).astype(np.float32),0,195)/195*255;u=cl.apply(im.astype(np.uint8))[y0:y0+h,x0:x0+w]
    if u.shape!=(h,w):u=cv2.copyMakeBorder(u,0,h-u.shape[0],0,w-u.shape[1],cv2.BORDER_CONSTANT)
    F[f]=cv2.cvtColor(cv2.resize(u,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
src=open("edge2.py").read();ns={}
i=src.index("P=np.array");j=src.index("from scipy");exec(src[i:j],dict(np=np),ns)
from scipy.interpolate import make_interp_spline as sp
def pq(z):
    z=z.copy()
    for L,c,t in((ns["P"],(60,216,255),"P"),(ns["Q"],(255,230,120),"Q")):
        k=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))];g=sp(k,L,k=2)
        for d in np.arange(0,k[-1],9):cv2.circle(z,tuple(int(v) for v in (g(d)-[x0,y0])*s),4,c,-1,16)
        a=tuple(int(v) for v in (L[-1]-[x0,y0])*s+np.array([40,0]));cv2.circle(z,a,24,(20,20,20),-1,16);cv2.circle(z,a,24,c,3,16);cv2.putText(z,t,(a[0]-11,a[1]+12),0,1.1,c,3,16)
    return z
def bar(z,t):
    b=np.full((60,z.shape[1],3),24,np.uint8);cv2.putText(b,t,(16,40),0,.95,(255,255,255),2,16);return np.vstack([b,z])
up=list(range(42950,42967));seq=[]
for f in up:seq+=[bar(F[f],"Lid going up")]*9
seq+=[bar(F[42966],"Lid high")]*25+[bar(pq(F[42966]),"Lashes grow from P, Q or neither?")]*110
for f in up[::-1]:seq+=[bar(F[f],"Lid going down (backwards)")]*9
seq+=[bar(F[42950],"Lid low")]*15
H,W=seq[0].shape[:2]
p=subprocess.Popen([shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","25","-i","-","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart","pq_video.mp4"],stdin=subprocess.PIPE)
for q in seq:p.stdin.write(q.tobytes())
p.stdin.close();print(p.wait(),len(seq)/25,"s",W,H,os.path.getsize("pq_video.mp4"))
cv2.imwrite("pq_check.png",cv2.resize(np.vstack([np.hstack([bar(F[f],str(f)) for f in g]) for g in((42950,42954,42957),(42959,42961,42966))]),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA));cv2.imwrite("pq_check2.png",bar(pq(F[42966]),"x"))
