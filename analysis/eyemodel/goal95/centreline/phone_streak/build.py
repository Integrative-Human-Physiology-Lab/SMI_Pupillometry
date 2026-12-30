import json,cv2,numpy as np,subprocess
from scipy.ndimage import median_filter,gaussian_filter1d
V=np.load("../phone_cross/vid/clip.npy",mmap_mode="r");R=np.load("../phone_cross/vid/track.npy");A=48095;F0,F1=48516,48736;n0,n1=F0-A,F1-A
TX=np.array([150,340,530,720,910,1100,1290]);X=np.zeros((n1-n0,7,2))
for j in range(7):
    r=R[n0:n1,j];ok=r[:,2]>.6;t=np.arange(len(r))
    for k in(0,1):X[:,j,k]=gaussian_filter1d(median_filter(np.interp(t,t[ok],r[ok,k]),5),.8)
x0,y0,W,H=1030,150,440,330;d=np.stack([[np.interp(1010,TX,X[t,:,c]) for c in(0,1)] for t in range(len(X))]);f=1056/W
cl=cv2.createCLAHE(3.0,(5,4))
def fr(n,dx,dy):
    im=np.minimum(np.array(V[n]).astype(np.float32),190);im=cv2.warpAffine(im,np.float32([[f,0,-(x0+dx)*f],[0,f,-(y0+dy)*f]]),(1056,792),flags=cv2.INTER_CUBIC);im=np.clip((im-15)/(175)*255,0,255);return im
def enc(S,p):
    S=[cl.apply(s.astype(np.uint8)) for s in S];q=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","gray","-s","1056x792","-r","30","-i","-","-c:v","libx264","-preset","slow","-crf","24","-g","30","-pix_fmt","yuv420p","-movflags","+faststart",p],stdin=subprocess.PIPE);q.stdin.write(np.array(S).tobytes());q.stdin.close();q.wait();return S
s=np.array([fr(n0+t,*d[t]) for t in range(len(X))]);g=s.copy();g[2:-2]=(s[:-4]+2*s[1:-3]+3*s[2:-2]+2*s[3:-1]+s[4:])/9
S=enc(g,"site/s.mp4");Fx=enc([fr(n0+t,0,0) for t in range(len(X))],"site/f.mp4");k=48686-F0;cv2.imwrite("site/p.jpg",S[k],[1,90])
J=json.load(open("../../physics/streaks_f531.json"));L={n:[[round((p[0]+.5-x0)*f,1),round((p[1]+.5-y0)*f,1)] for p in J["streaks"][n]["points"][::2]] for n in "CDBA"}
h=open("page.html",encoding="utf8").read().replace("/*L*/{}",json.dumps(L)).replace("/*O*/[]",json.dumps([[round(float(u)*f,1) for u in q] for q in d])).replace("/*G*/0",json.dumps([x0,y0,f]))
open("site/index.html","w",encoding="utf8").write(h)
cv2.imwrite("vs.png",np.vstack([np.hstack([cv2.resize(Q[t],(528,396)) for t in(8,80,k)]) for Q in(S,Fx)]))
