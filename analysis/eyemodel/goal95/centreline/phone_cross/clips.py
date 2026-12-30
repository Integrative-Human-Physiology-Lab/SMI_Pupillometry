import json,cv2,numpy as np,subprocess
from scipy.ndimage import median_filter,gaussian_filter1d
V=np.load("vid/clip.npy",mmap_mode="r");A=48095;R=np.load("vid/track.npy");S={s["id"]:s for s in json.load(open("../crossings_T.json"))["sites"]};K=json.load(open("key.json"))
I=np.nan_to_num(np.load("../stack_T.npz")["mean"]).astype(np.float32);TX=np.array([150,340,530,720,910,1100,1290]);F0,F1=48516,48736;n0,n1=F0-A,F1-A
X=np.zeros((n1-n0,7,2))
for j in range(7):
    r=R[n0:n1,j];ok=r[:,2]>.6;t=np.arange(len(r))
    for k in(0,1):X[:,j,k]=gaussian_filter1d(median_filter(np.interp(t,t[ok],r[ok,k]),5),.8)
    print(TX[j],"ok",ok.mean().round(2),"dy",X[::20,j,1].round().astype(int).tolist(),"dx",X[::40,j,0].round().astype(int).tolist())
off={}
def enc(fr,p):
    q=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","gray","-s","800x600","-r","30","-i","-","-c:v","libx264","-preset","slow","-crf","29","-g","30","-pix_fmt","yuv420p","-movflags","+faststart",p],stdin=subprocess.PIPE);q.stdin.write(np.array(fr,np.uint8).tobytes());q.stdin.close();q.wait()
sh=[]
for z,k in enumerate(K):
    C=S[k["site"]]["candidates"];P=np.vstack([np.array(l) for c in C for l in c["polylines"]]);lo,hi=P.min(0),P.max(0);m=(lo+hi)/2
    W=int(np.ceil(max(96,(hi-lo)[0]+36,((hi-lo)[1]+36)*4/3)));W=int(W*2.6);W+=W%4 and 4-W%4;H=W*3//4;x0,y0=np.round(m-[W/2,H/2]).astype(int)
    P2=cv2.copyMakeBorder(I,150,150,150,150,cv2.BORDER_CONSTANT,value=0);g=P2[y0+150:y0+150+H,x0+150:x0+150+W];v=g[g>0];a,b=np.percentile(v,[.5,95])
    d=np.stack([[np.interp(m[0],TX,X[t,:,c]) for c in(0,1)] for t in range(len(X))]);off[k["id"]]=[[round(float(u)*720/W) for u in q] for q in d];f=800/W;st,fx=[],[]
    for t in range(len(X)):
        im=np.array(V[n0+t]);out=lambda dx,dy:np.clip((cv2.warpAffine(im,np.float32([[f,0,-(x0+235+dx)*f],[0,f,-(y0+dy)*f]]),(800,600),flags=cv2.INTER_CUBIC,borderValue=0).astype(np.float32)-a)/(b-a)*235,0,255)
        st.append(out(*d[t]));fx.append(out(0,0))
    s=np.array(st);s[1:-1]=.25*s[:-2]+.5*s[1:-1]+.25*s[2:];st=list(s)
    enc(st,f"site/v/{k['id']}s.mp4");enc(fx,f"site/v/{k['id']}f.mp4")
    if z<8: sh.append(np.hstack([cv2.resize(st[t].astype(np.uint8),(240,180)) for t in(5,60,120,170,215)]+[cv2.resize(fx[t].astype(np.uint8),(240,180)) for t in(5,60,215)]))
json.dump(dict(off=off,f531=48686-F0,n=len(X)),open("motion.json","w"));cv2.imwrite("vsheet.png",np.vstack(sh))
