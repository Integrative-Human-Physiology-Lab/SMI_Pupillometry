# known lashes -> H.264 as the recorder does it (Baseline, CAVLC, 4x4, one reference, full frame every 60, fixed QP) -> how far does the measured centre move? artificial pictures only
import numpy as np,subprocess,cv2
from scipy.ndimage import gaussian_filter as G,map_coordinates as mc
S=384;T=60;r=np.random.default_rng(3);yy,xx=np.mgrid[:S,:S].astype(float);tex=G(r.normal(size=(S+80,S+80)),6);tex/=tex.std()
DK=(4,8,16,32);W=(1.0,1.8);L=[]
for i in range(16):L.append((24+i*22.,DK[i%4],W[(i//4)%2],.18+.12*np.sin(i*1.7)))   # x at the top, darkness (grey levels), half width, slope
mv=np.cumsum(r.normal(0,.7,(T,2)),0);mv-=mv.mean(0)
def path(l,t):y=np.arange(40,S-40,1.);return y,l[0]+l[3]*(y-S/2)*.35+10*((y-S/2)/S)**2+mv[t,0]
def make(noise):
    V=[]
    for t in range(T):
        bg=95+7*mc(tex,[yy+40-.4*mv[t,1],xx+40-.4*mv[t,0]],order=1);I=bg.copy()
        for l in L:cx=l[0]+l[3]*(yy-S/2)*.35+10*((yy-S/2)/S)**2+mv[t,0];I-=l[1]*np.exp(-.5*((xx-cx)/l[2])**2)
        V.append(np.clip(I+r.normal(0,noise,I.shape),0,255).round().astype(np.uint8))
    return np.array(V)
def enc(V,qp):
    p=subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","gray","-s",f"{S}x{S}","-r","30","-i","-","-c:v","libx264","-profile:v","baseline","-pix_fmt","yuv420p","-preset","veryfast","-x264-params",f"qp={qp}:ipratio=1:keyint=60:min-keyint=60:scenecut=0:ref=1:cabac=0:8x8dct=0:bframes=0:aq-mode=0:mbtree=0:psy=0:no-fast-pskip=1:no-dct-decimate=1:deadzone-inter=6:deadzone-intra=6:trellis=0","-f","h264","-"],input=V.tobytes(),capture_output=True);b=p.stdout
    if not b:print(p.stderr.decode()[-300:])
    o=subprocess.run(["ffmpeg","-v","error","-f","h264","-i","-","-f","rawvideo","-pix_fmt","gray","-"],input=b,capture_output=True).stdout;return np.frombuffer(o,np.uint8).reshape(-1,S,S),len(b)/len(V)
def err(V):   # centre from the matched profile, 9-row pieces, search +-3 px round the truth; signed error per piece
    E=np.zeros((len(L),T,33));o=np.arange(-7,7.01,.25);sh=np.arange(-3,3.01,.1)
    for i,l in enumerate(L):
        K=np.array([np.exp(-.5*((o-s)/l[2])**2) for s in sh]);K-=K.mean(1,keepdims=True);K/=np.linalg.norm(K,axis=1)[:,None]
        for t in range(T):
            y,x=path(l,t);P=mc(V[t].astype(float),[np.repeat(y[:,None],len(o),1),x[:,None]+o],order=1);P=P[:297].reshape(33,9,-1).mean(1);P=-(P-P.mean(1,keepdims=True));C=P@K.T;j=C.argmax(1).clip(1,len(sh)-2);a,b,c=C[range(33),j-1],C[range(33),j],C[range(33),j+1];E[i,t]=sh[j]+np.clip(.05*(a-c)/np.minimum(a-2*b+c,-1e-9),-.05,.05)
    return E
for noise in(3.,6.):
    V=make(noise);R={"not compressed":err(V)}
    for qp in(23,26,29):
        v,by=enc(V,qp);R["QP %d (%.3f bit/px)"%(qp,by*8/S/S)]=err(v)
    print("\nnoise %.1f grey | mean distance of the centre from the truth, px, 9-row pieces, lash darkness %s grey (thin 1.0 | wide 1.8)"%(noise,DK))
    for n,E in R.items():
        f=lambda q:" ".join("%.2f"%np.mean([q[i] for i in range(16) if L[i][1]==d and L[i][2]==w]) for w in W for d in DK);a=np.abs(E).mean((1,2));m=np.abs(E[:,:30].mean(1)).mean(1);whole=np.abs(E.mean(2)).mean(1);print("%-24s one frame: %s | piece over 30 frames: %s | whole lash, one frame: %s"%(n,f(a),f(m),f(whole)))
