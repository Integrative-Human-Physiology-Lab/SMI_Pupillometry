# slow video for Valentin: left plain, right the same frames with the numbered lashes as placed in each frame. frames without a line set are never invented
import pickle,numpy as np,cv2,subprocess,shutil,os,sys
D=pickle.load(open("detect/strand_all.pkl","rb"));OUT=D["OUT"];cl=pickle.load(open("detect/strand_em.pkl","rb"))["clip"];F=[int(f) for f in D["G0"]["F"]];L=len(D["C"])
S={f:(f"f/{f}.png",[np.asarray(x[t]) for x in cl["X"]]) for t,f in enumerate(F)}
for h,q in OUT.items():
    if q["corr"]>=.7:S[h]=(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",q["X"])
hs=np.array(sorted(S));e=np.r_[0,np.cumsum(np.diff(hs)>2)];runs=sorted([hs[e==k] for k in np.unique(e)],key=lambda r:-len(r))[:4];runs=sorted(runs,key=lambda r:r[0]);print("parts:",[(int(r[0]),int(r[-1]),len(r)) for r in runs])
r_=np.random.default_rng(3);pal=[tuple(int(v) for v in cv2.cvtColor(np.uint8([[[int(i*180/L*7)%180,190,255]]]),cv2.COLOR_HSV2BGR)[0,0]) for i in range(L)];cla=cv2.createCLAHE(3,(6,6));Z=1.7;W,H=560,400;fps=6;tmp="nets/lash_video_1229_raw.avi";vw=None;chk=[]
for n,r in enumerate(runs):
    P=np.concatenate([np.concatenate(S[h][1]) for h in r]);x0=int(max(P[:,0].min()-25,0));y0=int(max(P[:,1].min()-30,0));fr=[]
    for h in r:
        I=cla.apply(cv2.imread(S[h][0],0))[y0:y0+H,x0:x0+W];I=cv2.copyMakeBorder(I,0,H-I.shape[0],0,W-I.shape[1],cv2.BORDER_CONSTANT);a=cv2.cvtColor(cv2.resize(I,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
        for i,x in enumerate(S[h][1]):
            q=(np.asarray(x)-[x0,y0])*Z;cv2.polylines(b,[(q*8).round().astype(np.int32)],False,pal[i],1,cv2.LINE_AA,3);p=tuple(int(v) for v in q[len(q)//2]+[5,-3]);cv2.putText(b,str(i),p,0,.5,(0,0,0),3,cv2.LINE_AA);cv2.putText(b,str(i),p,0,.5,pal[i],1,cv2.LINE_AA)
        o=np.hstack([a,np.zeros((a.shape[0],6,3),np.uint8),b]);o=cv2.copyMakeBorder(o,30,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(o,"part %d of %d, frame %d   left: video   right: numbered lashes"%(n+1,len(runs),h),(8,21),0,.6,(255,255,255),1,cv2.LINE_AA);o=o[:o.shape[0]//2*2,:o.shape[1]//2*2];fr.append(o)
    chk.append(fr[len(fr)//2]);seq=(fr+fr[-2:0:-1])*(2 if len(fr)>20 else 4)
    for o in seq:
        if vw is None:vw=cv2.VideoWriter(tmp,cv2.VideoWriter_fourcc(*"MJPG"),fps,(o.shape[1],o.shape[0]))
        vw.write(o)
vw.release();cv2.imwrite("nets/lash_video_1229_check.png",np.vstack(chk[2:4]))
ff=shutil.which("ffmpeg")
if not ff:
    try:import imageio_ffmpeg;ff=imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:ff=None
if ff:print("ffmpeg",subprocess.run([ff,"-y","-loglevel","error","-i",tmp,"-c:v","libx264","-crf","16","-pix_fmt","yuv420p","nets/lash_video_1229.mp4"]).returncode)
else:print("no ffmpeg: avi only")
print([ (f,os.path.getsize("nets/"+f)) for f in os.listdir("nets") if f.startswith("lash_video_1229")])
