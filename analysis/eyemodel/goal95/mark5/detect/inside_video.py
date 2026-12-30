# new lash pieces inside single openings that also pass the change test; slow video, left plain, right grey = the 42, colour = new, numbered per opening
import sys;sys.argv=["x"]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/change_own.py").read();a=s.index("    sets={");s=s[:a]+'''    keep=[]
    for p in new:
        q=sc(p,0)
        if q is not None and q[0]>0 and q[1]>0:keep.append(p)
    # chain pieces that continue each other
    ch=[k.copy() for k in keep];go=True
    while go:
        go=False
        for i in range(len(ch)):
            for j in range(len(ch)):
                if i==j or go:continue
                for v in(ch[j],ch[j][::-1]):
                    u=ch[i][-1]-ch[i][-8];w=v[7]-v[0];gap=v[4]-ch[i][-1]
                    if np.hypot(*(v[0]-ch[i][-1]))<14 and u@w/np.hypot(*u)/np.hypot(*w)>.93 and gap@u>0:
                        m_=np.vstack([ch[i],v[2:]]);m_=np.array([m_[max(0,k-4):k+5].mean(0) for k in range(len(m_))]);ch=[c for k,c in enumerate(ch) if k not in(i,j)]+[rs(m_)];go=True;break
    ch=sorted(ch,key=lambda c:c[:,0].mean());ALLK[e]=ch;print("opening",e,"new",len(new),"pass",len(keep),"-> lines",len(ch),[int(1.5*len(c)) for c in ch],flush=True);DAT[e]=(F,I,A)
'''
s=s.replace("rng=np.random","ALLK={};DAT={};rng=np.random",1);exec(s)
import subprocess,colorsys
Z=2.6;fr=[]
CO=lambda i:tuple(int(255*v) for v in colorsys.hsv_to_rgb((i*.381)%1,.75,1.))
for e,(F,I,A) in DAT.items():
    P=np.concatenate([np.c_[C,np.ones(len(C))]@A[h] for h in F]);x0,y0=np.maximum(P.min(0)-15,0).astype(int);x1,y1=np.minimum(P.max(0)+15,[787,1080]).astype(int)
    for rep in range(2):
        for h in F:
            a_=cv2.resize(np.clip(I[h][y0:y1,x0:x1]*1.6,0,255).astype(np.uint8),None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC);a_=cv2.cvtColor(a_,cv2.COLOR_GRAY2BGR);b=a_.copy();d=lambda c:(((np.c_[c,np.ones(len(c))]@A[h]-[x0,y0])*Z)*8).round().astype(np.int32)
            for c in al:cv2.polylines(b,[d(c)],False,(140,140,140),1,cv2.LINE_AA,3)
            for i,c in enumerate(ALLK[e]):
                q=d(c);cv2.polylines(b,[q],False,CO(i),1,cv2.LINE_AA,3);t=tuple(int(v) for v in q[len(q)//2]//8+np.array([5,0]));cv2.putText(b,str(i),t,0,.5,(0,0,0),3,cv2.LINE_AA);cv2.putText(b,str(i),t,0,.5,CO(i),1,cv2.LINE_AA)
            o_=np.hstack([a_,np.zeros((a_.shape[0],8,3),np.uint8),b]);o_=cv2.copyMakeBorder(o_,34,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(o_,"opening %s, frame %d | left: video | right: grey = your 42, colour = NEW"%("ABCD"[list(DAT).index(e)].lower(),h),(8,24),0,.62,(255,255,255),1,cv2.LINE_AA);fr.append(o_)
H=max(f.shape[0] for f in fr);W=max(f.shape[1] for f in fr);H+=H%2;W+=W%2
p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","3","-i","-","-c:v","libx264","-crf","15","-pix_fmt","yuv420p","-r","30","nets/lash_video_inside_1229.mp4"],stdin=subprocess.PIPE)
for f in fr:p.stdin.write(cv2.copyMakeBorder(f,0,H-f.shape[0],0,W-f.shape[1],cv2.BORDER_CONSTANT).tobytes())
p.stdin.close();p.wait();cv2.imwrite("nets/_i1.png",fr[8]);cv2.imwrite("nets/_i2.png",fr[-5]);pickle.dump(ALLK,open("detect/inside_keep.pkl","wb"));print("video %d s"%(len(fr)/3),W,H)
