# slow video for Valentin (K8): left plain, right the same frames. blue = lashes they confirmed (part of the 42), yellow = new lines, dashed orange = may be one lash or two; coloured areas = holes that kept their shape in that opening
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/one_two2.py").read();exec(s.split('\nif __name__=="__main__":')[0])
import subprocess,shutil
R=pickle.load(open("detect/five_tricks.pkl","rb"));D=pickle.load(open("detect/one_two2.pkl","rb"));F_=R["grown"];zz={(p[0],p[1]):(p[2],q[0]) for p,q in zip(D["Pr"],D["c"])};pz=lambda i,j:zz.get((i,j),zz.get((j,i)));keep=[];amb=set()
for i in sorted(range(len(F_)),key=lambda i:-len(F_[i])):
    hit=[j for j in keep if pz(i,j) and pz(i,j)[1]<=5.3 and pz(i,j)[0]<5]
    if hit:
        amb|={j for j in hit if pz(i,j)[1]>1.2 and pz(i,j)[0]>=3};continue
    keep.append(i)
A=cKDTree(np.concatenate([rs(a,1.) for a in al]));known={i:(A.query(F_[i])[0]<3.5).mean()>.5 for i in keep};keep.sort(key=lambda i:F_[i][:,0].mean());nm={i:"R%d"%k for k,i in enumerate(keep)};print("clean list: %d lines, known %d, new %d, marked one-or-two %d"%(len(keep),sum(known.values()),len(keep)-sum(known.values()),len(amb&set(keep))),{nm[i]:3*len(F_[i]) for i in keep if not known[i]})
HR=pickle.load(open("detect/holes_track.pkl","rb"));lo=HR["lo"];AF=affs();Lg=[55625,62020,62192,62231];KW=np.exp(-.5*(np.arange(-5,5.01,.25)/1.6)**2);KW-=KW.mean()
def shifts(K):   # small sideways move of each line for this opening, from the averaged picture
    o={}
    for i in keep:
        x=F_[i];t=np.gradient(x,axis=0);t/=np.hypot(*t.T)[:,None];n=np.c_[-t[:,1],t[:,0]];P=(x[:,None]+QF[None,:,None]*n[:,None]).reshape(-1,2);v=[]
        for f in K:I,c=PIC[f];a=np.c_[P,np.ones(len(P))]@c;v.append(mc(I,[a[:,1],a[:,0]],order=1,mode="nearest").reshape(len(x),-1))
        q=np.mean(v,0).mean(0);q=-np.convolve(q-np.polyval(np.polyfit(QF,q,2),QF),KW,"same");g=np.abs(QF)<=2.5;o[i]=x+n*QF[g][(q[g]-.02*np.abs(QF[g])*np.abs(q).max()).argmax()]
    return o
PIC={};Z=2;W,H=430,330;fps=5;tmp="nets/lash_video6_raw.avi";vw=None;pal=[(90,200,90),(200,90,200),(90,160,255),(220,200,70),(120,120,255),(200,140,90)];cla=cv2.createCLAHE(2.2,(6,6));chk=[]
allp=np.concatenate([F_[i] for i in keep])
for n_,e0 in enumerate(Lg):
    fr=[int(f) for f in HG if ep[np.nonzero(HG==e0)[0][0]]==ep[np.nonzero(HG==f)[0][0]] and int(f) in AF]
    for f in fr:PIC[f]=(cv2.imread(("fresh2/" if f>=56000 else "fresh/")+f"{f}.png",0).astype(np.float32),AF[f])
    S_=shifts(fr);P=np.concatenate([np.c_[allp,np.ones(len(allp))]@AF[f] for f in fr]);x0=int(max(np.quantile(P[:,0],.0)-12,0));y0=int(max(P[:,1].min()-12,0));W1=int(min(P[:,0].max()+12,787))-x0;H1=int(P[:,1].max()+12)-y0;W=max(W,W1);H=max(H,H1)
    PIC["o%d"%n_]=(fr,S_,x0,y0)
W+=W%2;H+=H%2
for n_,e0 in enumerate(Lg):
    fr,S_,x0,y0=PIC["o%d"%n_];hk=[k for k in HR["res"] if int(k)==e0 or int(HG[np.nonzero(ep==k)[0][0]] if k in ep else -1)==e0];hol=HR["res"][hk[0]] if hk else []
    for rep in range(2):
        for f in fr:
            I=cla.apply(PIC[f][0].astype(np.uint8))[y0:y0+H,x0:x0+W];I=cv2.copyMakeBorder(I,0,H-I.shape[0],0,W-I.shape[1],cv2.BORDER_CONSTANT);a=cv2.cvtColor(cv2.resize(I,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy();T=lambda p:(np.c_[p,np.ones(len(p))]@AF[f]-[x0,y0])*Z
            ov=b.copy()
            for k,h in enumerate(hol):
                x,y,M=h[1][:3];cs,_=cv2.findContours(M.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                for c in cs:cv2.fillPoly(ov,[T(c[:,0]+[x,y]+lo).round().astype(np.int32)],pal[k%6])
            b=cv2.addWeighted(ov,.38,b,.62,0)
            for i in keep:
                q=T(S_[i]);c=(255,190,90) if known[i] else (60,235,255);c=(40,140,255) if i in amb else c
                for j in range(len(q)-1):
                    if i in amb and j%3==2:continue
                    cv2.line(b,tuple((q[j]*8).round().astype(int).tolist()),tuple((q[j+1]*8).round().astype(int).tolist()),c,1,cv2.LINE_AA,3)
                m=q[int(len(q)*(.25+.5*(keep.index(i)%3)/2))].round().astype(int);cv2.putText(b,nm[i],tuple((m+[3,0]).tolist()),0,.42,(0,0,0),3,cv2.LINE_AA);cv2.putText(b,nm[i],tuple((m+[3,0]).tolist()),0,.42,c,1,cv2.LINE_AA)
            o=np.hstack([a,b]);o=cv2.copyMakeBorder(o,54,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(o,"part %d of 4, frame %d, time %d of 2, %d frames per second"%(n_+1,f,rep+1,fps),(10,21),0,.6,(255,255,255),1,cv2.LINE_AA)
            for t,x,c in(("blue: confirmed by you",10,(255,190,90)),("yellow: new",260,(60,235,255)),("orange dashes: one lash or two?",400,(40,140,255)),("coloured areas: holes that kept their shape",730,(200,200,200))):cv2.putText(o,t,(x,45),0,.52,c,1,cv2.LINE_AA)
            if vw is None:vw=cv2.VideoWriter(tmp,cv2.VideoWriter_fourcc(*"MJPG"),fps,(o.shape[1],o.shape[0]))
            vw.write(o)
            if rep==0 and f==fr[len(fr)//2]:chk.append(o)
vw.release();subprocess.run(["ffmpeg","-v","error","-y","-i",tmp,"-c:v","libx264","-crf","14","-pix_fmt","yuv420p","nets/lash_video_R_1229.mp4"]);os.remove(tmp);cv2.imwrite("nets/lash_video6_check.png",np.vstack(chk[:2]));cv2.imwrite("nets/lash_video6_check2.png",np.vstack(chk[2:]));pickle.dump(dict(keep=keep,nm=nm,known=known,amb=amb,L=[F_[i] for i in keep]),open("detect/clean_list.pkl","wb"));print("holes per part",[len(HR["res"].get(k,[])) for k in HR["res"]],o.shape)
