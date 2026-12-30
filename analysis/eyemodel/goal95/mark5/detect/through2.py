# which hair continues below K? Test on the average of frames 30-40 (and halves of it), hairs followed as far as they are seen. (a) extend hair, (b) one smooth curve through hair + piece: residual and bend at the join
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/through.py").read().split("def maps(n)")[0];exec(s);t=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/through.py").read();exec(t[t.index("def follow("):t.index("for n,H,tail in")])
z=np.load("detect/stack3040.npz");rw=np.minimum(z["raw"],190).astype(np.float32);g=np.log(rw+8);R=0
for sg in(2,3):
    b=cv2.GaussianBlur(g,(0,0),sg);xx=cv2.Sobel(b,5,2,0);yy=cv2.Sobel(b,5,0,2);xy=cv2.Sobel(b,5,1,1);R=np.maximum(R,sg*sg*((xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2)))
M={"curve net":z["ucs"].astype(np.float32)/255,"dark lines":np.clip(R/np.percentile(R,99.5),0,1).astype(np.float32),"lash net":z["lashnet"].astype(np.float32)/255}
H={"B":((573,660),(648,742)),"C":((590,637),(690,750)),"D":((613,613),(733,767)),"E":((656,627),(766,760))};tail=((742,788),(784,825))
arc=lambda q:np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]
for mk,m in M.items():
    T_,v=follow(m,*tail,w=5);print(mk,"piece support %.2f"%v.mean())
    for k,gd in H.items():
        q,v=follow(m,*gd,w=9);q=np.c_[[np.convolve(np.pad(q[:,i],5,"edge"),np.ones(11)/11,"valid") for i in(0,1)]].T[5:-5];o=[]
        for cut in(0,.15,.3):      # leave off the last part near the crossing, where K disturbs it
            p=q[:int(len(q)*(1-cut))];s_=arc(p);c=[np.polyfit(s_,p[:,i],2) for i in(0,1)];e=np.linspace(s_[-1],s_[-1]+190,300);X=np.c_[np.polyval(c[0],e),np.polyval(c[1],e)];o.append(np.hypot(*(T_[:,None]-X[None]).transpose(2,0,1)).min(1).mean())
        J=np.vstack([q[:int(len(q)*.85)],T_]);sj=arc(J);w=np.r_[np.full(int(len(q)*.85),1.),np.full(len(T_),2.)];rj=[]
        for i in(0,1):rj.append(np.polyval(np.polyfit(sj,J[:,i],3,w=w),sj)-J[:,i])
        res=np.hypot(*rj);d1=q[-1]-q[-15];d2_=T_[-1]-T_[0];gp=T_[0]-q[-1];an=lambda a:np.degrees(np.arctan2(a[1],a[0]));print("   %s support %.2f (last third %.2f) | extended misses by %s px | one curve: %.1f px | direction: hair %.0f, gap %.0f (%.0f px), piece %.0f deg"%(k,v.mean(),v[-len(v)//3:].mean(),np.round(o,0).tolist(),res.mean(),an(d1),an(gp),np.hypot(*gp),an(d2_)))
