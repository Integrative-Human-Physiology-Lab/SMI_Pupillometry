import sys,os,glob,time,numpy as np,cv2;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import views,frames,codec,rule
D="../centreline/mark5/";a=cv2.imread(D+"f/50040.png",0);bad=[]
for k in views.NAMES:
    v=views.view(k,a,(200,900,60,780));p=cv2.imread(D+f"v/{k}/50040.png",-1) if k!="raw" else a
    if p is not None and (v.shape!=p.shape or np.abs(v.astype(int)-p).max()>1):bad.append(k)
print("views: %d, different from the page: %s"%(len(views.NAMES),bad))
r=np.random.default_rng(0);y=r.random(4000)<.5;g=r.integers(0,20,4000);A=r.normal(100,20,(4000,6));A[:,2]+=y*30;print("rule: planted difference %.2f (expected about .85), none %.2f"%(rule.score(A,y,g),rule.score(A[:,:2],y,g)))
R=sorted(q for q in glob.glob("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/*/*.mp4") if "BN_070622" not in q);seen=set()
for q in R:
    s=os.path.basename(os.path.dirname(q))
    if s in seen or len(seen)>=4:continue
    seen.add(s);t=time.time()
    try:
        o=codec.decode(q,"t_test",60);n,d=codec.check("t_test");print("codec, other recording %d: %d frames, different pixels %d, step size %d-%d, blocks with nothing stored %.2f"%(len(seen),n,d,o["qp"].min(),o["qp"].max(),(o["lev"][1:]==0).all(-1).mean()))
        V=frames.Video(q);e=[np.abs(V.get(i).astype(float)-o["rec"][i][:1080]*1.0).mean() for i in(5,40)];c=[np.corrcoef(V.get(i).ravel(),o["rec"][i][:1080].ravel())[0,1] for i in(5,40)];w=[np.corrcoef(V.get(5).ravel(),o["rec"][j][:1080].ravel())[0,1] for j in(4,6)];print("   frames by number: r %.5f %.5f (neighbours %.5f %.5f)"%(*c,*w));print("   views run on it:",all(views.view(k,V.get(40)).shape[:2]==(1080,1920) for k in views.NAMES))
    except Exception as ex:print("codec, other recording %d: FAILED"%len(seen),type(ex).__name__,str(ex)[:160])
