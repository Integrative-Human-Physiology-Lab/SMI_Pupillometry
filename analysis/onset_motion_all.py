import sys, glob, os, cv2, adi, numpy as np
AN=sys.argv[1]; BATCH=AN+"/batch"; RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
src=open(AN+"/batch_all.py",encoding="utf-8").read().split("allrows=[]")[0]
ns={}; exec(src,ns)
det=ns['det']; contour=ns['contour']; valid=ns['valid']; SCALE=ns['SCALE']; NANG=ns['NANG']; LABELS=ns['LABELS']
MOVE_THRESH=3.0  # px/frame of iris flow = "eye moving"
def detect(gray):
    sm=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(sm); el=r.get('ellipse',{}); conf=r.get('confidence',0)
    if conf<0.7: return None
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']
    return cx,cy,ax,ang
def noncirc(gray,cx,cy,ax,ang):
    c,dark=contour(gray,cx,cy,ax,ang)
    if c is None or len(c)<50 or not valid(gray,c,dark): return np.nan
    pts=c.reshape(-1,2).astype(float); dx=pts[:,0]-cx; dy=pts[:,1]-cy
    ap=(np.degrees(np.arctan2(dy,dx))%360); rp=np.hypot(dx,dy); prof=np.full(NANG,np.nan)
    bid=np.floor(ap).astype(int)%NANG
    for b in range(NANG):
        s=bid==b
        if s.any(): prof[b]=np.median(rp[s])
    v=prof-np.nanmean(prof); return np.sqrt(np.nanmean(v**2))
def irismask(shape,cx,cy,Rp):
    m=np.zeros(shape,np.uint8); cv2.circle(m,(int(cx),int(cy)),int(Rp*2.0),255,-1); cv2.circle(m,(int(cx),int(cy)),int(Rp*1.15),0,-1); return m
lk=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,0.01))
subs=[os.path.basename(f)[:-9] for f in glob.glob(BATCH+"/*_LEFT.npz")]
rows=[]
for sub in subs:
    OFF=float(np.load(BATCH+"/"+sub+"_LEFT.npz",allow_pickle=True)['offset'])
    folder=RAW+"/"+sub; vid=ns['main_left'](folder); f=adi.read_file(glob.glob(folder+"/*.adicht")[0])
    ri=max(range(f.n_records),key=lambda r:sum(1 for c in f.records[r].comments if any(k in c.text for k in LABELS)))
    cms=[(float(c.time),c.text.strip()) for c in f.records[ri].comments]
    cap=cv2.VideoCapture(vid); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    for lab in LABELS:
        idx=[i for i,(tt,x) in enumerate(cms) if x.strip()==lab]
        if not idx: continue
        i0=idx[0]; tt=cms[i0][0]; st=next((t2 for t2,x2 in cms[i0+1:i0+9] if 'Start Stim' in x2),None); on=(st if st else tt+3)+OFF
        f0=int((on-4)*fps); f1=int((on+5)*fps)
        if f0<0 or f1/fps>1e5: continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,f0)); fi=max(0,f0)
        DSF=0.5; prev_s=None; pts=None; age=0
        T=[];NC=[];MOT=[]
        while fi<f1:
            ok,fr=cap.read()
            if not ok: break
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); dd=detect(g)
            if dd is None: fi+=1; continue
            cx,cy,ax,ang=dd; Rp=max(ax)/2
            s=cv2.resize(g,None,fx=DSF,fy=DSF)                 # half-res for flow
            mstep=np.nan
            if prev_s is not None and pts is not None and len(pts)>5:
                nxt,stk,_=cv2.calcOpticalFlowPyrLK(prev_s,s,pts,None,**lk); good=stk.ravel()==1
                if good.sum()>5:
                    mstep=float(np.median(np.hypot(*(nxt[good]-pts[good]).reshape(-1,2).T))/DSF)
                    pts=nxt[good].reshape(-1,1,2); age+=1
                else: pts=None
            if pts is None or age>=10 or (pts is not None and len(pts)<20):   # seed once / reseed if lost
                pts=cv2.goodFeaturesToTrack(s,maxCorners=120,qualityLevel=0.01,minDistance=4,mask=irismask(s.shape,cx*DSF,cy*DSF,Rp*DSF)); age=0
            prev_s=s
            T.append(fi/fps-on); NC.append(noncirc(g,cx,cy,ax,ang)); MOT.append(mstep)
            fi+=1
        cap.release() if False else None
        T=np.array(T);NC=np.array(NC);MOT=np.array(MOT)
        if len(T)<8: continue
        pre=T<0; post=T>=0
        still=(MOT<MOVE_THRESH)|~np.isfinite(MOT)
        def med(mask):
            v=NC[mask&np.isfinite(NC)]; return np.median(v) if len(v)>=3 else np.nan
        raw_pre=med(pre); raw_on=med(post)
        cln_pre=med(pre&still); cln_on=med(post&still)
        frac_still_on=float(np.mean(still[post])) if post.sum() else np.nan
        rows.append((sub,lab,raw_pre,raw_on,cln_pre,cln_on,frac_still_on))
    cap.release()
    print("done "+sub,flush=True)
# aggregate
print("\n%-12s %7s %12s %14s %10s"%("condition","n","raw onset-pre","clean onset-pre","still%onset"))
for lab in LABELS:
    rs=[r for r in rows if r[1]==lab]
    rawd=[r[3]-r[2] for r in rs if np.isfinite(r[3]) and np.isfinite(r[2])]
    clnd=[r[5]-r[4] for r in rs if np.isfinite(r[5]) and np.isfinite(r[4])]
    fs=[r[6] for r in rs if np.isfinite(r[6])]
    if rawd: print("%-12s %7d %12.2f %14s %9.0f%%"%(lab,len(rawd),np.mean(rawd),
                     ("%.2f"%np.mean(clnd)) if clnd else "n/a",100*np.mean(fs) if fs else 0))
np.savez(AN+"/batch/onset_motion.npz",rows=np.array(rows,dtype=object))
print("\nALLDONE")
