"""Prototype: estimate EYE MOTION from iris-texture optical flow, compare to pupil non-circularity
around a scratch onset. If the distortion spike rides on an eye-motion spike -> movement artifact."""
import sys, glob, os, cv2, adi, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
AN=sys.argv[1]; SUB=sys.argv[2]; OFF=float(sys.argv[3]); COND=sys.argv[4]
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
src=open(AN+"/batch_all.py",encoding="utf-8").read().split("allrows=[]")[0]
ns={}; exec(src,ns)
det=ns['det']; contour=ns['contour']; valid=ns['valid']; SCALE=ns['SCALE']; NANG=ns['NANG']; LABELS=ns['LABELS']
def detect(gray):
    sm=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(sm); el=r.get('ellipse',{}); conf=r.get('confidence',0)
    if conf<0.7: return None
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']
    return cx,cy,ax,ang,conf
def noncirc(gray,cx,cy,ax,ang):
    c,dark=contour(gray,cx,cy,ax,ang)
    if c is None or len(c)<50 or not valid(gray,c,dark): return np.nan
    pts=c.reshape(-1,2).astype(float); dx=pts[:,0]-cx; dy=pts[:,1]-cy
    ap=(np.degrees(np.arctan2(dy,dx))%360); rp=np.hypot(dx,dy)
    prof=np.full(NANG,np.nan)
    bid=np.floor(ap).astype(int)%NANG
    for b in range(NANG):
        sel=bid==b
        if sel.any(): prof[b]=np.median(rp[sel])
    v=prof-np.nanmean(prof); return np.sqrt(np.nanmean(v**2))
def iris_mask(shape,cx,cy,Rp):
    m=np.zeros(shape,np.uint8)
    cv2.circle(m,(int(cx),int(cy)),int(Rp*2.0),255,-1)   # out to iris
    cv2.circle(m,(int(cx),int(cy)),int(Rp*1.15),0,-1)    # exclude pupil
    return m

folder=RAW+"/"+SUB; vid=ns['main_left'](folder); f=adi.read_file(glob.glob(folder+"/*.adicht")[0])
ri=max(range(f.n_records),key=lambda r:sum(1 for c in f.records[r].comments if any(k in c.text for k in LABELS)))
cms=[(float(c.time),c.text.strip()) for c in f.records[ri].comments]
i0=[i for i,(tt,x) in enumerate(cms) if x.strip()==COND][0]; tt=cms[i0][0]
st=next((t2 for t2,x2 in cms[i0+1:i0+9] if 'Start Stim' in x2),None); on=(st if st else tt+3)+OFF
cap=cv2.VideoCapture(vid); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
f0=int((on-4)*fps); f1=int((on+5)*fps); cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,f0))
prev=None; prevpts=None; times=[]; nc=[]; eyex=[]; eyey=[]; cum=np.array([0.,0.]); fi=max(0,f0)
lk=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,0.01))
while fi<f1:
    ok,fr=cap.read()
    if not ok: break
    g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
    det_=detect(g)
    if det_ is None: fi+=1; continue
    cx,cy,ax,ang,conf=det_; Rp=max(ax)/2
    times.append(fi/fps-on); nc.append(noncirc(g,cx,cy,ax,ang))
    if prev is not None and prevpts is not None and len(prevpts)>5:
        nxt,stk,err=cv2.calcOpticalFlowPyrLK(prev,g,prevpts,None,**lk)
        good=(stk.ravel()==1)
        if good.sum()>5:
            disp=(nxt[good]-prevpts[good]).reshape(-1,2); step=np.median(disp,0); cum=cum+step
    # (re)seed features in iris annulus each frame
    m=iris_mask(g.shape,cx,cy,Rp)
    pm=g<(np.median(g[int(cy-Rp*0.2):int(cy+Rp*0.2),int(cx-Rp*0.2):int(cx+Rp*0.2)])+40)  # not used
    pts=cv2.goodFeaturesToTrack(g,maxCorners=200,qualityLevel=0.01,minDistance=6,mask=m)
    prev=g; prevpts=pts
    eyex.append(cum[0]); eyey.append(cum[1])
    fi+=1
cap.release()
times=np.array(times); nc=np.array(nc); eyex=np.array(eyex); eyey=np.array(eyey)
eyemag=np.hypot(eyex-np.nanmedian(eyex),eyey-np.nanmedian(eyey))  # eye displacement magnitude
fig,ax1=plt.subplots(figsize=(11,5))
ax1.plot(times,nc,'b-',lw=1.5,label='pupil non-circularity (distortion)'); ax1.set_ylabel('non-circularity px',color='b')
ax1.axvline(0,color='r',ls='--',label='onset'); ax1.set_xlabel('time from onset s')
ax2=ax1.twinx(); ax2.plot(times,eyemag,'g-',lw=1.2,label='eye displacement (iris flow)'); ax2.set_ylabel('eye displacement px',color='g')
# correlation
m=np.isfinite(nc)&np.isfinite(eyemag)
r=np.corrcoef(nc[m],eyemag[m])[0,1] if m.sum()>5 else np.nan
ax1.set_title("%s %s: distortion vs eye-motion.  corr(distortion,eyemotion)=%.2f\n(high corr -> distortion is movement artifact)"%(SUB,COND,r))
fig.legend(loc='upper right',fontsize=8); plt.tight_layout()
plt.savefig(AN+"/qc_raw_vs_fit/%s_%s_irismotion.png"%(SUB,COND.replace(' ','')),dpi=110); plt.close()
print("corr(distortion, eye-motion) = %.2f over %d frames"%(r,m.sum()))
print("peak distortion time %.1fs, peak eye-motion time %.1fs"%(times[np.nanargmax(nc)],times[np.nanargmax(eyemag)]))
