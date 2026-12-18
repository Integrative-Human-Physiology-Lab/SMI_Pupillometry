import sys, glob, os, cv2, adi, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
AN=sys.argv[1]; SUB=sys.argv[2]; OFF=float(sys.argv[3])
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
# reuse batch per-frame extraction functions
src=open(AN+"/batch_all.py",encoding="utf-8").read().split("allrows=[]")[0]
ns={}; exec(src,ns)
det=ns['det']; contour=ns['contour']; valid=ns['valid']; lid=ns['lid']; SCALE=ns['SCALE']; NANG=ns['NANG']; LABELS=ns['LABELS']
def profile_frame(gray):
    sm=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(sm); el=r.get('ellipse',{}); conf=r.get('confidence',0)
    prof=np.full(NANG,np.nan,np.float32)
    if conf<0.7: return prof
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
    c,dark=contour(gray,cx,cy,ax,ang)
    if c is None or len(c)<50 or not valid(gray,c,dark): return prof
    up=lid(gray,cx,cy,Rr,True); lo=lid(gray,cx,cy,Rr,False)
    pts=c.reshape(-1,2).astype(float); dx=pts[:,0]-cx; dy=pts[:,1]-cy
    ap=(np.degrees(np.arctan2(dy,dx))%360); rp=np.hypot(dx,dy)
    occ=np.zeros(len(pts),bool)
    if up is not None: occ|=pts[:,1]<np.polyval(up,pts[:,0])
    if lo is not None: occ|=pts[:,1]>np.polyval(lo,pts[:,0])
    bid=np.floor(ap).astype(int)%NANG
    for b in range(NANG):
        sel=(bid==b)&(~occ)
        if sel.any(): prof[b]=np.median(rp[sel])
    return prof
folder=RAW+"/"+SUB; vid=ns['main_left'](folder)
f=adi.read_file(glob.glob(folder+"/*.adicht")[0])
ri=max(range(f.n_records),key=lambda r:sum(1 for c in f.records[r].comments if any(k in c.text for k in LABELS)))
cms=[(float(c.time),c.text.strip()) for c in f.records[ri].comments]
def nextk(i,key): return next((t2 for t2,x2 in cms[i+1:i+9] if key in x2),None)
cap=cv2.VideoCapture(vid); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
STEP=2  # ~15 Hz
fig,axs=plt.subplots(3,3,figsize=(15,10)); summ=[]
for ax,(lab) in zip(axs.flat,LABELS):
    idx=[i for i,(tt,x) in enumerate(cms) if x.strip()==lab]
    if not idx: ax.set_title(lab+": none"); continue
    i0=idx[0]; tt=cms[i0][0]; st=nextk(i0,'Start Stim'); on=(st if st else tt+3)+OFF
    f0=int((on-3)*fps); f1=int((on+13)*fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,f0))
    times=[]; profs=[]; fi=max(0,f0)
    while fi<f1:
        ok,fr=cap.read()
        if not ok: break
        if (fi-max(0,f0))%STEP==0:
            profs.append(profile_frame(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY))); times.append(fi/fps-on)
        fi+=1
    if len(profs)<10: ax.set_title(lab+": sparse"); continue
    P=np.array(profs); tv=np.array(times)
    nc=np.array([np.sqrt(np.nanmean((p-np.nanmean(p))**2)) for p in P])  # non-circularity(t)
    ax.plot(tv,nc,'b-'); ax.axvline(0,color='r',ls='--',lw=.8)
    ax.set_title("%s  non-circularity(t)"%lab); ax.set_xlabel("time from onset (s)"); ax.set_ylabel("RMS px")
    # onset pull = velocity profile at transient: mean dP/dt over [0,2]s minus its mean
    pre=(tv>=-2)&(tv<0); post=(tv>=0)&(tv<3)
    if pre.sum()>=2 and post.sum()>=2:
        pull=np.nanmean(P[post],0)-np.nanmean(P[pre],0); pull-=np.nanmean(pull)
        summ.append((lab,np.nanmean(nc[pre]),np.nanmax(nc[post]),np.sqrt(np.nanmean(pull**2))))
plt.suptitle("%s: non-circularity around stimulus onset (red=onset). Secondary hypothesis: peak at onset, relax after."%SUB,y=1.01)
plt.tight_layout(); plt.savefig(AN+"/qc_raw_vs_fit/%s_onset_dynamics.png"%SUB,dpi=110,bbox_inches='tight'); plt.close()
cap.release()
print("%-12s %10s %10s %10s"%("stimulus","nc_pre","nc_peak","pull_RMS"))
for s in summ: print("%-12s %10.2f %10.2f %10.2f"%s)
print("saved %s_onset_dynamics.png"%SUB)
