import sys, glob, os, cv2, adi, numpy as np
AN=sys.argv[1]; BATCH=AN+"/batch"; RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
src=open(AN+"/batch_all.py",encoding="utf-8").read().split("allrows=[]")[0]
ns={}; exec(src,ns)
det=ns['det']; contour=ns['contour']; valid=ns['valid']; lid=ns['lid']; SCALE=ns['SCALE']; NANG=ns['NANG']; LABELS=ns['LABELS']
def pf(gray):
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
subs=[os.path.basename(f)[:-9] for f in glob.glob(BATCH+"/*_LEFT.npz")]
allpre=[]; allon=[]; perrows=[]
for sub in subs:
    d=np.load(BATCH+"/"+sub+"_LEFT.npz",allow_pickle=True); OFF=float(d['offset'])
    folder=RAW+"/"+sub; vid=ns['main_left'](folder); f=adi.read_file(glob.glob(folder+"/*.adicht")[0])
    ri=max(range(f.n_records),key=lambda r:sum(1 for c in f.records[r].comments if any(k in c.text for k in LABELS)))
    cms=[(float(c.time),c.text.strip()) for c in f.records[ri].comments]
    def nk(i,key): return next((t2 for t2,x2 in cms[i+1:i+9] if key in x2),None)
    cap=cv2.VideoCapture(vid); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    for lab in LABELS:
        idx=[i for i,(tt,x) in enumerate(cms) if x.strip()==lab]
        if not idx: continue
        i0=idx[0]; tt=cms[i0][0]; st=nk(i0,'Start Stim'); on=(st if st else tt+3)+OFF
        f0=int((on-4)*fps); f1=int((on+5)*fps)
        if f0<0 or f1/fps>1e5: continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,f0)); profs=[]; times=[]; fi=max(0,f0)
        while fi<f1:
            ok,fr=cap.read()
            if not ok: break
            if (fi-max(0,f0))%2==0: profs.append(pf(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY))); times.append(fi/fps-on)
            fi+=1
        if len(profs)<8: continue
        P=np.array(profs); tv=np.array(times)
        nc=np.array([np.sqrt(np.nanmean((p-np.nanmean(p))**2)) if np.isfinite(p).sum()>60 else np.nan for p in P])
        pre=(tv>=-4)&(tv<0); post=(tv>=0)&(tv<4)
        # ROBUST: median (not max) so single-frame blinks don't inflate
        ncpre=np.nanmedian(nc[pre]) if np.isfinite(nc[pre]).sum()>=3 else np.nan
        ncon=np.nanmedian(nc[post]) if np.isfinite(nc[post]).sum()>=3 else np.nan
        if np.isfinite(ncpre) and np.isfinite(ncon):
            allpre.append(ncpre); allon.append(ncon); perrows.append((sub,lab,ncpre,ncon))
    cap.release()
    print("done "+sub,flush=True)
allpre=np.array(allpre); allon=np.array(allon)
from scipy import stats
print("\n=== Secondary hypothesis across ALL participants (robust median non-circularity) ===")
print("instances: %d  |  pre-onset mean %.2f  |  onset mean %.2f"%(len(allpre),np.mean(allpre),np.mean(allon)))
print("onset>pre in %d/%d instances"%(int(np.sum(allon>allpre)),len(allpre)))
w,p=stats.wilcoxon(allon,allpre); print("Wilcoxon onset vs pre: p=%.4f  (mean diff %.2f px)"%(p,np.mean(allon-allpre)))
print("\nper condition (onset vs pre, across subjects):")
for lab in LABELS:
    pr=[r[2] for r in perrows if r[1]==lab]; o=[r[3] for r in perrows if r[1]==lab]
    if pr: print("  %-12s n=%d  pre %.2f  onset %.2f  diff %+.2f"%(lab,len(pr),np.mean(pr),np.mean(o),np.mean(o)-np.mean(pr)))
np.savez(AN+"/batch/onset_all.npz",pre=allpre,on=allon,rows=np.array(perrows,dtype=object))
print("\nALLDONE")
