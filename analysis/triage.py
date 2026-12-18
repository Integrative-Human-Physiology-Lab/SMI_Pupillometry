import os, glob, cv2, numpy as np, adi
from pupil_detectors import Detector2D
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250}); SCALE=0.25
def main_left(folder):
    v=[f for f in glob.glob(folder+"/*.mp4") if os.path.basename(f).upper().startswith("LEFT")]
    if not v: v=glob.glob(folder+"/*.mp4")
    return max(v,key=os.path.getsize) if v else None
def vid_metrics(path,nsamp=50):
    cap=cv2.VideoCapture(path); N=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS) or 30
    if N<10: return None
    idx=np.linspace(int(N*0.2),int(N*0.8),nsamp).astype(int); found=0; focus=[]
    for fi in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES,fi); ok,fr=cap.read()
        if not ok: continue
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(g,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r=det.detect(small); conf=r.get('confidence',0)
        if conf>0.7:
            found+=1
            el=r.get('ellipse',{}); cx,cy=[c/SCALE for c in el['center']]; R=max(el.get('axes',(0,0)))/SCALE/2
            y0,y1=int(max(0,cy-R)),int(min(g.shape[0],cy+R)); x0,x1=int(max(0,cx-R)),int(min(g.shape[1],cx+R))
            patch=g[y0:y1,x0:x1]
            if patch.size>100: focus.append(cv2.Laplacian(patch,cv2.CV_64F).var())
    cap.release()
    return dict(det=100*found/len(idx), focus=np.median(focus) if focus else 0, dur=N/fps)
def adicht_metrics(folder):
    a=glob.glob(folder+"/*.adicht")
    if not a: return dict(recs=0,stim=0,sync=0)
    a=max(a,key=os.path.getsize)
    try:
        f=adi.read_file(a); names=[c.name for c in f.channels]
        si=names.index('SYNC') if 'SYNC' in names else None
        best_stim=0; best_sync=0
        for ri in range(f.n_records):
            cms=f.records[ri].comments
            stim=sum(1 for c in cms if any(k in c.text for k in['Pupil','Scratch','Breath','Nipple','Harp','Horn']))
            best_stim=max(best_stim,stim)
            if si is not None:
                d=np.asarray(f.channels[si].get_data(ri+1),float); rng=d.max()-d.min()
                if rng>0:
                    thr=d.min()+0.5*rng; sync=int(np.sum((d[1:]>thr)&(d[:-1]<=thr)))
                    best_sync=max(best_sync,sync)
        return dict(recs=f.n_records,stim=best_stim,sync=best_sync)
    except Exception as e:
        return dict(recs=-1,stim=-1,sync=-1,err=str(e)[:30])

print(f"{'participant':<20}{'det%':>6}{'focus':>8}{'dur_s':>7}{'recs':>5}{'stim':>5}{'sync':>5}  tier")
rows=[]
for folder in sorted(glob.glob(RAW+"/*")):
    if not os.path.isdir(folder): continue
    name=os.path.basename(folder)
    v=main_left(folder)
    vm=vid_metrics(v) if v else None
    am=adicht_metrics(folder)
    if vm is None:
        print(f"{name:<20}{'(no video)':>26}"); continue
    # crude tier: needs decent detection, focus, and a sync+stim set
    tier="GOOD" if (vm['det']>45 and vm['focus']>50 and am['stim']>=8 and am['sync']>=8) else \
         ("PARTIAL" if (vm['det']>30 and am['stim']>=8) else "WEAK")
    print(f"{name:<20}{vm['det']:>6.0f}{vm['focus']:>8.0f}{vm['dur']:>7.0f}{am['recs']:>5}{am['stim']:>5}{am['sync']:>5}  {tier}")
print("\nfocus = median Laplacian variance at pupil (higher=sharper); sync=SYNC rising edges; stim=stimulus comments")
