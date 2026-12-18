"""secondary hypothesis: distortion is TRANSIENT (peaks at onset) and relaxes toward circular at
steady state; the onset PULL is stimulus-specific. Uses existing batch profiles."""
import sys, glob, os, adi, numpy as np
AN=sys.argv[1]; BATCH=AN+"/batch"; RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
LABELS=['R Pupil','L Pupil','R Scratch','L Scratch','Deep Breath','R Nipple','L Nipple','Harp','Horn']
def noncirc(profmean):            # localized (non-uniform) shape RMS of a mean profile
    v=profmean-np.nanmean(profmean); return np.sqrt(np.nanmean(v**2))
subs=[os.path.basename(f)[:-9] for f in glob.glob(BATCH+"/*_LEFT.npz")]
onset_vals=[]; steady_vals=[]; rows=[]
for sub in subs:
    d=np.load(BATCH+"/"+sub+"_LEFT.npz",allow_pickle=True); R=d['R']; t=d['t']; OFF=float(d['offset'])
    ad=glob.glob(RAW+"/"+sub+"/*.adicht")
    if not ad: continue
    f=adi.read_file(max(ad,key=os.path.getsize))
    ri=max(range(f.n_records),key=lambda r:sum(1 for c in f.records[r].comments if any(k in c.text for k in LABELS)))
    cms=[(float(c.time),c.text.strip()) for c in f.records[ri].comments]
    def nextk(i,key): return next((t2 for t2,x2 in cms[i+1:i+9] if key in x2),None)
    for i,(tt,x) in enumerate(cms):
        if x.strip() in LABELS:
            st=nextk(i,'Start Stim'); sp=nextk(i,'Stop Stim'); et=nextk(i,'End Task') or tt+60
            on=(st if st else tt+3)+OFF              # onset in video time
            end=(sp if sp else et)+OFF
            if on<0 or end>t.max(): continue
            def mprof(a,b):
                sel=(t>=a)&(t<b)
                return np.nanmean(R[sel],0) if sel.sum()>=4 else None
            onsetP=mprof(on, on+4)                    # first 4s = transient
            steadyP=mprof(on+8, end)                  # 8s after onset onward = steady
            if onsetP is None or steadyP is None: continue
            nc_on=noncirc(onsetP); nc_st=noncirc(steadyP)
            onset_vals.append(nc_on); steady_vals.append(nc_st)
            rows.append((sub,x.strip(),nc_on,nc_st))
onset_vals=np.array(onset_vals); steady_vals=np.array(steady_vals)
print("Prediction 1: non-circularity ONSET vs STEADY (px RMS), %d stimulus-instances"%len(onset_vals))
print("  onset  mean = %.2f"%np.nanmean(onset_vals))
print("  steady mean = %.2f"%np.nanmean(steady_vals))
d=onset_vals-steady_vals
from scipy import stats
tt,pp=stats.wilcoxon(onset_vals,steady_vals) if len(onset_vals)>5 else (np.nan,np.nan)
print("  onset-steady: mean diff=%.2f  (%d of %d instances onset>steady)  Wilcoxon p=%.3f"%(np.nanmean(d),int(np.sum(d>0)),len(d),pp))
print("\nper condition (onset / steady):")
for lab in LABELS:
    o=[r[2] for r in rows if r[1]==lab]; s=[r[3] for r in rows if r[1]==lab]
    if o: print("  %-12s onset %.2f  steady %.2f  (n=%d)"%(lab,np.mean(o),np.mean(s),len(o)))
