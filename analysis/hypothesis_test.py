"""
hypothesis_test.py -- test the actual hypothesis: do stimuli produce SPECIFIC, CONSISTENT
iris distortion PATTERNS? For each subject x stimulus compute the localized distortion profile
(stim-rest, uniform size removed). Then:
  reliability  = split-half correlation of the pattern (reproducible?)
  specificity  = reliability - mean correlation to OTHER stimuli's patterns
A consistent artifact sector inflates both reliability and cross-stim similarity, so it cancels
in specificity. Hypothesis supported if reliability>0 AND specificity>0.
"""
import sys, glob, os, adi, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
AN=sys.argv[1]; BATCH=AN+"/batch"; RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
LABELS=['R Pupil','L Pupil','R Scratch','L Scratch','Deep Breath','R Nipple','L Nipple','Harp','Horn']

def localized(prof):
    v=prof-np.nanmean(prof); return v

def corr(a,b):
    m=np.isfinite(a)&np.isfinite(b)
    if m.sum()<30: return np.nan
    a=a[m]-a[m].mean(); b=b[m]-b[m].mean()
    d=np.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum()/d) if d>0 else np.nan

subs=[os.path.basename(f)[:-9] for f in glob.glob(BATCH+"/*_LEFT.npz")]
patterns={}; reliab={}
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
            et=nextk(i,'End Task') or tt+60; st=nextk(i,'Start Stim'); sp=nextk(i,'Stop Stim')
            s0=(st if st else tt+3); s1=(sp if sp else et)
            def prof(a,b):
                sel=np.where((t>=a)&(t<b))[0]
                if len(sel)<6: return None
                return sel
            rest=prof(tt+OFF-30,tt+OFF-5); stim=prof(s0+OFF,s1+OFF)
            if rest is None or stim is None: continue
            restP=np.nanmean(R[rest],0)
            # split-half of stimulus frames
            h1=stim[0::2]; h2=stim[1::2]
            if len(h1)<4 or len(h2)<4: continue
            p1=localized(np.nanmean(R[h1],0)-restP); p2=localized(np.nanmean(R[h2],0)-restP)
            pfull=localized(np.nanmean(R[stim],0)-restP)
            patterns[(sub,x.strip())]=pfull
            reliab[(sub,x.strip())]=corr(p1,p2)

# reliability per stimulus (avg across subjects)
print("%-12s %8s %10s %10s"%("stimulus","nSubj","reliab","specificity"))
rel_by={}; spec_by={}
for lab in LABELS:
    rs=[reliab[(s,lab)] for s in subs if (s,lab) in reliab and np.isfinite(reliab[(s,lab)])]
    # specificity: within-subject, corr of this stim pattern to OTHER stims' patterns
    specs=[]
    for s in subs:
        if (s,lab) not in patterns: continue
        selfr=reliab.get((s,lab),np.nan)
        others=[corr(patterns[(s,lab)],patterns[(s,o)]) for o in LABELS if o!=lab and (s,o) in patterns]
        others=[x for x in others if np.isfinite(x)]
        if np.isfinite(selfr) and others: specs.append(selfr-np.mean(others))
    rel_by[lab]=np.mean(rs) if rs else np.nan
    spec_by[lab]=np.mean(specs) if specs else np.nan
    print("%-12s %8d %10.2f %10.2f"%(lab,len(rs),rel_by[lab] if rs else np.nan, spec_by[lab] if specs else np.nan))

# overall: mean within-stim reliability vs mean between-stim similarity
allwith=[reliab[k] for k in reliab if np.isfinite(reliab[k])]
allbetw=[]
for s in subs:
    labs=[l for l in LABELS if (s,l) in patterns]
    for i in range(len(labs)):
        for j in range(i+1,len(labs)):
            c=corr(patterns[(s,labs[i])],patterns[(s,labs[j])])
            if np.isfinite(c): allbetw.append(c)
print("\nMean within-stimulus reliability (split-half): %.2f"%np.mean(allwith))
print("Mean between-stimulus similarity:              %.2f"%np.mean(allbetw))
print("HYPOTHESIS metric (within - between):          %.2f  (>0 supports stimulus-specific patterns)"%(np.mean(allwith)-np.mean(allbetw)))

# stimulus x stimulus similarity matrix (avg across subjects)
M=np.full((9,9),np.nan)
for a in range(9):
    for b in range(9):
        cs=[corr(patterns[(s,LABELS[a])],patterns[(s,LABELS[b])]) for s in subs if (s,LABELS[a]) in patterns and (s,LABELS[b]) in patterns]
        cs=[x for x in cs if np.isfinite(x)]
        if cs: M[a,b]=np.mean(cs)
fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(M,cmap='RdBu_r',vmin=-1,vmax=1)
ax.set_xticks(range(9)); ax.set_xticklabels(LABELS,rotation=45,ha='right'); ax.set_yticks(range(9)); ax.set_yticklabels(LABELS)
for a in range(9):
    for b in range(9):
        if np.isfinite(M[a,b]): ax.text(b,a,"%.1f"%M[a,b],ha='center',va='center',fontsize=7)
plt.colorbar(im,label='pattern correlation'); ax.set_title('Distortion-pattern similarity between stimuli\n(diagonal=self; low off-diagonal = distinct patterns = hypothesis)')
plt.tight_layout(); plt.savefig(AN+"/qc_raw_vs_fit/hypothesis_similarity.png",dpi=110); plt.close()
print("\nsaved hypothesis_similarity.png")

# ---- CLEANER TEST: cross-subject consistency (same stimulus, different people) ----
print("\n=== cross-subject pattern consistency (harder to explain by per-person gaze) ===")
print("%-12s %8s %12s"%("stimulus","nPairs","xSubj_corr"))
xs_all=[]
for lab in LABELS:
    ps=[patterns[(s,lab)] for s in subs if (s,lab) in patterns]
    cc=[]
    for i in range(len(ps)):
        for j in range(i+1,len(ps)):
            c=corr(ps[i],ps[j])
            if np.isfinite(c): cc.append(c)
    if cc: print("%-12s %8d %12.2f"%(lab,len(cc),np.mean(cc))); xs_all+=cc
print("\nMean cross-subject consistency (all stimuli): %.2f"%(np.mean(xs_all) if xs_all else np.nan))
print("(>0 and well above 0 = a stimulus makes a SHARED pattern across people = clean hypothesis support;")
print(" ~0 = patterns are individual — could be real individual anatomy OR per-person gaze/state)")
