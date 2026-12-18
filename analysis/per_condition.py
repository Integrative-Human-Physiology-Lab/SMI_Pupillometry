import sys, adi, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
AN=sys.argv[1]; OFF=521.7
p=glob.glob(r"C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/*.adicht")[0]
f=adi.read_file(p); cms=[(float(c.time),c.text.strip()) for c in f.records[2].comments]
d=np.load(f"{AN}/BN_070622_LEFT_v2.npz",allow_pickle=True); R=d['radius']; Vm=d['valid']; meta=d['meta']
t=meta[:,1].astype(float)
# build stimulus blocks: label -> (stim_start, stim_stop) using Start/Stop Stimulus after each label
labels=['R Pupil','L Pupil','R Scratch','L Scratch','Deep Breath','R Nipple','L Nipple','Harp','Horn']
blocks=[]
for i,(tt,x) in enumerate(cms):
    lab=next((L for L in labels if x.strip()==L.strip()),None)
    if lab:
        starts=[t2 for t2,x2 in cms[i+1:i+6] if 'Start Stim' in x2]
        stops=[t2 for t2,x2 in cms[i+1:i+8] if 'Stop Stim' in x2]
        if starts and stops:
            blocks.append((lab, starts[0], stops[0], tt))
def profile(t0,t1):
    sel=(t>=t0)&(t<t1)
    if sel.sum()<3: return None,0
    sub=np.where(Vm[sel],R[sel],np.nan)
    return np.nanmean(sub,0), sel.sum()
fig,axs=plt.subplots(3,3,figsize=(15,10))
summary=[]
for ax,(lab,s0,s1,mark) in zip(axs.flat,blocks):
    vs0,vs1=s0+OFF,s1+OFF
    rest,nr=profile(vs0-25,vs0-3)       # rest just before stimulus
    stim,ns=profile(vs0,vs1)            # during stimulus
    if rest is None or stim is None:
        ax.set_title(f'{lab}: insufficient data'); continue
    ang=np.arange(360)
    ax.plot(ang,rest,'k-',lw=1,label=f'rest (n={nr})')
    ax.plot(ang,stim,'r-',lw=1,label=f'stim (n={ns})')
    dR=np.nanmean(stim)-np.nanmean(rest)
    # localized change = stim-rest profile, its peak abs
    diff=stim-rest; loc=np.nanmax(np.abs(diff-np.nanmean(diff)))
    ax.set_title(f'{lab}  dSize={dR:+.1f}px  maxLocalShapeChange={loc:.1f}px'); ax.legend(fontsize=7)
    ax.set_xlabel('clock angle'); ax.set_ylabel('radius px')
    summary.append((lab,nr,ns,dR,loc))
plt.tight_layout(); plt.savefig(f"{AN}/qc_raw_vs_fit/BN_per_condition.png",dpi=110); plt.close()
print(f"{'condition':<12}{'n_rest':>7}{'n_stim':>7}{'dSize_px':>10}{'maxLocalShape_px':>18}")
for lab,nr,ns,dR,loc in summary:
    print(f"{lab:<12}{nr:>7}{ns:>7}{dR:>+10.1f}{loc:>18.1f}")
print("\nsaved BN_per_condition.png")
