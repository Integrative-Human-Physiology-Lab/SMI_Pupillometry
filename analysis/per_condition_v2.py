import sys, adi, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
AN=sys.argv[1]; OFF=521.7
p=glob.glob(r"C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/*.adicht")[0]
f=adi.read_file(p); cms=[(float(c.time),c.text.strip()) for c in f.records[2].comments]
d=np.load(f"{AN}/BN_070622_LEFT_v2.npz",allow_pickle=True); R=d['radius']; Vm=d['valid']; meta=d['meta']
t=meta[:,1].astype(float)
labels=['R Pupil','L Pupil','R Scratch','L Scratch','Deep Breath','R Nipple','L Nipple','Harp','Horn']
# block = label time -> next End Task; stim window = Start..Stop if present else label..EndTask
marks=[(tt,x) for tt,x in cms]
def next_after(i,key):
    return next((t2 for t2,x2 in marks[i+1:i+9] if key in x2), None)
blocks=[]
for i,(tt,x) in enumerate(marks):
    if x.strip() in labels:
        endtask=next_after(i,'End Task') or tt+60
        start=next_after(i,'Start Stim'); stop=next_after(i,'Stop Stim')
        s0 = start if start else tt+3
        s1 = stop if stop else endtask
        blocks.append((x.strip(), tt, s0, s1, endtask))
def win_profile(va,vb):
    sel=(t>=va)&(t<vb)
    if sel.sum()<4: return None,0,sel
    sub=np.where(Vm[sel],R[sel],np.nan)
    persize=np.nanmean(sub,1)
    # reject per-frame size outliers (>2.5 MAD from median)
    med=np.nanmedian(persize); mad=np.nanmedian(np.abs(persize-med))+1e-6
    keep=np.abs(persize-med)<2.5*mad*1.4826 if mad>0 else np.ones(sel.sum(),bool)
    idx=np.where(sel)[0][keep]
    if len(idx)<4: return None,0,sel
    return np.nanmean(np.where(Vm[idx],R[idx],np.nan),0), len(idx), sel

fig,axs=plt.subplots(3,3,figsize=(15,10)); summ=[]
ang=np.arange(360)
for ax,(lab,tL,s0,s1,et) in zip(axs.flat,blocks):
    rest,nr,_=win_profile(tL+OFF-30, tL+OFF-5)     # 25s rest before block
    stim,ns,_=win_profile(s0+OFF, s1+OFF)          # during stimulus
    if rest is None or stim is None:
        ax.set_title(f'{lab}: low data (nr={nr},ns={ns})'); continue
    diff=stim-rest
    dSize=np.nanmean(diff); local=diff-np.nanmean(diff)
    localRMS=np.sqrt(np.nanmean(local**2))
    # horizontal asymmetry of the localized change: left(135-225) vs right(wrap 315-45)
    left=np.nanmean(local[135:226]); right=np.nanmean(np.concatenate([local[315:],local[:46]]))
    asym=left-right
    ax.axhline(0,color='k',lw=.5)
    ax.plot(ang,local,'b-',lw=1)
    ax.set_title(f'{lab}  dSize={dSize:+.0f}px  localRMS={localRMS:.1f}  L-R={asym:+.1f}  (nr{nr}/ns{ns})',fontsize=9)
    ax.set_xlabel('clock angle'); ax.set_ylabel('localized Δradius (px)'); ax.set_ylim(-25,25)
    summ.append((lab,nr,ns,dSize,localRMS,asym))
plt.suptitle('BN left: stimulus-evoked LOCALIZED shape change per condition (uniform size removed)',y=1.01)
plt.tight_layout(); plt.savefig(f"{AN}/qc_raw_vs_fit/BN_localized_change.png",dpi=110,bbox_inches='tight'); plt.close()
print(f"{'condition':<12}{'n_rest':>7}{'n_stim':>7}{'dSize':>8}{'localRMS':>10}{'L-Rasym':>9}")
for s in summ: print(f"{s[0]:<12}{s[1]:>7}{s[2]:>7}{s[3]:>+8.0f}{s[4]:>10.1f}{s[5]:>+9.1f}")
print("\nsaved BN_localized_change.png")
