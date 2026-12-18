import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=np.load(sys.argv[1],allow_pickle=True); OUT=sys.argv[2]
R=d['radius']; V=d['valid']; meta=d['meta']; nF,NA=R.shape
ang=np.arange(NA)
mean_prof=np.nanmean(R,0); std_prof=np.nanstd(R,0)
meanR=np.nanmean(mean_prof)
# non-circularity: how much the time-averaged profile departs from a circle
noncirc=100*np.nanstd(mean_prof)/meanR
# asymmetry: radius(theta) vs radius(theta+180), averaged
half=NA//2
asym=mean_prof[:half]-mean_prof[half:]
asym_rms=np.sqrt(np.nanmean(asym**2))
# overall size time series (mean radius per frame = pupil size proxy)
sizeT=np.nanmean(R,1); t=meta[:,1].astype(float)

fig,axs=plt.subplots(3,1,figsize=(10,10))
# 1 mean radial profile with spread
axs[0].plot(ang,mean_prof,'b-',lw=1.5); axs[0].fill_between(ang,mean_prof-std_prof,mean_prof+std_prof,alpha=.2)
axs[0].axhline(meanR,color='k',ls=':',lw=.8)
axs[0].set_title(f'Mean radial profile (BN left)  mean R={meanR:.0f}px  non-circularity={noncirc:.1f}%  asym RMS={asym_rms:.1f}px')
axs[0].set_xlabel('angle (deg, clock position)'); axs[0].set_ylabel('radius (px)')
# 2 shape-over-time heatmap (deviation from each frame's mean, to show SHAPE not size)
dev=R-np.nanmean(R,1,keepdims=True)
im=axs[1].imshow(dev,aspect='auto',cmap='RdBu_r',vmin=-30,vmax=30,
                 extent=[0,360,t[-1],t[0]])
axs[1].set_title('Shape over time: radius minus per-frame mean (red=bulge, blue=flat, white=missing)')
axs[1].set_xlabel('angle (deg)'); axs[1].set_ylabel('time (s)'); plt.colorbar(im,ax=axs[1],label='px')
# 3 pupil size over time
axs[2].plot(t,sizeT,'g-',lw=.8); axs[2].set_title('Pupil size proxy (mean radius) over time')
axs[2].set_xlabel('time (s)'); axs[2].set_ylabel('mean radius (px)')
plt.tight_layout(); plt.savefig(f"{OUT}/BN_LEFT_profile_analysis.png",dpi=110); plt.close()

print(f"dataset: {nF} frames x {NA} angles")
print(f"mean pupil radius: {meanR:.1f} px")
print(f"time-averaged non-circularity: {noncirc:.1f}% of mean radius")
print(f"left-right/opposite-angle asymmetry RMS: {asym_rms:.1f} px ({100*asym_rms/meanR:.1f}% of R)")
print(f"pupil size range over {t[-1]-t[0]:.0f}s: {sizeT.min():.0f}-{sizeT.max():.0f} px")
print("saved BN_LEFT_profile_analysis.png")
