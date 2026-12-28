import numpy as np
Z=np.load("fullrec/frames.npz",allow_pickle=True);P,G,O,A=Z["pupil_full"],Z["glint_mid_full"],Z["openness"],Z["pupil_area_q4"];fps=30
print("file join at frame 49380; clip 5 = 42700-42738, clip 1 = 49993-50049, apart %.1f min"%((49993-42700)/fps/60))
print("from | pupil found, pupil centre, spread | eye reflection middle | lid opening")
for a in range(41400,51600,300):
    s=slice(a,a+300);p,g,o=P[s],G[s],O[s];n=np.isfinite(p[:,0]);print("%d (%.1f min) %3.0f%% (%4.0f,%4.0f) +-%3.0f | %3.0f%% (%4.0f,%4.0f) | %.2f"%(a,a/fps/60,100*n.mean(),*np.nanmedian(p,0),np.nanstd(p[:,0]),100*np.isfinite(g[:,0]).mean(),*np.nanmedian(g,0),np.nanmedian(o)))
n=np.isfinite(P[:,0]);r=0;L=[]
for i in range(42700,50050):
    r=0 if n[i] else r+1
    if r>=45 and (i+1>=len(n) or n[i+1]):L.append((i-r+1,round(r/fps,1)))
print("stretches without a pupil over 1.5 s (start, seconds):",L)
