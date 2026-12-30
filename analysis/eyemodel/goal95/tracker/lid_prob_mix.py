"""Worst surprises of the lid model, and two lid models side by side (lid stays | lid moves on its track; the standard multiple-model Kalman idea). Weight .5 fixed, not tuned. python run.py tracker/lid_prob_mix.py (after lid_prob.py)"""
import os,numpy as np
z=np.load(os.environ["LASH_DATA"]+"/tracker/lid_prob.npz");m,s,v=z["model"],z["stay"],z["speed"];q=np.logaddexp(m[:,2],s[:,2])-np.log(2);cs=np.unique(m[:,0])
print("worst surprises: clip frame | model log prob, stay log prob | miss px, true step");[print("  %2d %2d | %6.1f %6.1f | %3.0f %3.0f"%(m[i,0],m[i,1],m[i,2],s[i,2],m[i,5],m[i,6])) for i in np.argsort(m[:,2])[:8]]
for t,k in(("all",m[:,6]>=0),("fast > 40 px",m[:,6]>40)):print("%-13s mean log prob: stay %.1f speed %.1f model %.1f BOTH %.1f | median %.1f %.1f %.1f %.1f"%(t,*[a[k].mean() for a in(s[:,2],v[:,2],m[:,2],q)],*[np.median(a[k]) for a in(s[:,2],v[:,2],m[:,2],q)]))
b=lambda a,o:sum(a[m[:,0]==c].mean()>o[m[:,0]==c].mean() for c in cs);print("both beats stay %d, speed %d, model alone %d of %d blinks"%(b(q,s[:,2]),b(q,v[:,2]),b(q,m[:,2]),len(cs)))
