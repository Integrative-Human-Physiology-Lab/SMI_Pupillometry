"""Why does the image not decide? right against wrong linkings on development layouts, and the same sites drawn."""
from gc_jlearn import *
rows=[]; pics=[]
for t in ("S0","S1","S2"):
    G,d,R,z=data(t); I=z["I"]; V=z["vis"] if "vis" in z else np.load(OUT+"synth_vis.npz")[t]; lab,_,_=truth(d["ps"],[resample(q.astype(float)) for q in z["px"]]); by={}
    for j in d["J"]: by.setdefault(j["site"],[]).append(j)
    for g in G:
        if not(g["ok"] and g["y"].any() and (~g["y"]).any()): continue
        js=by[g["site"]]; r=int(np.flatnonzero(g["y"])[np.argmin(g["F"][g["y"],0])]); w=int(np.flatnonzero(~g["y"])[np.argmin(g["F"][~g["y"],0])]); nj=[len(j["P"]) for j in js]; same=[k for k in range(len(js)) if not g["y"][k] and nj[k]==nj[r]]; ends={e for p in js[0]["d"] for e in p}; rows.append([g["F"][r,0]-g["F"][w,0],nj[r]-nj[w],min([g["F"][r,0]-g["F"][k,0] for k in same],key=lambda v:-v) if same else np.nan,g["F"][r,1]-g["F"][w,1],np.mean([lab[e//2]<0 for e in ends]),g["F"][r,0]]); pics.append((t,js,r,w,I,z["px"],V))
a=np.array(rows); print("sites",len(a),"| misfit(right) - misfit(best wrong): median",np.median(a[:,0]).round(2),"quartiles",np.percentile(a[:,0],[25,75]).round(2),"| right fits better in",(100*(a[:,0]<0).mean()).round(),"%  | |difference| < 3 nats in",(100*(np.abs(a[:,0])<3).mean()).round(),"%")
for nm,q in (("right has FEWER joins",a[:,1]<0),("same number",a[:,1]==0),("right has MORE joins",a[:,1]>0)): print("  ",nm,"n",q.sum(),"right fits better",(100*(a[q,0]<0).mean()).round(),"% median diff",np.median(a[q,0]).round(1))
s=np.isfinite(a[:,2]); print("swap only (same number of joins): n",s.sum(),"right fits better than EVERY such wrong one",(100*(a[s,2]<0).mean()).round(),"%, median margin",np.median(a[s,2]).round(1)); print("share of site ends on curves that follow NO known lash",a[:,4].mean().round(2))
ps=[p for p,r in zip(pics,rows) if np.isfinite(r[2])][:8]; F=[]
for t,js,r,w,I,px,V in ps:
    row=[]
    o=js[0]["o"]; base=cv2.cvtColor(np.clip((I[o[1]:o[1]+SZ,o[0]:o[0]+SZ]-20)*1.6,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR); base=cv2.resize(base,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC); row.append(base.copy()); tr=base.copy(); cm=[(80,80,255),(80,255,80),(255,160,60),(60,230,255),(255,80,255),(255,255,80),(160,160,255),(120,255,200)]
    k=0
    for q,v in zip(px,V):
        u=((q-o+.5)*4)
        if ((u>0)&(u<SZ*4)).all(1).any():
            for s0 in range(len(u)-1):
                if v[s0]>=.08: cv2.line(tr,tuple(int(x) for x in u[s0]),tuple(int(x) for x in u[s0+1]),cm[k%8],1,cv2.LINE_AA)
            k+=1
    row.append(tr)
    for m,nm in ((r,"right"),(w,"wrong")):
        im=base.copy()
        for k,q in enumerate(js[m]["Q"]): cv2.polylines(im,[((q+.5)*4).astype(np.int32)],False,cm[k%8],1,cv2.LINE_AA)
        for e in js[m]["ends"]: cv2.circle(im,tuple(int(x) for x in (e+.5)*4),5,(255,255,255),1)
        cv2.putText(im,f"{nm} misfit {js[m]['f'][0]:.0f} joins {len(js[m]['P'])}",(6,18),0,.5,(255,255,255),1); row.append(im)
    F.append(np.hstack(row))
cv2.imwrite(OUT+"REVIEW/joint_diag.png",np.vstack(F[:4]))
