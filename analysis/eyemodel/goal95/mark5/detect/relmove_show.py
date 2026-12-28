import pickle,cv2,numpy as np
R={n:o for n,k,o in pickle.load(open("detect/relmove.pkl","rb")) if o};T=[]
for n in("old clip 5","new 9.6 min","new 9.9 min","old clip 1"):
    o=R[n];g=cv2.imread(("new/f/%d.png" if n[0]=="n" else "f/%d.png")%o["f0"],0)[:,:787];g=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(g,190).astype(np.uint8)),8);y0=int(max(0,o["P"][:,1].min()-40));g=cv2.resize(g[y0:y0+400],None,fx=1.25,fy=1.25,interpolation=2)
    for p,l in zip(o["P"],o["l"]):
        a=((p-[0,y0])*1.25);b=a+l*2.2;h=int((np.degrees(np.arctan2(l[1],l[0]))%360)/2);c=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[h,230,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.arrowedLine(g,tuple(a.astype(int)),tuple(b.astype(int)),c,2,16,tipLength=.3)
    cv2.putText(g,n+": drift against neighbours (colour = direction)",(8,g.shape[0]-12),0,.75,(80,255,255),2);T.append(cv2.copyMakeBorder(g,0,500-g.shape[0],0,0,0))
cv2.imwrite("nets/lash_drift.png",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
