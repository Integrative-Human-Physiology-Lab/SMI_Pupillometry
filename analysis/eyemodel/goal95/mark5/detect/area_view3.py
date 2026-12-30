import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))];os.environ["AREA"]="3";import lid_means_fit as L,numpy as np,cv2
o=[]
for i in(0,3,6):
    M=np.nan_to_num(L.M[L.FR[i]]["mean"]).clip(0,255).astype(np.uint8);g=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(M),cv2.COLOR_GRAY2BGR);ok=cv2.resize(L.OK[i].astype(np.uint8),(788,1080),interpolation=cv2.INTER_NEAREST)[:,:787]>0;d=cv2.resize(L.D[i],(788,1080))[:,:787];a=g.copy();a[ok]=(.7*a[ok]+.3*np.array([80,255,80])).astype(np.uint8);h=np.zeros_like(g);h[...,2]=(d*ok*18).clip(0,255);h[...,1]=(d*ok*11).clip(0,255);h[...,0]=(-d*ok*18).clip(0,255);o.append(np.vstack([g[400:860,100:],a[400:860,100:],h[400:860,100:]]));print(i,"px scored",int(L.OK[i].sum()))
cv2.imwrite("nets/area3.png",np.hstack(o))
