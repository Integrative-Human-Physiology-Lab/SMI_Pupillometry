import numpy as np,cv2,pickle
P=pickle.load(open("centreline/lash_track/clump_stacks.pkl","rb"));Z,x0,y0=P["Z"],P["x0"],P["y0"];O=P["out"]
c=np.load("closed/clump3d_idlock.npz",allow_pickle=True);L=c["image50009"];print(c["note"]);print(L[8][[0,12,23]],x0,y0)
def g(n):
    m=np.nan_to_num(O[n][0]).astype(np.float32);u=(np.clip((m+.55)/.85,0,1)*255).astype(np.uint8);return cv2.cvtColor(cv2.createCLAHE(2,(6,6)).apply(u),cv2.COLOR_GRAY2BGR)
np.save("centreline/lash_track/_L.npy",L)
a,b=g("clip1 before blink"),g("clip5")
for i in range(11):
    p=L[i].copy()
    if p[:,0].max()>900:p=p-[0,0]
    for off in([x0,y0],):
        q=((p-off)*Z).astype(int)
    cv2.polylines(a,[q],False,(60,216,255) if i==8 else (120,200,120),2,16);cv2.putText(a,str(i),tuple(int(v) for v in q[0]),0,1,(60,216,255),2)
for im in(a,b):
    for t in range(0,380,40):cv2.putText(im,str(t),(t*Z,20),0,.6,(255,200,0),1)
    for t in range(0,260,40):cv2.putText(im,str(t),(0,t*Z+8),0,.6,(255,200,0),1)
cv2.imwrite("centreline/lash_track/ask8_dbg.png",np.vstack([a,b]))
