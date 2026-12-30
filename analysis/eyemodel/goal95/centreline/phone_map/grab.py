import cv2,numpy as np
P="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/";V=[P+"LEFT_BN_070622V0215_20780207_165810.mp4",P+"LEFT_BN_070622_V0215_20780207_165810_1.mp4"];N0=49380
R=[(42613,42619),(42951,42957),(49996,50016),(50036,50049)];D={}
for part in(0,1):
    w=[r for r in R if (r[0]>=N0)==bool(part)];c=cv2.VideoCapture(V[part]);f=0;m=max(r[1] for r in w)-part*N0
    while f<=m and c.grab():
        g=f+part*N0
        if any(a<=g<=b for a,b in w):D[str(g)]=c.retrieve()[1][:,:,1].copy()
        f+=1
print(len(D),next(iter(D.values())).shape);np.savez("wide.npz",**D)
o=np.load("../phone_streak/vid/w49960.npy",mmap_mode="r")[50009-49960];print("same frame:",np.abs(D["50009"][60:860,820:1560].astype(int)-o).max())
