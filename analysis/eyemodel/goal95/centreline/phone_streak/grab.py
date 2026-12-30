import cv2,numpy as np
P="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/";V=[P+"LEFT_BN_070622V0215_20780207_165810.mp4",P+"LEFT_BN_070622_V0215_20780207_165810_1.mp4"];N0=49380
W=[(1830,2175),(36940,37280),(37130,37630),(41000,41440),(42560,43010),(49960,50050),(63310,63590)]
for part in(0,1):
    w=[x for x in W if (x[0]>=N0)==bool(part)];cap=cv2.VideoCapture(V[part]);f=0;B={x:[] for x in w};mx=max(x[1] for x in w)-part*N0
    while f<=mx and cap.grab():
        h=[x for x in w if x[0]-part*N0<=f<x[1]-part*N0]
        if h:
            im=cap.retrieve()[1][:,:,1][60:860,820:1560].copy()
            for x in h:B[x].append(im)
        f+=1
    for x in w:np.save(f"vid/w{x[0]}.npy",np.array(B[x]));print(x,len(B[x]),flush=True)
