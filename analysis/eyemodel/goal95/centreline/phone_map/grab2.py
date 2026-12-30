import cv2,numpy as np
P="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/";V=[P+"LEFT_BN_070622V0215_20780207_165810.mp4",P+"LEFT_BN_070622_V0215_20780207_165810_1.mp4"];N0=49380
R=[(49993,50049),(42609,42650),(42943,43008),(63444,63530),(42700,42738)];D={r:[] for r in R}
for part in(0,1):
    w=[r for r in R if (r[0]>=N0)==bool(part)];c=cv2.VideoCapture(V[part]);f=0;m=max(r[1] for r in w)-part*N0
    while f<=m and c.grab():
        g=f+part*N0
        for r in w:
            if r[0]<=g<=r[1]:D[r].append(c.retrieve()[1][:,:,1].copy())
        f+=1
np.savez("full.npz",**{str(r[0]):np.array(D[r]) for r in R});print({r:len(D[r]) for r in R})
o=np.load("wide.npz")["50009"];print("same:",np.abs(D[R[0]][50009-49993].astype(int)-o).max())
