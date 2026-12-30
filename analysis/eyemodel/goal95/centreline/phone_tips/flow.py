import numpy as np,cv2,json
C=[("b",49960,49993,50049),("d",42560,42609,42650),("e",42560,42943,43008),("c",63310,63444,63530),("a",42560,42700,42738)]
sf=cv2.SIFT_create(4000,contrastThreshold=.015);cl=cv2.createCLAHE(3.,(8,8));bf=cv2.BFMatcher()
for n,b,f0,f1 in C:
    a=np.load(f"../phone_streak/vid/w{b}.npy",mmap_mode="r")[f0-b:f1-b+1];F=[]
    for im in a:F.append(sf.detectAndCompute(cl.apply(np.array(im)),None))
    r=[]
    for i in range(1,len(F)):
        m=[p for p,q in bf.knnMatch(F[i-1][1],F[i][1],k=2) if p.distance<.75*q.distance]
        P=np.float32([F[i-1][0][x.queryIdx].pt for x in m]);Q=np.float32([F[i][0][x.trainIdx].pt for x in m]);d=np.median(Q-P,0) if len(m) else [0,0]
        A,k=cv2.estimateAffine2D(P,Q,ransacReprojThreshold=3) if len(m)>5 else (None,None);r.append((i,len(m),0 if k is None else int(k.sum()),int(d[0]),int(d[1])))
    print(n,r)
