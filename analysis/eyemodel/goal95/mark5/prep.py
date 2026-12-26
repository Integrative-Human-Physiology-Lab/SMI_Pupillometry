# lossless PNG frames of the five clips (raw = image + 900,0) and the frame list
import numpy as np,cv2,json
Z=np.load("../phone_map/full.npz");L=[]
for c,(a,b,k) in enumerate([(49993,50049,49993),(42609,42650,42609),(42943,43008,42943),(63449,63530,63444),(42700,42738,42700)]):
    for f in range(a,b+1):cv2.imwrite(f"f/{f}.png",Z[str(k)][f-k][:,900:1860]);L.append([c,f])
open("frames.json","w").write(json.dumps(L));print(len(L))
