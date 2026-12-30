import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from tridfit import *
U=json.load(open("detect/tridfit31.json"));g=cv2.createCLAHE(3,(4,4)).apply(np.minimum(I[30],190)[560:800,1440:1690]);T=[]
for nm,z in(("Clip 2 frame 31, raw",None),("A",U[0][1]),("B",U[1][1])):
    a=cv2.cvtColor(cv2.resize(g,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),8);a=cv2.copyMakeBorder(a,60,10,8,8,0)
    if z is not None:
        for k,q in mv(np.array(z)).items():p=((q-[1440,560])*3+[8,60]).astype(int);c={18:(120,255,120),12:(80,220,255),19:(255,160,120)}[k];cv2.polylines(a,[p],False,c,2,cv2.LINE_AA);cv2.putText(a,"18" if k==18 else "19" if k==19 else "?",tuple(int(t) for t in p[-1]+[6,6]),0,.9,c,2,cv2.LINE_AA)
    cv2.putText(a,nm,(14,42),0,1.0 if z is None else 1.5,(80,255,255),2,cv2.LINE_AA);T.append(a)
cv2.imwrite("nets/trident_frame31.png",np.hstack(T))
