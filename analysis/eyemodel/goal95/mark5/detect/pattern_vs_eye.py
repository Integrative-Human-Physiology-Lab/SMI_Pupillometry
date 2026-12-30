import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
S=json.load(open("detect/stripes2.json"));n=lambda f:(lambda a:a-cv2.GaussianBlur(a,(0,0),25))(cv2.GaussianBlur(np.minimum(im(42608+f),150).astype(np.float32),(0,0),3))
def track(f0,f,box,m=140):
    x,y,w,h=box;a=n(f);X0=max(0,x-m);Y0=max(0,y-m);r=cv2.matchTemplate(a[Y0:y+h+m,X0:x+w+m],n(f0)[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED);_,s,_,p=cv2.minMaxLoc(r)
    at=lambda d:round(float(r[int(np.clip(y+d[1]-Y0,0,r.shape[0]-1)),int(np.clip(x+d[0]-X0,0,r.shape[1]-1))]),2)
    return (p[0]+X0-x,p[1]+Y0-y,round(s,2)),at
eye={13:(-29,-55),16:(-35,-55)}
print("iris spots patch 11->",{f:track(11,f,(115,650,65,50))[0] for f in(8,10,13,14,15,16,17)})
for nm,b in(("S1-S3 pattern",(300,560,100,75)),("bright lobe S3-S4",(385,560,80,90)),("wide S1-S4",(300,560,170,90)),("plain white, lower",(300,700,200,90))):
    print(nm,{f:(lambda t:(t[0],"at eye move %.2f"%t[1](e)))(track(11,f,b)) for f,e in((10,(0,0)),(13,eye[13]),(16,eye[16]))})
ang=lambda Q:round(float(np.degrees(np.arctan2(*(lambda d:(d[0]*np.sign(d[1]),abs(d[1])))(np.array(Q)[-1]-np.array(Q)[0])))),0)
print("stripe tilt from vertical, deg",{k:{f:ang(v[str(f)]) for f in(8,9,10,11,13,14,16,17)} for k,v in S.items()})
print("\nDIRECT, frame pairs where the eye is nearly still")
for f0,D,iris in((13,(-22,-119+33),(81,594,65,50)),(11,(0,0),(115,650,65,50))):
    for f in((14,15,16,17) if f0==13 else (8,9,10)):
        o={}
        for nm,b in(("iris spots",iris),("pattern S1-S4",(300+(-17 if f0==13 else 0),560+(-86 if f0==13 else 0),170,90)),("lobe",(385+(-13 if f0==13 else 0),560+(-87 if f0==13 else 0),80,90)),("lashes above",(290+(-13 if f0==13 else 0),440+(-84 if f0==13 else 0),130,75))):o[nm]=track(f0,f,b,60)[0]
        print(f0,"->",f,o)
