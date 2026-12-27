# Average with the EYE held still (translation from the lower white + iris, far from the lashes), per lid position. -> detect/eyeavg.npz
import numpy as np,cv2,json
BL={"low":range(42613,42620),"high":range(42621,42626),"after":range(42640,42649)}
rd=lambda f:cv2.imread(f"f/{f}.png",0).astype(np.float32)
hp=lambda g:(lambda b:b-cv2.GaussianBlur(b,(0,0),12))(cv2.GaussianBlur(np.minimum(g,170),(0,0),1.5))
ref=rd(42617);O={}
def shift(a,b,box):
    x0,y0,x1,y1=box;A,B=hp(a)[y0:y1,x0:x1],hp(b);S=cv2.matchTemplate(B[max(y0-30,0):y1+30,max(x0-30,0):x1+30].astype(np.float32),A.astype(np.float32),cv2.TM_CCOEFF_NORMED);_,m,_,p=cv2.minMaxLoc(S);return p[0]-min(30,x0),p[1]-min(30,y0),m
for n,F in BL.items():
    A=[]
    for f in F:
        g=rd(f);r=[shift(ref,g,b) for b in((40,300,230,560),(300,790,640,900),(60,650,300,850))];print(n,f-42608,["(%d,%d) %.2f"%q for q in r]);w=[q for q in r if q[2]>.45];d=np.median([q[:2] for q in w],0) if w else np.zeros(2);A.append(cv2.warpAffine(g,np.float32([[1,0,-d[0]],[0,1,-d[1]]]),(960,1080)))
    O[n]=np.median(A,0)
np.savez_compressed("detect/eyeavg.npz",**O)
W=[];x0,x1,y0,y1=200,790,330,800
for n in O:
    g=np.clip(O[n],0,175)/175*255;W.append(cv2.putText(cv2.createCLAHE(4,(8,8)).apply(g.astype(np.uint8))[y0:y1,x0:x1].copy(),n,(8,30),0,1,255,2))
l=lambda g:np.log(np.clip(cv2.GaussianBlur(g,(0,0),1.2),8,175));d=l(O["high"])-l(O["low"]);d=d-cv2.GaussianBlur(d,(0,0),25);W.append(cv2.putText(np.clip(128+d*600,0,255).astype(np.uint8)[y0:y1,x0:x1].copy(),"high/low",(8,30),0,1,255,2))
cv2.imwrite("nets/chk.png",cv2.resize(np.vstack([np.hstack(W[:2]),np.hstack(W[2:])]),None,fx=1.5,fy=1.5,interpolation=2))
