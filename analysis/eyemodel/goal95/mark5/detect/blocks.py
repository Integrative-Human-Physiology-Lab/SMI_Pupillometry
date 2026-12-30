# Line up a block of frames on the K strands + trident (similarity from measured lash motion, then refined on the picture), average, and look.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from all_frames import *
def warp_to(ref,f,box):
    M=cv2.estimateAffinePartial2D(np.vstack([rs(q,12) for q in car[ref]]).astype(np.float32),np.vstack([rs(q,12) for q in car[f]]).astype(np.float32),method=cv2.LMEDS)[0].astype(np.float32)
    hp=lambda g:(lambda b:(g-cv2.GaussianBlur(b,(0,0),9)))(cv2.GaussianBlur(g,(0,0),1))
    a=hp(cv2.imread(f"f/{ref}.png",0).astype(np.float32).clip(0,150));b=hp(cv2.imread(f"f/{f}.png",0).astype(np.float32).clip(0,150));x0,y0,x1,y1=box;m=np.zeros_like(a,np.uint8);m[y0:y1,x0:x1]=255
    try:cc,M=cv2.findTransformECC(a,b,M,cv2.MOTION_AFFINE,(3,80,1e-4),m,5)
    except cv2.error:cc=0
    return M,float(cc)
def average(ref,F):
    y=int(np.mean([q[:,1].mean() for q in car[ref]]));x=int(np.mean([q[:,0].mean() for q in car[ref]]));box=(max(x-110,5),y-85,min(x+260,775),y+110);A=[];MM={}
    for f in F:
        M,cc=warp_to(ref,f,box) if f!=ref else (np.float32([[1,0,0],[0,1,0]]),1);MM[f]=M
        if cc>.55:A.append(cv2.warpAffine(cv2.imread(f"f/{f}.png",0).astype(np.float32),M,(960,1080),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP))
        print(ref,f,"match %.2f"%cc,end="; ")
    print("\naveraged",len(A));return np.mean(A,0),MM,box
BL={"42617":[str(f) for f in range(42613,42620)],"42623":[str(f) for f in range(42621,42626)],"42648":[str(f) for f in range(42638,42650)]}
if __name__=="__main__":
    W=[]
    for ref,F in BL.items():
        A,MM,b=average(ref,F);np.savez_compressed(f"detect/avg_{ref}.npz",A=A.astype(np.float32),F=F,M=np.array([MM[f] for f in F]))
        x0,y0,x1,y1=b[0]-25,b[1]-45,b[2]+12,b[3]+35;g=np.clip(A,0,170);g=((g/170*255)).astype(np.uint8);g=cv2.createCLAHE(4,(8,8)).apply(g)[y0:y1,x0:x1];a=cv2.resize(cv2.cvtColor(g,8),None,fx=3.2,fy=3.2,interpolation=2);d=a.copy()
        L=[(str(i+1),q,(80,225,255)) for i,q in enumerate(car[ref])]+[(str(q["n"]),c(q["p"]),(120,255,120)) for q in R[ref]["long"] if q["n"] in(64,65,66,67,68,71,72)]
        for n,q,col in L:
            q=((q-[x0,y0])*3.2);cv2.polylines(d,[(q*16).astype(int)],False,col,1,16,4);m=q[len(q)//2] if len(n)<2 or int(n)<20 else q[int(len(q)*.8)];cv2.putText(d,n,(int(m[0])+3,int(m[1])),0,.55,col,2)
        W.append(np.hstack([a,d]))
    w=max(x.shape[1] for x in W);cv2.imwrite("nets/chk.png",np.vstack([np.pad(x,((0,0),(0,w-x.shape[1]),(0,0))) for x in W]))
