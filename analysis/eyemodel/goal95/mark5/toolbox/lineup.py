"""LINE UP AND AVERAGE (trick: Valentin, 2026-12-27, "look at frames 28-41").
Lashes on one lid move together. Take lashes already followed over several frames, undo their common motion (shift + turn), and average the frames:
what moves with the lashes gets sharp, noise and the eye behind get blurred. Use it to see faint lash ends and what passes under what.
  lineup(lines, view, ref)   lines {frame: {name: [[x, y], ...]}} raw px; view 'raw' or a network folder in v/; ref = frame everything is moved onto
  returns mean, median (960 x 1080, picture px = raw x - 900), sharpness gain
  python toolbox/lineup.py lines.json ref out.png [view ...]"""
import sys,json,cv2,numpy as np
def rs(q,n=40):
    q=np.array(q,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.linspace(0,s[-1],n);return np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])]
def motion(P,Q):            # best shift + turn P -> Q, and what is left over (px)
    a,b=P.mean(0),Q.mean(0);U,_,V=np.linalg.svd((P-a).T@(Q-b));R=V.T@np.diag([1,np.sign(np.linalg.det(V.T@U.T))])@U.T;t=b-R@a;return np.c_[R,t],float(np.hypot(*((P@R.T+t)-Q).T).mean())
def load(view,f):return cv2.imread("f/%s.png"%f if view=="raw" else "v/%s/%s.png"%(view,f),0).astype(np.float32)
def lineup(lines,view,ref,identity=False,maxleft=3.):     # frames where shift + turn leaves more than maxleft px are dropped: the lid moved too much for a flat motion
    ref=str(ref);S=[];left={}
    for f,d in lines.items():
        k=[n for n in d if n in lines[ref]];P=np.vstack([rs(lines[ref][n]) for n in k])-[900,0];Q=np.vstack([rs(d[n]) for n in k])-[900,0];M,e=motion(P,Q);left[f]=round(e,1)
        if e>maxleft:continue
        S.append(cv2.warpAffine(load(view,f),(np.eye(2,3) if identity else M).astype(np.float32),(960,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE))
    return np.mean(S,0),np.median(S,0),left
def contrast(img,q,off=9):  # darkness (raw) or brightness (network) of a line against both its sides
    q=rs(q)-[900,0];t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None];n=np.c_[-t[:,1],t[:,0]];b=cv2.GaussianBlur(img.astype(np.float32),(0,0),1);g=lambda p:cv2.remap(b,p[:,0][None].astype(np.float32),p[:,1][None].astype(np.float32),1)[0];return float(abs(np.mean(g(q)-(g(q+off*n)+g(q-off*n))/2)))
if __name__=="__main__":
    L=json.load(open(sys.argv[1]));ref=sys.argv[2];T=[];A=np.vstack([np.array(q) for q in L[ref].values()])-[900,0];x0,y0=np.maximum(A.min(0)-60,0).astype(int);x1,y1=np.minimum(A.max(0)+70,[787,1079]).astype(int)
    for v in sys.argv[4:] or["raw","ucs"]:
        m,md,left=lineup(L,v,ref);n0,_,_=lineup(L,v,ref,True);one=load(v,ref);print(v,len(L),"frames, left over after shift + turn (px):",left)
        for k,q in L[ref].items():print("   line %s contrast: one frame %.1f, plain average %.1f, lined up %.1f"%(k,contrast(one,q),contrast(n0,q),contrast(m,q)))
        for a,t in((one,"one frame"),(n0,"plain average"),(m,"lined up")):
            a=a[y0:y1,x0:x1];a=cv2.createCLAHE(3,(4,4)).apply(np.minimum(a,190).astype(np.uint8)) if v=="raw" else (255*(a/255)**.5).astype(np.uint8);s=640/(x1-x0);a=cv2.cvtColor(cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),8);cv2.putText(a,"%s, %s"%(v,t),(8,26),0,.8,(80,255,255),2);T.append(a)
    cv2.imwrite(sys.argv[3],np.vstack([np.hstack(T[i:i+3]) for i in range(0,len(T),3)]))
