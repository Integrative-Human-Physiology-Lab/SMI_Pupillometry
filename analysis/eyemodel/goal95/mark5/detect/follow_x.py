# Follow the crossing pair left of K through all of clip 5 (from frame 1) and through the skipped frames of clip 2 (from 25 both ways); average the lined-up patches (picture + networks).
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
import numpy as np,cv2
import follow_left as FL
def load(fs):
    for f in fs:
        if f not in FL.HP:
            g=cv2.imread(f"f/{f}.png",0)
            if g is not None:FL.IM[f]=g.astype(np.float32).clip(0,150);FL.HP[f]=FL.hp(FL.IM[f])
def follow(F,c,w):
    p,s=FL.beam(F,c,w)[0][1:];return {f:(q,r) for f,q,r in zip(F,p,[1.]+s)}
def patch(f,c,R,kind="f"):
    g=cv2.imread(f"{kind}/{f}.png",0).astype(np.float32);return cv2.getRectSubPix(g,(2*R[0],2*R[1]),(float(c[0]),float(c[1])))
J=[("clip 5",42700,[list(range(42700,42739))],(325,720),(52,75)),("clip 2",42633,[list(range(42633,42651)),list(range(42633,42611,-1))],(590,970),(60,75))]
if __name__=="__main__":
    c5=cv2.createCLAHE(3,(4,4));W=[]
    for name,ref,FF,c,w in J:
        load(range(min(map(min,FF)),max(map(max,FF))+1));T={}
        for F in FF:T.update(follow(F,c,w))
        base=42608 if ref<42700 else 42699;print(name," ".join("%d:(%d,%d) %.2f"%(f-base,*q,r) for f,(q,r) in sorted(T.items())))
        R=(95,105);S=[];ty=[]
        for f,(q,r) in sorted(T.items()):
            if 0<q[1]<1075:g=c5.apply(np.clip(patch(f,q,R)*1.5,0,255).astype(np.uint8));b=cv2.cvtColor(g,8);cv2.putText(b,"%d  %.2f"%(f-base,r),(4,16),0,.5,(80,255,80),1,16);S.append(b)
        k=10;S+= [np.zeros_like(S[0])]*(-len(S)%k);W.append(np.vstack([np.hstack(S[i:i+k]) for i in range(0,len(S),k)]));cv2.imwrite("nets/x_%s.png"%name.replace(" ",""),W[-1])
        np.savez("detect/x_%s.npz"%name.replace(" ",""),f=sorted(T),p=np.array([T[f][0] for f in sorted(T)]),r=[T[f][1] for f in sorted(T)])
