"""number 11 close up, frames 17-28 of the blink clip, same chain as arcs_show.py; plain frame above, dot below"""
from arcs import *;from arcs_show import step,find_peaks
if __name__=="__main__":
    import os
    F=[f for c,f in FR if c==1];D={f:rect(f)[1].astype(np.float32) for f in F}
    with ProcessPoolExecutor(8) as ex:Q={f:q for f,_,q in ex.map(rect,[f for c,f in FR if c in(0,2,4) or (c==3 and os.path.exists(f"{B}maps/{f}.npy"))],chunksize=4)}
    at=model(Q,{0,2,3,4});O={f:at(f) for f in F};RW={f:[row(D[f],dist(O[f],k)) for k in range(4)] for f in F}
    a=np.nan_to_num(RW[F[5]][1]);p,_=find_peaks(-cv2.GaussianBlur(a[None],(0,0),2)[0],prominence=.05,distance=12);pos={n+1:float(u) for n,u in enumerate(p)};S=[]
    for i in range(5,28):
        pos=step(pos,RW[F[i]],RW[F[i+1]]);j=i+1
        if j<17 or 11 not in pos:continue
        f=F[j];a,b,ok=grid(f);u=int(pos[11]);v=int(np.clip(round(dist(O[f],1)[u]-V[0]),0,len(V)-1));x,y=int(a[v,u]),int(b[v,u]);I=cv2.copyMakeBorder(cv2.imread(f"{M}f/{f}.png",0),150,150,150,150,cv2.BORDER_CONSTANT);c=I[y+150-90:y+150+110,x+150-80:x+150+80];lo,hi=np.percentile(c,(1,97));c=np.clip((c.astype(float)-lo)/(hi-lo)*255,0,255).astype(np.uint8);c=cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),8);d=c.copy();cv2.circle(d,(160,180),6,(203,51,255),-1,cv2.LINE_AA);cv2.putText(c,f"frame {j}",(8,30),0,.9,(0,0,0),5);cv2.putText(c,f"frame {j}",(8,30),0,.9,(255,255,255),2);S.append(np.vstack([c,d]))
    n=6;S+=[S[0]*0]*(-len(S)%n);cv2.imwrite("zoom11.png",np.vstack([np.hstack(S[i:i+n]) for i in range(0,len(S),n)]));print(len(S))
