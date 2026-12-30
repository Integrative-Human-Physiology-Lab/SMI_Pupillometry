# is the right trident lash longer than traced? frames lined up on the lash's own lower end (not on the eye), wide crop; follow the dark line past the traced end, even and odd frames apart
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2
T5=json.load(open("detect/trident5.json"));FR=list(range(42713,42724));rd=lambda f:cv2.imread(f"f/{f}.png",0).astype(np.float32);u=lambda v:v/np.hypot(*v)
print("crop size",rd(42718).shape)
ref=np.array(T5["42718"]["19"])-[900,0];e0=ref[-1];d=u(ref[-1]-ref[-9]);n=np.array([-d[1],d[0]]);print("end",e0.round(),"direction",d.round(2))
W,Hh=220,240;o=e0-[90,110]
def warp(f):
    q=np.array(T5[str(f)]["19"])-[900,0];s=(q[-12:]-ref[-12:]).mean(0);return cv2.warpAffine(rd(f),np.float32([[1,0,-(o+s)[0]],[0,1,-(o+s)[1]]]),(W,Hh),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
P={f:cv2.GaussianBlur(np.minimum(warp(f),200),(0,0),1.) for f in FR}
def c(A,p,a,L=16):
    t=np.array([np.cos(a),np.sin(a)]);m=np.array([-t[1],t[0]]);z=p+np.arange(1,L)[:,None]*t;v=lambda s:cv2.remap(A,(z+m*s)[None,:,0].astype(np.float32),(z+m*s)[None,:,1].astype(np.float32),1)[0].mean();return 1-(v(-1)+v(0)+v(1))/3/((v(-7)+v(-6)+v(6)+v(7))/4)
def go(A,B,p,a,lim=.006,mx=140):
    p=p.copy();q=[p.copy()];k=[]
    while len(q)*4<mx:
        s,b=max((c(A,p,a+t)-.01*abs(t),a+t) for t in np.radians([-12,-8,-4,0,4,8,12]));w=c(B,p,b)
        if s<lim or w<lim*.5:break
        a=.5*a+.5*b;p=p+4*np.array([np.cos(a),np.sin(a)]);q.append(p.copy());k.append((s,w))
    return np.array(q),k
A=np.mean([P[f] for f in FR[::2]],0);B=np.mean([P[f] for f in FR[1::2]],0);a0=np.arctan2(d[1],d[0]);st=e0-o
for nm,X,Y in(("even leads",A,B),("odd leads",B,A)):q,k=go(X,Y,st,a0);print(nm,"goes on %d px"%(4*(len(q)-1)),"ends at crop",(q[-1]+o).round(),"contrast %",[round(100*v[1],1) for v in k])
print("control, start moved sideways:",{s:4*(len(go(A,B,st+s*n,a0)[0])-1) for s in(-40,-30,-20,20,30,40)})
print("single frames, contrast % on the found path beyond the end:",{f-42699:round(100*np.mean([c(P[f],p,np.arctan2(*(q[min(i+1,len(q)-1)]-q[max(i-1,0)])[::-1])) for i,p in enumerate(q)]),1) for f in FR} if len(q)>2 else "none")
M=(A+B)/2;g=np.clip((M-cv2.GaussianBlur(M,(0,0),30))*5+128,0,255).astype(np.uint8);g=cv2.cvtColor(cv2.resize(g,None,fx=4,fy=4,interpolation=2),8);h=g.copy()
cv2.polylines(h,[((ref-o)*4).astype(np.int32)],False,(217,122,255),2,16);cv2.polylines(h,[(q*4).astype(np.int32)],False,(80,255,255),2,16);cv2.imwrite("nets/chk.png",np.hstack([g,h]))
