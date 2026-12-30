# best lamp place for K's shadow, K's shape held. Score = local darkness (%) under the cast shadow in clear view, frames 10-24; fitted on every other frame, checked on the rest and with the shadow moved
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kt5,boost2 as Bo
from kt5 import *
KG=[np.array(h["p"],float) for h in json.load(open("_test/k_42718.json"))["g"]];KG=[q+([900,0] if q[:,0].max()<900 else 0) for q in KG];bx=box(KG);U=np.vstack([bx(q) for q in KG]);CM=[Q.fwd(q-[900,0],42718) for q in KG];FR=[f for f in range(42709,42724)]
PT={f:np.vstack([Q.back(c,f) for c in CM])+[900,0] for f in FR};S={}
for f in FR:
    r=Bo.make(f);b=r["b"];w=(~b).astype(np.float32);a=np.where(b,0,r["g"]).astype(np.float32);B=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);S[f]=(np.where(b,0,100*(B(14)-B(2.5))),b)
def hgt_(p):return np.maximum(0,p[0]+(p[1]-p[0])*U[:,1]+4*U[:,1]*(1-U[:,1])*p[2]+(U[:,0]-.5)*p[3])
def shadow(L,h,f):GE["L"]["x"]=list(map(float,L));return cast(PT[f],h,0,"x")
def score(L,h,F,d=(0,0)):
    v=[];n=0
    for f in F:
        c=shadow(L,h,f);n+=len(c);c=c[np.isfinite(c).all(1)]
        if not len(c):continue
        i=np.round(c-[900-d[0],-d[1]]).astype(int);i=i[(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080)];D,b=S[f];z=~b[i[:,1],i[:,0]];v+=D[i[:,1],i[:,0]][z].tolist()
    return (np.mean(v) if v else 0.),len(v)/n
cost=lambda L,h,F:(lambda d,c:d*min(1,c/.4))(*score(L,h,F))
tr,te=FR[::2],FR[1::2];T_old=np.array(GE["T"][4],float);I=[]
for nm,C,p in(("approved K, old eyeball",T_old,(.8,8,-2.5,-3.1)),("lid-motion K, corrected eyeball",np.array([-2.27,-.49,0]),(1.36,8.2,-1.2,0))):
    GE["T"][4]=list(C);h=hgt_(p);now=np.array(GE["L"]["near"])+[0,-1,0];P=lambda a,e,d:C+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
    v=now-C;print("\n"+nm,"| now: lamp direction side %.0f up %.0f deg, %.0f mm"%(np.degrees(np.arctan2(v[0],-v[2])),np.degrees(np.arcsin(v[1]/np.linalg.norm(v))),np.linalg.norm(v)),"| darkness unseen frames %.2f, in clear view %.2f"%score(now,h,te))
    A=np.radians(np.arange(-80,81,4));E_=np.radians(np.arange(-40,61,4));R=[]
    for d in(25,36,60,90):
        G=np.array([[cost(P(a,e,d),h,tr) for a in A] for e in E_]);k=[]
        J=G.copy()
        for _ in range(3):
            j,i=np.unravel_index(J.argmax(),J.shape);k.append((round(G[j,i],2),round(cost(P(A[i],E_[j],d),h,te),2),int(np.degrees(A[i]).round()),int(np.degrees(E_[j]).round())));J[max(0,j-3):j+4,max(0,i-3):i+4]=-9
        print("  %d mm: best three separate places (fitted, unseen, side, up):"%d,k,"| share of all directions within 10%% of best: %.0f%%"%(100*(G>.9*G.max()).mean()),flush=True);R.append((G.max(),d,A[np.unravel_index(G.argmax(),G.shape)[1]],E_[np.unravel_index(G.argmax(),G.shape)[0]]))
    from scipy.optimize import minimize
    g,d,a,e=max(R);m=minimize(lambda q:-cost(P(q[0],q[1],np.clip(q[2]*50,18,120)),h,tr),[a,e,d/50],method="Nelder-Mead",options=dict(maxfev=250,initial_simplex=[[a,e,d/50],[a+.06,e,d/50],[a,e+.06,d/50],[a,e,d/50+.2]]));q=m.x;L=P(q[0],q[1],np.clip(q[2]*50,18,120));s=score(L,h,te)
    print("  BEST lamp mm",L.round(1),"side %.0f up %.0f, %.0f mm"%(np.degrees(q[0]),np.degrees(q[1]),np.clip(q[2]*50,18,120)),"| unseen %.2f, clear %.2f"%s,"| shadow moved left/right 20,40, up/down 25:",[round(float(score(L,h,te,x)[0]),2) for x in((-40,0),(-20,0),(20,0),(40,0),(0,-25),(0,25))])
    im=cv2.imread("v/shadowboost/42718.png");i0=im.copy();n=np.cumsum([0]+[len(z) for z in KG]);
    for w,LL in((0,now),(1,L)):
        c=shadow(LL,h,42718)-[900,0]
        for x,y in zip(n[:-1],n[1:]):
            z=c[x:y];z=z[np.isfinite(z).all(1)]
            if len(z)>1:cv2.polylines(im,[np.round(z*16).astype(np.int32)],False,[(80,180,255),(230,240,95)][w],2,16,4)
    for z in KG:cv2.polylines(im,[np.round((z-[900,0])*16).astype(np.int32)],False,(80,220,255),1,16,4)
    if not I:I.append(i0[380:900,0:787])
    I.append(im[380:900,0:787])
cv2.imwrite("nets/chk.png",np.hstack(I))
