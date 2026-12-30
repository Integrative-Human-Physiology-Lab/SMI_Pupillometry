import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lights import *
def show(L,title,fn):
    R=[];LL=Ld(*L) if isinstance(L,tuple) else LAMP[L];C=dict(A=(80,225,255),B=(60,170,255),C=(90,255,200),D=(255,170,90),E=(217,122,255),F=(120,255,120));nm=dict(A="a",B="b",C="c",D="18",E="?",F="19")
    r=np.nan_to_num(pairres(("dir",L) if isinstance(L,tuple) else ("lamp",L))[2],nan=99);h=pairres(("dir",L) if isinstance(L,tuple) else ("lamp",L))[3]
    from scipy.optimize import linear_sum_assignment as lsa
    a,b=lsa(np.minimum(r.mean(-1),15))
    for n in("low","high"):
        A=np.load(f"detect/stripe_{n}.npz")["A"];g=cv2.createCLAHE(3,(8,8)).apply((np.clip(A,0,175)/175*255).astype(np.uint8));y0=430 if n=="low" else 345;z=2.3;x0=285;c=cv2.resize(cv2.cvtColor(g[y0:y0+330,x0:x0+450],8),None,fx=z,fy=z,interpolation=2);raw=c.copy()
        P=lambda q:[np.round((np.array(q)-[x0,y0])*z*16).astype(np.int32)]
        for i,j in zip(a,b):
            l=LS[i];q=rs(HR[FR[n]][l][3 if l!="F" else 1],60);t=cast(q,B2@h[i,j],LL)-[900,0];q=q-[900,0];ok=np.isfinite(t).all(1);t=t[ok]
            cv2.polylines(c,P(q),False,C[l],1,16,4);cv2.polylines(c,P(t),False,C[l],3,16,4)
            for p in ST[n][SN[j]][0]:cv2.circle(c,tuple(int(v) for v in (p-[x0,y0])*z),3,(255,255,255),-1,16)
            m=t[len(t)//2];cv2.putText(c,nm[l],tuple(int(v) for v in (m-[x0,y0])*z+[6,0]),0,.7,(0,0,0),4,16);cv2.putText(c,nm[l],tuple(int(v) for v in (m-[x0,y0])*z+[6,0]),0,.7,C[l],2,16)
        cv2.putText(raw,"lid %s: average"%n,(10,28),0,.8,(255,255,255),2,16);cv2.putText(c,title,(10,28),0,.65,(255,255,255),2,16);R.append(np.hstack([raw,c]))
    cv2.imwrite(fn,np.vstack(R));print(title,[(nm[LS[i]],SN[j],r[i,j].round(1).tolist(),h[i,j].tolist()) for i,j in zip(a,b)])
v=np.linspace(0,1,60);B2=np.c_[np.clip(1-2*v,0,None),1-np.abs(2*v-1),np.clip(2*v-1,0,None)]
show((-25,5),"best single light. Thin = lash, thick = its shadow, white dots = real stripe","nets/one_light_best.png")
show("near","goggle lamp 1. Thin = lash, thick = its shadow, white dots = real stripe","nets/one_light_lamp1.png")
