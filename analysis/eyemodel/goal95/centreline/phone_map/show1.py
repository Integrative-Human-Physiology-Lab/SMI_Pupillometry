import json,numpy as np,cv2
J=json.load(open("closing_3d_sets_unweighted.json"));B="../centreline/phone_map/";V=np.load(B+"full.npz")["49993"];T=json.load(open(B+"tracks.json"))["b"]["49997"];S=np.array([[1297.3,712.4],[1225,802.8]])
arr=lambda c:np.array([p if p is not None and None not in p else [np.nan]*2 for p in c],float)
def d(p,c):
    a,b=c[:-1],c[1:];ab=b-a;u=np.clip(((p[:,None]-a)*ab).sum(-1)/((ab**2).sum(-1)+1e-9),0,1);return np.linalg.norm(p[:,None]-a-u[...,None]*ab,axis=-1).min(1)
q=S[0]+np.linspace(0,1,25)[:,None]*(S[1]-S[0]);x0,y0,w,h,s=1150,545,470,285,3
im=V[3:6].astype(np.float32).mean(0);g=np.clip((np.minimum(im[y0:y0+h,x0:x0+w],170)-20)/150*255,0,255).astype(np.uint8);g=cv2.createCLAHE(3.,(4,4)).apply(g);a=cv2.cvtColor(cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);P=[a.copy()]
pl=lambda o,c,col,t:cv2.polylines(o,[((np.array(c)-[x0,y0]+.5)*s).astype(int)],False,col,t,16)
def tx(o,t,y,c=(255,255,255)):cv2.putText(o,t,(12,y),0,.85,(0,0,0),6,16);cv2.putText(o,t,(12,y),0,.85,c,2,16)
o=a.copy();col={"K1":(94,224,94),"K2":(94,107,255),"K3":(255,184,92)};nm={"K1":"lash 1","K2":"lash 2","K3":"lash 3"}
for l in("K1","K2","K3"):
    C=[arr(c) for c in J["lashes"][l]["shadows"]["LED_N_near"]["49997"]["curves"] if c];C=[c[np.isfinite(c).all(1)] for c in C];C=[(d(q,c).mean(),i,c) for i,c in enumerate(C) if len(c)>3];e,i,c=min(C,key=lambda t:t[0]);pl(o,T[l],col[l],3);pl(o,c,col[l],2);
    for k in range(0,len(c),2):cv2.circle(o,tuple(((c[k]-[x0,y0]+.5)*s).astype(int)),4,col[l],-1,16)
    print(l,round(float(e),1))
pl(o,S,(255,255,255),3);tx(P[0],"Video frame",34);tx(o,"White: the shadow you marked",34);tx(o,"Colour lines: lashes 1, 2, 3",66);tx(o,"Dotted: closest shadow each could cast, near nose LED",98)
cv2.imwrite(B+"SHOW_streak_lash3.png",np.vstack([P[0],o]))
