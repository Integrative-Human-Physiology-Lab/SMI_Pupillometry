import pickle,numpy as np,cv2,rt,rt2,rt3,lash_strip as S
K=S.K;B=pickle.load(open(K.OUT+"rt3.pkl","rb"))[0];F=rt.FF[0];T=sorted(B,key=lambda x:(min(x["h"]),x["h"][min(x["h"])][:,0].mean()));t10,t44=T[9],T[43]
print("44 born frame",F.index(min(t44["h"]))+1,"seen in",[F.index(f)+1 for f in sorted(t44["seen"])],"| 10 last seen",F.index(max(t10["seen"]))+1)
ln=lambda t,f:np.asarray(S.C[f][t["seen"][f]]["pts"],float)
print("same lid height, 10 before against each line after: place, picture")
for a,b in((23,43),(20,44),(24,44),(25,42)):
    fa,fb=F[a-1],F[b-1]
    if fa in t10["seen"] and fb in t44["seen"]:
        p,q=ln(t10,fa),ln(t44,fb);e,th,g=rt3.pair(rt.res(K.toxy(fb,K.touv(fa,p)),16),q);s=rt2.strip(fa,p);o=[(float((s*rt2.strip(fb,np.asarray(c["pts"],float))).mean()),k) for k,c in enumerate(S.C[fb])];o.sort(reverse=True);print(" frame",a,"H%.0f"%S.H[fa],"->",b,"H%.0f"%S.H[fb],"44 is across %.1f px, turn %.2f, gap %.0f"%(e,th,g),"| picture agreement %.2f, rank %d of %d"%((s*rt2.strip(fb,q)).mean(),[k for _,k in o].index(t44["seen"][fb])+1,len(o)))
print("cost of 44's line for lost lash 10 (limit 9), if it had been allowed:")
class X:pass
for b in range(36,58):
    f=F[b-1]
    if f in t44["seen"]:
        x=X();x.P=t10["h"][f];x.C=np.diag([144.,.0225,1,1]);m,y=rt3.cost(x,ln(t44,f));print("  fr",b,"cost %.0f, across %.0f px, turn %.0f deg"%(m,y[0],np.degrees(y[1])))
print("lean of 10 (deg from vertical):",[(b,round(float(np.degrees(np.arctan2(*(t10["h"][F[b-1]][-1]-t10["h"][F[b-1]][0]))))),"seen" if F[b-1] in t10["seen"] else "est") for b in(20,24,25,26,27,28,29,30,33,34,35,36,40,45,57)])
I=[]
for b in(24,26,28,29,31,33,34,35,37,44):
    f=F[b-1];g=cv2.imread(f"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/f/{f}.png",0);cx,cy=int(t10["h"][f][:,0].mean()),int(t10["h"][f][:,1].mean());x0=max(0,min(960-260,cx-130));y0=max(0,min(1080-220,cy-110));c=g[y0:y0+220,x0:x0+260];lo,hi=np.percentile(c,[2,98]);c=np.clip((c.astype(float)-lo)/(hi-lo+1)*255,0,255).astype(np.uint8);c=cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);r=c.copy()
    for t,col in((t10,(0,0,255)),(t44,(255,255,0))):
        if f in t["h"]:
            p=((t["h"][f]-[x0,y0]+.5)*2).astype(np.int32);cv2.polylines(c,[p],False,col,2 if f in t["seen"] else 1,cv2.LINE_AA);cv2.putText(c,("10" if t is t10 else "44")+("" if f in t["seen"] else "?"),(int(p[0][0])-10,int(p[0][1])-8),0,.6,col,2)
    cv2.putText(r,f"frame {b}",(6,22),0,.7,(0,255,255),2);I.append(np.vstack([r,c]))
cv2.imwrite("dbg10.png",np.vstack([np.hstack(I[:5]),np.hstack(I[5:])]))
