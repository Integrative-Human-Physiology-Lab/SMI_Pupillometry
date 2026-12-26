# per frame: move the carried-over lines back onto the lashes. One smooth shift for the whole set (shift + stretch + slope), scored on the lash network and the dark lines
from have import *;from scipy.optimize import differential_evolution as DE,minimize
L=json.load(open("lines.json"));T=[t for t in L["lines"] if t["view"] in("clip5","clip5_left")];I={g:i for i,(c,g) in enumerate(V.L)}
def carry(t,f):
    p=np.array(t["pts"],np.float32)
    if t["frame"]!=f:u,v=V.field(2*I[t["frame"]]+1,p[:,:1],p[:,1:]);u,v=V.field(2*I[f],u,v);p=np.c_[u,v]
    return p-[900,0]
def pic(f):
    n=cv2.imread(D+f"v/lashnet/{f}.png",0).astype(np.float32)/255;l,_=logim(im(f));r=np.stack([cv2.filter2D(l,cv2.CV_32F,K2[2.4,t],borderType=1) for t in TH]);return cv2.GaussianBlur(n,(0,0),1.5),r
def val(P,A):   # line response in the line's own direction
    n,r=A;o=[]
    for p in P:
        q=rs(p,14);d=np.gradient(q,axis=0);a=(np.degrees(np.arctan2(d[:,1],d[:,0]))%180/10).round().astype(int)%len(TH);x=np.clip(q[:,0],2,W-6).astype(int);y=np.clip(q[:,1],2,1076).astype(int);o.append(np.clip(r[a,y,x]/.08,-1,1.2)*.6+n[y,x]*.6)
    return np.concatenate(o)
def warp(P,q,c):return [p+[q[0]+q[2]*(p[:,0:1]-c[0])[:,0]/200 if 0 else 0,0]+np.c_[q[0]+q[2]*(p[:,0]-c[0])/200+q[4]*(p[:,1]-c[1])/100,q[1]+q[3]*(p[:,0]-c[0])/200+q[5]*(p[:,1]-c[1])/100] for p in P]
if __name__=="__main__":
    FR=[g for c,g in V.L if c==4 and V.G["state"][I[g]]];OUT={};only=[int(a) for a in sys.argv[1:]]
    for f in only or FR:
        P=[carry(t,f) for t in T];K_=[i for i,p in enumerate(P) if T[i]["line"] not in(3,10,20) or T[i]["view"]!="clip5"];S_=[P[i] for i in K_];A=pic(f);c=np.concatenate(S_).mean(0);s0=val(S_,A).mean()
        r=DE(lambda q:-val(warp(S_,q,c),A).mean()+.00002*(q[0]**2+q[1]**2)+.0003*np.sum(np.square(q[2:]))/10,[(-25,25),(-35,45),(-12,12),(-20,20),(-12,12),(-15,15)],maxiter=40,popsize=8,seed=0,polish=False)
        s1=val(warp(S_,r.x,c),A).mean();OUT[f]=dict(q=r.x.tolist(),c=c.tolist(),before=float(s0),after=float(s1));print(f,"on-lash score %.2f -> %.2f"%(s0,s1),"shift",r.x[:2].round().tolist(),"rest",r.x[2:].round().tolist(),flush=True)
    json.dump(OUT,open("detect/realign5.json" if not only else "detect/realign_try.json","w"))
    if only:
        R=[]
        for f in only:
            a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);P=[carry(t,f) for t in T];o=OUT[f];y0=max(int(o["c"][1])-140,0);z=1.9;b=cv2.resize(a[y0:y0+300,0:787],None,fx=z,fy=z);e=b.copy();d=b.copy()
            for g,X in((e,P),(d,warp(P,o["q"],np.array(o["c"])))):
                for p in X:cv2.polylines(g,[((p-[0,y0]+.5)*z).astype(np.int32)],0,(60,160,255),2,16)
            cv2.putText(e,"%d before"%f,(8,26),0,.8,(255,255,255),2);cv2.putText(d,"after",(8,26),0,.8,(255,255,255),2);R+=[np.hstack([e,d])]
        cv2.imwrite("nets/chk.png",np.vstack(R))
