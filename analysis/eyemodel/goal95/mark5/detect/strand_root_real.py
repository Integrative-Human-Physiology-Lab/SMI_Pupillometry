import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_root.py").read().split('\nif __name__=="__main__":')[0])
import strand_set as SS
g=SS.CFG[0];M,m=g["M"],g["m"];toB=lambda p:np.c_[p-m,np.ones(len(p))]@M;Z={}
for nm in("mt4a","mt4"):
    G=SS.R[nm]["G"];I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];q=share(SS.R[nm]["S"],G,I);Z[nm]=[(z[0] if nm=="mt4" else toB(z[0]),z[2]) for z in q];print(nm,"strands",len(q),"got a borrowed root",sum(z[2] for z in q))
lid=SS.R["mt4"]["G"]["lid"];h=lambda p:p[1]-np.interp(p[0],S.X,lid);A,B=Z["mt4a"],Z["mt4"];same=[];rows=[]
for a,(c,k) in enumerate(A):   # partner after the blink: judged on the lower 60 % only
    low=c[int(.4*len(c)):];s=[(cKDTree(b).query(low)[0]<5).mean() for b,_ in B];j=int(np.argmax(s))
    if s[j]<.7:continue
    b,kb=B[j];d=np.hypot(*(c[0]-b[0]));up=(cKDTree(b).query(c[:int(.4*len(c))])[0]<6).mean();rows.append((a,j,k,kb,up,d,2*len(c)))
print("lashes found on both sides of the blink:",len(rows))
for t,f in(("own root both times",lambda r:not r[2] and not r[3]),("borrowed at least once",lambda r:r[2] or r[3]),("borrowed both times",lambda r:r[2] and r[3])):
    q=[r for r in rows if f(r)];print("%-24s %2d | same upper part (>= .8 within 6 px): %d | median share %.2f"%(t,len(q),sum(r[4]>=.8 for r in q),np.median([r[4] for r in q]) if q else np.nan))
print("height of the start above... px below lid, before sharing/after:",[round(float(np.median([h(c[0]) for c in X])),1) for X in([S.trim(c) for c,_ in SS.R["mt4"]["S"]],[c for c,_ in B])])
G=SS.R["mt4"]["G"];im=S.M.cl.apply(cv2.imread(f"f/{G['F'][G['t0']]}.png",0));x0,x1=235,750;l=lid[x0:x1];y0=int(l.min())-50;y1=int(l.max())+190;z=3;p=cv2.cvtColor(cv2.resize(im[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);W=[]
for nm,ttl in(("mt4a","before the blink"),("mt4","after the blink")):
    q=p.copy()
    old=[S.trim(c) if nm=="mt4" else toB(S.trim(c)) for c,_ in SS.R[nm]["S"]]
    for n,(c,k) in enumerate(Z[nm]):
        col=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(n*47)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]);pt=((c-[x0,y0])*z)
        nb=0
        if k:nb=len(c)-min((len(o) for o in old if np.hypot(*(o[-1]-c[-1]))<1.5),default=len(c))
        for i in range(0,nb,4):cv2.circle(q,tuple(int(v) for v in pt[i]),3,col,-1,cv2.LINE_AA)
        cv2.polylines(q,[(pt[nb:]*8).round().astype(np.int32)],False,col,2,cv2.LINE_AA,3)
    cv2.putText(q,ttl+": line = seen, dots = borrowed root (uncertain)",(12,28),0,.8,(255,255,255),2,cv2.LINE_AA);W.append(q)
cv2.imwrite("nets/strand_root.png",np.vstack([p]+W));pickle.dump(Z,open("detect/strand_root.pkl","wb"))
