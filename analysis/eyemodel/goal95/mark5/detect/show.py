from model import *;M=json.load(open(D+"detect/model.json"))
def prob(X,m):v=(X[m["ix"]]-np.array(m["mu"])[:,None,None])/np.array(m["sd"])[:,None,None];s=np.tensordot(np.array(m["W"]),v,1)+np.array(m["b"])[:,None,None];e=np.exp(s-s.max(0));return e/e.sum(0)
if __name__=="__main__":
    R=[]
    for f in map(int,sys.argv[2:]):
        F,X,p,eye,g=run(f);a=cv2.createCLAHE(3.,(8,8)).apply(np.minimum(im(f),190));o=[cv2.cvtColor(a,8)]
        for n in("nodir","dir"):
            q=prob(X,M[n]);q[:,~eye&(p[3]<.5)]=0;b=o[0].astype(np.float32)
            for i,c in((1,(60,230,60)),(2,(255,140,30))):w=np.clip((cv2.GaussianBlur(q[i].astype(np.float32),(0,0),2)-.4)*2.5,0,1)[...,None]*.6;b=b*(1-w)+np.array(c)*w
            o.append(b.astype(np.uint8))
        r=np.hstack([v[330:830,100:790] for v in o]);cv2.putText(r,str(f),(8,26),0,.9,(80,255,255),2);R.append(cv2.resize(r,None,fx=.8,fy=.8))
    cv2.imwrite(sys.argv[1],np.vstack(R))
