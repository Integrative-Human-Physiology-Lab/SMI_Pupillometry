# centre line of the six lashes K a,b,c / T 18,?,19 re-measured from the pixels of every clip 2 frame, independent per frame. The page's line only says where to look (+-7 px across).
import json,numpy as np,cv2
HR=json.load(open("detect/hairs.json"));NM="ABCDEF";PRT=dict(zip(NM,("a","b","c","18","?","19")));OFF=np.arange(-7,7.01,.25);STEP=4.
def rs(q):q=np.array(q,float);L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];n=max(4,int(L[-1]/STEP));u=np.linspace(0,L[-1],n);p=np.c_[np.interp(u,L,q[:,0]),np.interp(u,L,q[:,1])];s=np.stack([cv2.GaussianBlur(p[:,i:i+1],(1,9),2,borderType=cv2.BORDER_REPLICATE)[:,0] for i in(0,1)],1);s[[0,-1]]=p[[0,-1]];return s
def ridge(f,h,v=0):
    g=cv2.imread(f"f/{f}.png",0).astype(np.float32);p=rs(HR[f][h][v])-[900,0];t=np.gradient(p,axis=0);t/=np.hypot(*t.T)[:,None]+1e-9;n=np.c_[-t[:,1],t[:,0]];l=np.log(np.maximum(cv2.GaussianBlur(g,(0,0),.7)-10,3))
    P=cv2.remap(l,(p[:,0,None]+OFF*n[:,0,None]).astype(np.float32),(p[:,1,None]+OFF*n[:,1,None]).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);P=cv2.GaussianBlur(P,(1,7),1.5,borderType=cv2.BORDER_REPLICATE)
    s=8.;k=np.arange(-32,33);G=np.exp(-k*k/(2*s*s));D=(k*k/s**2-1)*G;D-=D.mean();D/=np.abs(D).sum()/2;E=np.stack([np.convolve(np.pad(r,32,mode="edge"),D,"valid") for r in P])      # dark line, sigma 2 px
    m=E.shape[1];pen=.004*((np.arange(m)[:,None]-np.arange(m)[None])**2)*.25;c=E[0]-.0004*OFF**2;B=[]
    for r in E[1:]:q=c[None]-pen;b=q.argmax(1);B.append(b);c=q[np.arange(m),b]+r-.0004*OFF**2
    j=[int(c.argmax())]
    for b in B[::-1]:j.append(int(b[j[-1]]))
    j=np.array(j[::-1]);o=np.zeros(len(j));cf=np.zeros(len(j))
    for i,a in enumerate(j):
        cf[i]=E[i,a]
        if 0<a<m-1:y0,y1,y2=E[i,a-1:a+2];d=y0-2*y1+y2;o[i]=OFF[a]+.25*(np.clip(.5*(y0-y2)/d,-1,1) if d<0 else 0)      # at most one step (was unlimited: stray points)
        else:o[i]=np.nan;cf[i]=0
    return p,p+o[:,None]*n,o,cf
if __name__=="__main__":
    import os;VER={"A":1,"F":1} if os.environ.get("KT_LONG") else {};out={};print("frame: offset page line -> measured centre, rms px | share clear")
    for f in HR:
        out[f]={};s=[]
        for h in NM:
            p,q,o,c=ridge(f,h,VER.get(h,0));ok=c>.05;out[f][h]=dict(p=q.tolist(),c=c.tolist());s.append("%s %.1f/%.0f%%"%(PRT[h],np.sqrt(np.nanmean(o[ok]**2)) if ok.any() else np.nan,100*ok.mean()))
        print(int(f)-42608," ".join(s))
    json.dump(out,open("detect/kt3d_ridge_long.json" if VER else "detect/kt3d_ridge.json","w"),default=float)
    T=[]
    for f in("42614","42618","42624","42636","42640","42648"):
        g=cv2.imread(f"f/{f}.png",0)[:,:787];a=np.clip((g.astype(float)-8)*1.7,0,255).astype(np.uint8);al=np.vstack([np.array(out[f][h]["p"]) for h in NM]);x0,y0=(np.nanmin(al,0)-25).astype(int);x1,y1=(np.nanmax(al,0)+25).astype(int);x0,y0=max(x0,0),max(y0,0);a=cv2.resize(cv2.cvtColor(a[y0:y1,x0:x1],8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC);b=a.copy()
        for h,col in zip(NM,((80,255,255),(80,200,255),(80,140,255),(255,220,80),(120,255,120),(255,120,255))):
            for (x,y),c in zip(out[f][h]["p"],out[f][h]["c"]):
                if np.isfinite(x):cv2.circle(b,(int((x-x0)*3),int((y-y0)*3)),2 if c>.05 else 1,col if c>.05 else (90,90,90),-1,cv2.LINE_AA)
        a=np.hstack([a,b]);cv2.putText(a,"frame %d"%(int(f)-42608),(8,26),0,.8,(255,255,255),2);T.append(cv2.resize(a,(1000,int(a.shape[0]*1000/a.shape[1]))))
    h=max(t.shape[0] for t in T);T=[cv2.copyMakeBorder(t,0,h-t.shape[0],0,4,0) for t in T];cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+2]) for i in(0,2,4)]))
