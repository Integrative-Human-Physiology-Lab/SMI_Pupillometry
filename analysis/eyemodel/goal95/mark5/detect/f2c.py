# frame 2 lashes at full length (guide points read off the network zoom, settled on the dark centre), then carried to frames 3..11 with the clump motion already found (chain2: affine per frame)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as gf
f=42610;a=cv2.GaussianBlur(np.log(np.minimum(im(f),170).astype(np.float32)+8),(0,0),1.3);nt=lambda f:cv2.GaussianBlur(cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32)/255,(0,0),1.2)
G={"64":[(398,690),(405,720),(418,750),(430,775),(445,795),(462,815)],"65":[(430,662),(440,690),(455,725),(475,755),(492,780)],"66":[(493,690),(500,730),(510,762),(524,785),(545,806),(570,828),(592,841),(620,851),(650,859),(682,866)],
"67":[(533,700),(538,735),(548,758),(562,780),(578,803),(592,822),(606,837),(622,849)],"68":[(545,668),(560,700),(582,732),(600,756),(620,780),(640,798),(665,821),(690,845),(712,862)],"71":[(580,668),(595,710),(618,740),(636,765),(660,800)],"72":[(625,675),(645,705),(662,732),(682,756)]}
def settle(q,cost,w=4):
    q=np.array(q,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.arange(0,s[-1]+1,2.);p=gf(np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])],4,axis=0,mode="nearest");d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];m=np.c_[-d[:,1],d[:,0]];k=np.arange(-w,w+.1,.5)
    X=gf(np.stack([mc(cost,[p[:,1]+m[:,1]*j,p[:,0]+m[:,0]*j],order=1,mode="nearest") for j in k],1),4,axis=0,mode="nearest")+.004*k**2;return p+m*gf(k[X.argmin(1)],5,mode="nearest")[:,None]
if __name__=="__main__":
    F={n:settle(q,a-.8*nt(f)) for n,q in G.items()};C=json.load(open("detect/chain2.json"));src=np.vstack(C[str(f)]);out={f:F}
    for g in range(42611,42620):
        d=np.vstack(C[str(g)]);A=np.c_[src,np.ones(len(src))];M,*_=np.linalg.lstsq(A,d,rcond=None);r=np.abs(A@M-d).max();out[g]={n:np.c_[q,np.ones(len(q))]@M for n,q in F.items()};N=nt(g);print("frame",g-42608,"affine residual %.2f px; network under last third of each lash:"%r,{n:round(float(mc(N,[q[-len(q)//3:,1],q[-len(q)//3:,0]],order=1).mean()),2) for n,q in out[g].items()})
    json.dump({str(g):{n:q[::3].round(2).tolist() for n,q in o.items()} for g,o in out.items()},open("detect/f2c.json","w"));R=[];z=1.7
    for g,y0 in((42610,630),(42611,520),(42612,440),(42615,430)):
        p=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(g),170)),8);n=cv2.cvtColor(np.clip(255*(cv2.imread(f"v/lashnet/{g}.png",0)/255.)**.5,0,255).astype(np.uint8),8);T=[]
        for j,u in enumerate((p,n)):
            u=cv2.resize(u[y0:y0+270,330:787],None,fx=z,fy=z,interpolation=2)
            for i,(m,q) in enumerate(out[g].items()):k=((q-[330,y0]+.5)*z).astype(np.int32);c=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*25,220,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(u,[k],0,c,1,16);cv2.putText(u,m,tuple(int(v) for v in k[-1]),0,.5,c,1,16)
            T.append(u)
        cv2.putText(T[0],"frame %d"%(g-42608),(8,26),0,.8,(80,255,255),2);R.append(np.hstack(T))
    cv2.imwrite("nets/chk.png",np.vstack(R))
