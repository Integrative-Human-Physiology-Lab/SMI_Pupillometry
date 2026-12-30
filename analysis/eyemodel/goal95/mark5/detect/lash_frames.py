# lines traced in SINGLE frames of the finder (crisp), then the same lash recognised over openings: whole-line match (not point by point), one vote per opening. usage: weights size
import sys,os,pickle;WT=sys.argv[1];ZZ=float(sys.argv[2])
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_dirvote.py").read();s=s[s.index("s=open("):s.index("PR=np.roll(")].replace("mc2_gpu.release();","mc2_gpu.release();");exec(s)
from concurrent.futures import ProcessPoolExecutor
NMS=[]
def tr1(p):   # one frame: 12 directions; follow the ridge with its own direction, steps 1.5 px, start > .6, follow > .3, gaps up to 6 px straight
    Pm=p.max(0);used=np.zeros((H,W),bool);o=[];yx=np.argwhere((Pm>.6)&bd&(dkA<34));yx=yx[np.argsort(-Pm[yx[:,0],yx[:,1]])]
    def val(c,t):
        b=((t%np.pi)/np.pi*NB)%NB;b0=np.floor(b).astype(int);f=b-b0;x=np.clip(c[:,0],0,W-1.01);y=np.clip(c[:,1],0,H-1.01);xi=x.astype(int);yi=y.astype(int);fx=x-xi;fy=y-yi;g=lambda q:(p[q,yi,xi]*(1-fx)*(1-fy)+p[q,yi,xi+1]*fx*(1-fy)+p[q,yi+1,xi]*(1-fx)*fy+p[q,yi+1,xi+1]*fx*fy);return g(b0%NB)+g((b0+1)%NB)
    tt=np.deg2rad(np.arange(-12,12.1,3))
    def go(q,th):
        R_=[q];gap=0
        for _ in range(220):
            t=th+tt;c=q+1.5*np.stack([np.cos(t),np.sin(t)],1);v=val(c,t)-.12*np.abs(tt)/tt.max();k=int(v.argmax())
            if v[k]<.3:gap+=1;q=q+1.5*np.array([np.cos(th),np.sin(th)])
            else:gap=0;th=th+.6*tt[k];n=np.array([-np.sin(th),np.cos(th)]);e=np.arange(-1,1.1,.5);w=val(c[k]+e[:,None]*n,np.full(5,th));q=c[k]+n*(w*e).sum()/max(w.sum(),1e-6)*.7
            R_.append(q)
            if gap>4 or not(4<q[0]<W-5 and 4<q[1]<H-5):break
        return R_[:len(R_)-gap] if gap else R_
    for y,x in yx:
        if used[y,x]:continue
        th=(int(p[:,y,x].argmax())+.0)*np.pi/NB;q=np.array([x,y],float);X=np.array(go(q,th+np.pi)[::-1]+go(q,th)[1:]);m=np.zeros((H,W),np.uint8)
        if len(X)<10:used[max(0,y-1):y+2,max(0,x-1):x+2]=1;continue
        ins=used[X[:,1].round().astype(int).clip(0,H-1),X[:,0].round().astype(int).clip(0,W-1)].mean();cv2.polylines(m,[X.round().astype(np.int32)],False,1,3);used|=m>0
        if ins<.4:o.append(X+lo)
    return o
from multiprocessing.pool import ThreadPool
FL=ThreadPool(12).map(tr1,list(PR));print("lines per frame: median %d, length median %d px"%(np.median([len(f) for f in FL]),np.median([len(x)*1.5 for f in FL for x in f])),flush=True);pickle.dump(dict(FL=FL,H=HG,ep=ep,lo=lo),open("detect/lash_frames.pkl","wb"))
def rs(x,n=2.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
# yardstick: a confirmed lash is found in a frame when ONE line lies within 2.5 px over >= .8 of it. per opening: found in >= half of its frames
def fnd(c,f,r=2.5):return max([(cKDTree(x).query(c)[0]<r).mean() for x in f] or [0])
AL=[rs(c) for c in al];F1=np.array([[fnd(c,[rs(x,1.) for x in f]) for c in AL] for f in FL[::4]]);any_=np.array([[(cKDTree(np.concatenate(f)).query(c)[0]<2.5).mean() for c in AL] for f in FL[::4]]);print("confirmed 42, single frames: covered by any line %.2f, by one line %.2f, found whole %.2f"%(any_.mean(),F1.mean(),(F1>=.8).mean()));print("per lash, covered by any:",[(i if i<len(C) else "N%d"%(i-len(C)),round(float(v),2)) for i,v in enumerate(any_.mean(0))])
