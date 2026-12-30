# shadows below the clumps: how much light is missing against the bright level around (upper envelope, cannot dip into a shadow), split by depth: strong = lash clump, weak = shadow; still parts (same in every lid position) out
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_simple import *
def env(m,bad,r=45):          # bright level around each spot: 85th-percentile-like upper envelope, smoothed
    k=(~bad).astype(np.float32);s=nb(m,k,4)*(cv2.GaussianBlur(k,(0,0),4)>.2);sm=cv2.resize(s,None,fx=.25,fy=.25,interpolation=3);e=cv2.dilate(sm,cv2.getStructuringElement(2,(2*r//4+1,2*r//4+1)));e=cv2.erode(e,cv2.getStructuringElement(2,(r//4*2+1,r//4*2+1)));return cv2.GaussianBlur(cv2.resize(e,(787,1080)),(0,0),14)
def depth(g):
    g=np.asarray(g).astype(np.uint8);m=cv2.medianBlur(g,5).astype(np.float32);big=cv2.GaussianBlur(m,(0,0),7);n,L,st,_=cv2.connectedComponentsWithStats((big>138).astype(np.uint8));top=set(np.unique(L[:330]))-{0};skin=np.isin(L,list(top));skin=cv2.dilate(skin.astype(np.uint8),np.ones((23,23)))>0;gl=cv2.dilate((g>150).astype(np.uint8),np.ones((15,15)))>0
    e=env(m,skin|gl);s=cv2.GaussianBlur(m,(0,0),1.5);return 1-s/np.maximum(e,5),skin,gl,e
if __name__=="__main__":
    D={f:depth(G[f]) for f in FR};S=np.stack([np.where(D[f][1]|D[f][2],np.nan,D[f][0]) for f in FR]);mn=np.nanpercentile(S,10,axis=0);T=[]
    print("depth at places (frame 22): K shadow, right stripe, clean white, clump:",[round(float(D[42721][0][y,x]),3) for x,y in((215,520),(400,560),(450,720),(300,480))])
    for f in(42709,42710,42721):
        d=D[f][0];p=lambda a:cv2.applyColorMap(np.clip(np.nan_to_num(a)*255/.5,0,255).astype(np.uint8),cv2.COLORMAP_TURBO);a=cv2.cvtColor(np.clip((G[f].astype(float)-8)*1.7,0,255).astype(np.uint8),8);q=p(d);q[D[f][1]|D[f][2]]=0;T.append(np.hstack([a,q])[400:840])
    T.append(np.hstack([cv2.cvtColor(np.clip(D[42721][3]*1.7,0,255).astype(np.uint8),8),p(mn)])[400:840]);cv2.imwrite("nets/chk.png",np.vstack(T))
