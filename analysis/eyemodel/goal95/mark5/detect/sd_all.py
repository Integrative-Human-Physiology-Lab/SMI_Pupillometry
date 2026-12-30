# the detector on every clip of the page, same settings: lid movement and eye movement measured from the pictures; writes v/shadowbelow/<frame>.png
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import sd_label2 as S2
from sd_label2 import *
import views as V
def tex(g):z=cv2.GaussianBlur(np.minimum(cv2.medianBlur(g,5),140).astype(np.float32),(0,0),1.5);return z-cv2.GaussianBlur(z,(0,0),12)
def mt(a,b,y0,y1,x0,x1,mx,my):
    R=cv2.matchTemplate(b[y0-my:y1+my,x0-mx:x1+mx],a[y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED);_,v,_,q=cv2.minMaxLoc(R);return q[0]-mx,q[1]-my,v
if __name__=="__main__":
    C={}
    for c,f in V.L:C.setdefault(c,[]).append(f)
    os.makedirs("v/shadowbelow",exist_ok=True);want=[int(a) for a in sys.argv[1:]] or list(C)
    for c in want:
        ids=C[c];g={f:cv2.imread(f"f/{f}.png",0)[:,:787] for f in ids};Q={f:parts(g[f]) for f in ids};X={f:tex(g[f]) for f in ids};y=[0.]
        for a,b in zip(ids[:-1],ids[1:]):
            A,B=[cv2.GaussianBlur(np.clip(Q[k]["d"],0,.4),(0,0),3) for k in(a,b)];dx,dy,v=mt(A,B,380,640,60,720,16,60);y.append(y[-1]+(dy if v>.4 else 0))
        lid=dict(zip(ids,y));M={f:memory(f,Q,lid,ids) for f in ids}
        for f in ids:Q[f]["lash"]=M[f]
        un=0
        for f in ids:
            ok=[f]
            for k in ids:
                if k!=f and abs(lid[k]-lid[f])>=18:
                    dx,dy,v=mt(X[f],X[k],690,790,120,540,8,8)
                    if v>.35 and abs(dx)<=2 and abs(dy)<=2:ok.append(k)
            st,n=still2(f,Q,lid,ok);un+=n<2;sh=shadow(f,Q,st);a,b=paint(g[f],Q[f],sh,st,"");o=np.zeros((1080,960,3),np.uint8);o[:,:787]=b;cv2.imwrite(f"v/shadowbelow/{f}.png",o);np.savez_compressed(f"detect/maps/sb_{f}.npz",shadow=sh,lash=Q[f]["lash"],still=st,s=Q[f]["s"].astype(np.float16))
        print("clip",c,"frames",len(ids),ids[0],ids[-1],"lid range %.0f px"%(max(y)-min(y)),"| frames without a usable still test:",un,flush=True)
        p=[ids[int(i)] for i in np.linspace(0,len(ids)-1,8)];cv2.imwrite(f"nets/chk_c{c}.png",np.vstack([np.hstack([cv2.resize(np.hstack([cv2.cvtColor(np.clip((g[f].astype(float)-8)*1.7,0,255).astype(np.uint8),8),cv2.imread(f"v/shadowbelow/{f}.png")[:,:787]])[330:900],None,fx=.55,fy=.55,interpolation=3) for f in p[i:i+2]]) for i in(0,2,4,6)]))
