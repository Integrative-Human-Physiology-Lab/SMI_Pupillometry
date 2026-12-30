# how do the LEFT lashes move? 2D registration of the lash network (shift + affine), frame to frame and over the jump 11->13; compared with what the right-hand lid motion predicts at each lash height
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from light5 import *
import cv2
from scipy.optimize import differential_evolution as DE
N_={f:cv2.GaussianBlur(cv2.imread(f"v/lashnet/{42608+f}.png",0).astype(np.float32)/255,(0,0),2.5) for f in FF}
def reg(a,b,box,big):
    x0,x1,y0,y1=box;yy,xx=np.mgrid[y0:y1:4,x0:x1:4];q=np.c_[xx.ravel(),yy.ravel()].astype(float);c=q.mean(0);v=mc(N_[a],q.T[::-1],order=1)
    def s(m):
        A=np.eye(2)+np.reshape(m[2:],(2,2));w=mc(N_[b],((q-c)@A.T+c+m[:2]).T[::-1],order=1,mode="constant");return -(np.corrcoef(v,w)[0,1] if w.std()>1e-3 else 0)
    r=[DE(s,[(-60,30) if big else (-15,15),(-200,-60) if big else (-25,25)]+[(-.25,.25)]*4,seed=k,maxiter=120,popsize=15) for k in range(3 if big else 1)];r.sort(key=lambda t:t.fun);return r,c
L_=(290,420,425,520);Rr=(430,600,470,600)
for lab,box in(("left",L_),("right",Rr)):
    for a,b,big in((11,8,0),(11,10,0),(11,13,1),(11,16,1)):
        r,c=reg(a,b,box,big);X,_z=lift(np.repeat(c[None],5,0),np.array([0.,1,2,3,5]));p=proj((X-T)@RM[b].T+T+TR[b])-c
        print(lab,a,"->",b,"match %.2f"%-r[0].fun,"moved",r[0].x[:2].round().tolist(),"other starts",[(round(-t.fun,2),t.x[:2].round().tolist()) for t in r[1:]],"| right-lid prediction at 0,1,2,3,5 mm",p.round().tolist(),flush=True)
# is the jump match special? the same patch against wrong places
