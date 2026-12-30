# as sd_label, with (a) still / moving decided by the local pattern: does it fit the other lid height better at the same place or moved with the lid; (b) lash memory: a spot that is lash in the neighbour frames, moved with the lid, is lash here too
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_label import *
W=lambda a,dx,dy:cv2.warpAffine(a.astype(np.float32),np.float32([[1,0,-dx],[0,1,-dy]]),(a.shape[1],a.shape[0]),borderMode=1)
def pat(q):return np.where(q["bad"],0,np.clip(np.where(q["lash"],np.maximum(q["d"],.12),q["s"]),0,.18)).astype(np.float32)
def still2(f,Q,lid,ids,dl=18,sw=16,ratio=.75):
    a=pat(Q[f]);o=[k for k in ids if abs(lid[k]-lid[f])>=dl];
    if len(o)<2:return np.zeros(a.shape,bool),len(o)
    o=sorted(o,key=lambda k:-abs(lid[k]-lid[f]))[:4];R=[]
    e=lambda b,dx,dy:cv2.GaussianBlur((a-W(b,dx,dy))**2,(0,0),sw)
    for k in o:
        b=pat(Q[k]);L=lid[k]-lid[f];s0=np.min([e(b,x,y) for x in(-2,0,2) for y in(-2,0,2)],0);s1=np.min([e(b,x,L*r) for x in(-6,-3,0,3,6) for r in(.5,.7,.9,1.1,1.3)],0);R.append(np.log((s0+2e-5)/(s1+2e-5)))
    return np.median(R,0)<np.log(ratio),len(o)
def memory(f,Q,lid,ids):
    n=[k for k in ids if 0<abs(k-f)<=3];
    if len(n)<3:return Q[f]["lash"]
    v=np.zeros(Q[f]["lash"].shape,np.float32)
    for k in n:
        L=lid[k]-lid[f];x=Q[k]["lash"].astype(np.float32);best=max(((x_,L*r) for x_ in(-4,0,4) for r in(.7,.85,1.)),key=lambda t:(W(x,*t)[400:700]*Q[f]["lash"][400:700]).sum());v+=W(x,*best)>.5
    return Q[f]["lash"]|((v>=.6*len(n))&(Q[f]["d"]>.09)&~Q[f]["bad"])
def full(GG,lid,ids):
    Q={f:parts(GG[f]) for f in ids};M={f:memory(f,Q,lid,ids) for f in ids}
    for f in ids:Q[f]["lash0"]=Q[f]["lash"];Q[f]["lash"]=M[f]
    O={}
    for f in ids:st,n=still2(f,Q,lid,ids);O[f]=(shadow(f,Q,st),st,n)
    return Q,O
def lines(f):
    P=traced(f)
    if not P:return None
    if np.concatenate(P)[:,0].min()>850:P=[p-[900,0] for p in P]
    c=np.zeros((1080,787),np.uint8);[cv2.polylines(c,[np.round(p).astype(np.int32)],False,1,1) for p in P];return c>0
if __name__=="__main__":
    Q,O=full(G,LID,FR);T=[]
    for f in FR:
        sh,st,n=O[f];c=lines(f)
        if c is not None:c=c&~Q[f]["bad"];print("frame %2d | traced lash points called lash %.0f %%, shadow %.0f %% | clean white called shadow %.1f %% | K stripe area (crop x 100-250) shadow %d px, still %d px"%(f-42699,100*Q[f]["lash"][c].mean(),100*sh[c].mean(),100*sh[690:790,330:600].mean(),sh[480:720,100:260].sum(),(st&(Q[f]["s"]>T0)&~Q[f]["lash"])[480:720,100:260].sum()))
        if f in(42709,42710,42716,42721):
            a,b=paint(G[f],Q[f],sh,st,"");h=np.hstack([a,np.full((1080,6,3),255,np.uint8),b])[400:840].copy();cv2.putText(h,"clip 5 frame %d"%(f-42699),(8,26),0,.8,(80,255,255),2);cv2.putText(h,"blue shadow, green lash, yellow stands still",(805,26),0,.7,(80,255,255),2);T.append(h)
    cv2.imwrite("nets/shadow_below_clumps.png",np.vstack(T))
