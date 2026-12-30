# shadow below the clumps, labelled: lash (deep or thin dark), shadow (weak soft dark that starts at a lash and is not the same at other lid heights), still (same at every lid height)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_below import *
T0,T1,TL=.04,.065,.19
def parts(g,al=True):
    d,skin,gl,e=depth(g);bad=skin|gl;k=(~bad).astype(np.float32);d=np.where(bad,0,d).astype(np.float32);m=cv2.medianBlur(np.asarray(g).astype(np.uint8),5).astype(np.float32);l=np.log(np.maximum(cv2.GaussianBlur(m,(0,0),1),6))
    thin=cv2.morphologyEx(l,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(15,15)))-l;ln=((thin>.075)|(d>TL))&~bad;n,L,st,_=cv2.connectedComponentsWithStats(ln.astype(np.uint8));lash=np.isin(L,np.where(st[:,4]>60)[0][1:]);lash=cv2.dilate(lash.astype(np.uint8),np.ones((7,7)))>0
    kk=k*(~lash);s=along(np.clip(d,-.05,.3),kk,12,27);s[bad]=0;return dict(d=d,s=s,lash=lash,bad=bad)
def still(f,Q,lid,ids,dl=18):          # same dark at other lid heights: the least dark seen there is nearly as dark as now
    o=[k for k in ids if abs(lid[k]-lid[f])>=dl]
    if len(o)<2:return np.zeros(Q[f]["s"].shape,bool),len(o)
    A=np.stack([np.where(Q[k]["lash"]|Q[k]["bad"],np.nan,Q[k]["s"]) for k in o]);n=np.isfinite(A).sum(0);mn=np.sort(np.nan_to_num(A,nan=9),0)[1];return (n>=2)&(mn>.7*Q[f]["s"])&(Q[f]["s"]>T0*.6),len(o)
def shadow(f,Q,st):
    q=Q[f];c=(q["s"]>T0)&~q["lash"]&~q["bad"]&~st;c=cv2.morphologyEx(c.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)));n,L,S,_=cv2.connectedComponentsWithStats(c);near=cv2.dilate(q["lash"].astype(np.uint8),np.ones((13,13)))>0;ok=[i for i in range(1,n) if S[i,4]>150]
    keep=set(np.unique(L[near&(c>0)]))&{i for i in ok};hi=set(np.unique(L[q["s"]>T1]));return np.isin(L,list(keep&hi))&(c>0)
def paint(g,q,sh,st,txt):
    a=cv2.cvtColor(np.clip((np.asarray(g).astype(float)-8)*1.7,0,255).astype(np.uint8),8);b=a.astype(float);w=(np.clip(.25+(q["s"]-T0)/.12,0,1)*.75*sh)[...,None];b=b*(1-w)+np.array([255,120,20])*w;b[q["lash"]]=b[q["lash"]]*.7+np.array([50,190,50])*.3;m=st&~q["lash"]&(q["s"]>T0);b[m]=b[m]*.7+np.array([60,200,255])*.3;return a,b.astype(np.uint8)
if __name__=="__main__":
    Q={f:parts(G[f]) for f in FR};T=[]
    for f in FR:
        st,n=still(f,Q,LID,FR);sh=shadow(f,Q,st)
        P=traced(f)
        if P:
            if np.concatenate(P)[:,0].min()>850:P=[p-[900,0] for p in P]
            c=np.zeros((1080,787),np.uint8);[cv2.polylines(c,[np.round(p).astype(np.int32)],False,1,1) for p in P];c=(c>0)&~Q[f]["bad"];print("frame %2d compared with %2d | traced lash points called lash %.0f %%, shadow %.0f %% | clean white called shadow %.1f %%"%(f-42699,n,100*Q[f]["lash"][c].mean(),100*sh[c].mean(),100*sh[690:790,330:600].mean()))
        if f in(42709,42710,42716,42721):
            a,b=paint(G[f],Q[f],sh,st,"");h=np.hstack([a,np.full((1080,6,3),255,np.uint8),b])[400:840].copy();cv2.putText(h,"clip 5 frame %d"%(f-42699),(8,26),0,.8,(80,255,255),2);cv2.putText(h,"blue shadow, green lash, yellow stands still",(805,26),0,.7,(80,255,255),2);T.append(h)
    cv2.imwrite("nets/shadow_below_clumps.png",np.vstack(T))
