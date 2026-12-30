# more lashes: line widths, threshold and the share of frames asked for. judged by (1) planted crossing hairs, (2) repeat across the blink against wrong sideways shifts, (3) share of the lash mask covered. chosen on plants + repeat, not on the shadow
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np,cv2,pickle,io,contextlib
from multiprocessing import Pool
CF=[(sg,lo,mf) for sg in((2.2,),(2.2,3.6),(1.6,2.6,4.)) for lo in(.35,.2) for mf in(.5,.3)]
def one(a):
    cv2.setNumThreads(1);ci,(sgs,lo,mf)=a;import strand_trace as S
    R0=S.ridges
    def rid(I,sg=None,lo_=None):
        O=[R0(I,s,lo) for s in sgs]
        if len(O)==1:return O[0]
        P,d,s=O[0]
        for P2,d2,s2 in O[1:]:   # a wider line is added only where no finer one runs the same way within its own width
            if len(P)==0:P,d,s=P2,d2,s2;continue
            if len(P2)==0:continue
            q,j=S.cKDTree(P).query(P2);k=(q>4)|(np.abs((d2*d[j]).sum(1))<.85);P,d,s=np.r_[P,P2[k]],np.r_[d,d2[k]],np.r_[s,s2[k]]
        return P,d,s
    S.ridges=rid;res={};out=[]
    for nm,fr in(("mt4a",50006),("mt4",50040)):
        G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];c_=[];p_=[]
        for sd in(10,11):   # new hairs, not the ones used before
            J,Tr=S.plant(I,G,sd);_,s=S.run(J,G,mf);c,p=S.score(s,Tr);c_.append(c);p_.append(p)
        c_=np.concatenate(c_);p_=np.concatenate(p_);A,s=S.run(I,G,mf);res[nm]=dict(G=G,A=A,S=s);out.append((c_.mean(),(c_>=.8).mean(),(p_<.75).mean(),len(s)))
    fn=f"detect/strands_cfg{ci}.pkl";pickle.dump(res,open(fn,"wb"));src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_repeat.py").read().replace("detect/strands_video.pkl",fn).replace('cv2.imwrite("nets/strands_repeat.png"',f'cv2.imwrite("nets/strands_repeat_cfg{ci}.png"');b=io.StringIO();g={}
    with contextlib.redirect_stdout(b):exec(src,g)
    s_,b_,_=g["score"](g["M"]);cov=[]
    import strand_trace as ST
    L=pickle.load(open("detect/lid_means2.pkl","rb"))
    for f,nm in((50042,"mt4"),(50002,"mt4a")):
        G=res[nm]["G"];t=G["F"].index(f);net=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787]>90;l=L[f]["lid"];yy=np.arange(1080)[:,None];xx=np.arange(787)[None];band=net&(yy>l[None]+5)&(yy<l[None]+200)&(xx>240)&(xx<740)
        S_=[c for c in(g["B"] if nm=="mt4" else g["A"])];v=b_ if nm=="mt4" else s_;m=[np.zeros((1080,787),np.uint8) for _ in range(2)]
        for c,q in zip(S_,v):
            z=ST.fwd(G,t,c).round().astype(np.int32);cv2.polylines(m[0],[z],False,1,13)
            if q>=.6:cv2.polylines(m[1],[z],False,1,13)
        cov.append([(band&(k>0)).sum()/band.sum() for k in m])
    cov=np.mean(cov,0);o=np.mean(out,0);return ci,"%d widths %s threshold %.2f frames %.1f | plant: length %.2f, whole %.2f, wrong %.2f | strands %.0f | repeat %.2f, wrong shift best %.2f | mask covered %.2f, by repeating ones %.2f"%(ci,sgs,lo,mf,o[0],o[1],o[2],o[3],g["f"](s_,b_),max(g["W"]),cov[0],cov[1])
if __name__=="__main__":
    with Pool(6,maxtasksperchild=1) as p:
        for ci,t in p.imap_unordered(one,[(i,c) for i,c in enumerate(CF) if i>=int(sys.argv[1])],chunksize=1):print(t,flush=True)
    print("DONE")
