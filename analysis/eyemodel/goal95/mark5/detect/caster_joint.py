# joint slide test: the same shift for all clips. Also: every height profile, so we see whether the lashes themselves prefer the profile the shadows chose
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from caster_slope import *
R_=range(-48,49,4)
def grid(a):
    c,l,ab=a;ini();fr,_,U,D,K=data(c,12);C=layer.Dt[fr[0]]["ball"];f0=fr[int(np.hypot(*U.T).argmin())];cd=cand(K,poses(U,layer.Dt[f0]["xy"][::60],C),LI[l],C,layer.Dt[f0]["lid"]);A,KA=lash(c,"net");o={}
    for q in ab:
        S,w=learn(D,pick(cd,*q),range(len(fr)));W=w>.3*np.percentile(w[w>.5],90);B=bp(S,.8);o[q]=np.array([[cor(B,W,A,KA,x,y) for x in (R_ if len(ab)==1 else(-4,0,4))] for y in (R_ if len(ab)==1 else(-4,0,4))])
    return c,l,o
if __name__=="__main__":
    _,best,_=pickle.load(open("detect/caster_slope.pkl","rb"));Z=pickle.load(open("detect/caster_slope.pkl","rb"))[0]
    with Pool(3) as P:
        G1=P.map(grid,[(c,l,[best[l]]) for l in best for c in(0,1,4,3)],chunksize=1);G2=P.map(grid,[(c,"near",PF) for c in(0,1,4,3)],chunksize=1)
    pickle.dump((G1,G2),open("detect/caster_joint.pkl","wb"));r=np.array(list(R_));xx,yy=np.meshgrid(r,r);nr=np.hypot(xx,yy)<=6;fr_=np.hypot(xx,yy)>12
    for l in best:
        for cs in((0,1,4),(0,1,4,3)):
            M=np.mean([o[best[l]] for c,q,o in G1 if q==l and c in cs],0);z=np.nanmax(M[nr]);v=M[fr_];v=v[np.isfinite(v)];i=np.unravel_index(np.nanargmax(M),M.shape);print("%-10s"%l,"clips",[c+1 for c in cs],"in place %.2f | slid 95%% %.2f max %.2f | slid as good %.1f%% of %d | best shift (%d, %d) px = %.2f"%(z,np.percentile(v,95),v.max(),100*(v>=z).mean(),len(v),xx[i]*2,yy[i]*2,M[i]))
    print("\nnear lamp: per height profile, shadow prediction (unseen) and lash match in place, mean of clips 1,2,5");A={c:R for c,ln,R in Z if ln=="near"};p=[np.mean([np.mean(A[c][q]) for c in(0,1,4)]) for q in PF];m=[np.mean([np.nanmax(o[q]) for c,_,o in G2 if c in(0,1,4)]) for q in PF]
    for q,a,b in zip(PF,p,m):print(q,"height at 2 mm out %.1f"%(1.36+q[0]*2+q[1]*4),"predict %.2f lash match %.2f"%(a,b))
    from scipy.stats import spearmanr;print("agreement between the two (rank corr) %.2f"%spearmanr(p,m)[0],"| profile the lashes prefer",PF[int(np.argmax(m))],"| the shadows prefer",PF[int(np.argmax(p))])
