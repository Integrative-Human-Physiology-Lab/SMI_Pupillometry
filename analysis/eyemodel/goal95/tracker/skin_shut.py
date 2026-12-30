"""Skin tracker anchored on the SHUT lid (Valentin's shut-eye start; Bermano 2015 anchor on the closed lid) against anchored on open frame 12. Same tracker (skin.py follow), only the anchor changes.
Judge: frames lost in the blink; there-and-back px; carried line against the measured lid line (independent of the skin). python run.py tracker/skin_shut.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from skin import *
from lidtrack_model import B,H,cs
if __name__=="__main__":
    X=np.arange(100,701,50);R=[];O={}
    for c in cs:
        F=rt.FF[c];b,a,e=B[c];r=int(np.argmax(H[c]));i=[j for j in range(a,e+1)]
        row=[c+1,r+1]
        for name,an in(("open",11),("shut",r)):
            P,A,L=follow(F,an);T={j:carry(F[an],A[j]) for j in i};err={j:np.abs(T[j][X]-np.asarray(S.K.TOP[F[j]],float)[X]).mean() for j in i};O[c,name]=(an,P,A,L)
            n1=[j for j in i if 0<abs(j-r)<=2];row+=[sum(L[j][2]!="LOST" for j in i),len(i),np.median([err[j] for j in i]),np.median([err[j] for j in n1]),np.mean([L[j][0] for j in n1])]
        R.append(row);print("clip %2d shut frame %2d | open anchor: kept %d of %d, line off %.0f px, next to shut %.0f (sure %.2f) | SHUT anchor: kept %d of %d, off %.0f, next to shut %.0f (sure %.2f)"%tuple(row),flush=True)
    R=np.array(R,float);print("median line error px: open anchor %.0f, shut anchor %.0f | next to shut: %.0f -> %.0f"%tuple(np.median(R[:,[4,9,5,10]],0)))
    # shut lid of one blink against the shut lid of another: does the same skin come back?
    n=[]
    for x in range(len(cs)):
        for y in range(x+1,len(cs)):
            f,g=[rt.FF[c][int(np.argmax(H[c]))] for c in(cs[x],cs[y])];P=grid(f);d=H[cs[y]].max()-H[cs[x]].max();G=np.array([[1,0,0],[0,1,d]]);M,m,v=step(f,g,P,None);n.append((cs[x]+1,cs[y]+1,m,v,np.nan if M is None else (ap2(M,P)-ap2(G,P))[:,0].mean()))
    n=np.array(n);print("shut lid to shut lid across blinks: patches agreeing, median %.2f, best %.2f, pairs over .35: %d of %d"%(np.median(n[:,2]),n[:,2].max(),(n[:,2]>.35).sum(),len(n)))
    pickle.dump((O,n),open(os.environ["LASH_DATA"]+"/tracker/skin_shut.pkl","wb"))
