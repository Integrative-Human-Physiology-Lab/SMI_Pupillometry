"""How much does the lid line bend during a blink beyond what the saved tracker allows (straight tilted lid line, one flat move for all lashes)? python run.py tracker/lid_bend.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lidtrack_model import *
XX=np.arange(20,770,10);T=lambda f:np.asarray(S.K.TOP[f],float)[XX];r=[]
for c in cs:
    F=rt.FF[c];o=np.median([T(f) for f in F[4:14]],0)
    for i in range(len(F)):
        d=T(F[i])-o;e=d-np.polyval(np.polyfit(XX,d,1),XX);A=np.c_[np.ones(len(XX)),XX,o];g=T(F[i])-A@np.linalg.lstsq(A,T(F[i]),rcond=None)[0];r.append((H[c][i]-B[c][0],np.abs(e).mean(),np.abs(e).max(),np.abs(g).mean(),np.abs(g).max()))
r=np.array(r);print("lid down px | n | missed bend, slide+tilt only: mean, worst place | with up-down stretch too: mean, worst (medians, px)")
for lo,hi in((-50,30),(30,150),(150,300),(300,450),(450,900)):k=(r[:,0]>=lo)&(r[:,0]<hi);print("%4d..%3d | %3d | %4.0f %4.0f | %4.0f %4.0f"%(lo,hi,k.sum(),*np.median(r[k,1:],0)))
