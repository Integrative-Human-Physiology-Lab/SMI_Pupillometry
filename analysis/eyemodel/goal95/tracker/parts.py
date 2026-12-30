"""swappable parts of the lash / clump tracker (Valentin 2026-12-30: modular, to pair with different lash and clump estimators).
finder  : frame -> list of curves (n x 2 px). anything that draws a line fits: our WhiskEras lines, trained finders, EyelashNet, marks, clump outlines.
pose    : finds how the lid moved (slide, log stretch, lean; height is measured from the lid line).
place   : what a lash is: 'fixed' on the lid, or 'height' = fixed + a repeatable shift with lid height (PLAN 3, height_lid.py: r -.91 / -.96).
memory  : earlier lid poses at a similar lid height as starting points.
vote    : forward and backward walks, kept when they agree (Whisk; ideas 178, 24)."""
import os,sys;_h=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));sys.path[:0]=[_h,_h+"/idcard"]
import numpy as np,rt,rt3,lash_strip as S
from scipy.spatial import cKDTree
K=S.K;NP=rt.NP;FAST=18.
FINDER={"strands":lambda f:[np.asarray(q["pts"],float) for q in S.C[f]]}
def par(M,a,f):
    pa,pb=rt.PL[a],rt.PL[f];c0=np.array([393.,np.polyval(pa,393.)]);u,v=rt.ap(M,np.array([c0,c0+[0,100]]));return np.array([u[0]-c0[0],np.log(np.clip((v[1]-np.polyval(pb,v[0])-(u[1]-np.polyval(pb,u[0])))/100,.4,2.5)),np.clip((v[0]-u[0])/100,-1.5,1.5)])
def pose(ref,f,P,w,D,z,Z,seq,i,fast,memory=True):
    A=np.concatenate(D);dd=(A,np.concatenate([rt.dirs(q) for q in D]),np.repeat(np.arange(len(D)),NP),cKDTree(A));st=[(z,0.)]
    if memory:st+=[(Z[x],.02) for x in sorted((x for x in Z if abs(S.H[x]-S.H[f])<25),key=lambda x:abs(S.H[x]-S.H[f]))[:4] if abs(seq.index(x)-i)>1]
    if fast:st+=[(z+np.array([u,e,l]),-.03) for u in(-30,0,30) for e in(-.25,0,.25) for l in(-.3,0,.3)]
    B=[]
    for q,b in st:M,s=rt.lay(P,dd,rt.mv(ref,f,q),w,(20,14,9,6));B.append((s+b,s,par(M,ref,f)))
    _,s,zm=max(B,key=lambda b:b[0])
    if s>.12:G=np.clip(s*(2.5 if fast else 1.6),.2,.9);z=z+G*(zm-z) if np.abs((zm-z)/[12,.12,.12]).max()<1 else zm
    elif len(st)>1 and memory and not fast:z=st[1][0]
    return z,s
# BEND (Valentin 2026-12-30): the measured lid line is curved; mv() only knows the straight line through it. bend = curve minus straight line at x. "root": the whole lash rides on the curve at its upper end; "point": every point follows the curve; None = as saved 2026-12-30.
def bend(f,x):x=np.clip(x,0,786);return np.interp(x,np.arange(787),np.asarray(S.K.TOP[f],float)[:787])-np.polyval(rt.PL[f],x)
def bent(P,f,how,sg):
    P=np.asarray(P,float);r=P[0,0] if P[0,1]<=P[-1,1] else P[-1,0];return P+sg*np.c_[np.zeros(len(P)),bend(f,P[:,0]) if how=="point" else np.full(len(P),bend(f,r))]
