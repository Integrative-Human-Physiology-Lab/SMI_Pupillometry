# lash set PER OPENING from the lines seen in its own single frames, not from the average list. frames of one opening are laid over each other by the tracker (start picture laid over, rest measured), lines of both finders carried along; a 24-px piece counts when it is seen in >= half of the other frames within 1.6 px.
# test: a set built WITHOUT frame b, carried into b, against the lines seen in b (within 1.6 px over .85 of the piece). controls: set pushed 20 px sideways; the average list R0-R21 carried the same way
# rows used: movement, both finders, short pieces, vote over frames. next, one at a time: shadow check, grow ends, one or two, longer look, start at the sure part
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_write import *
from scipy.spatial import cKDTree
OWN=pickle.load(open(T+"own_lines.pkl","rb"));EPS=np.cumsum(np.r_[0,np.diff(good)>60])
def rs(x,n=1.5):d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
def carry_all(a):   # one pass each way from frame a, up to 25 frames; flat move to every good frame met, with its likeness
    I0=np.load(T+f"p{a}.npy");P=np.concatenate(G[a]);Q=np.c_[P,np.ones(len(P))];o={(a,a):(np.array([[1,0,0],[0,1,0.]]),1.)}
    for s in(-1,1):
        Ia=I0;x=G[a];f=a
        for k in range(25):
            f+=s
            if not os.path.exists(T+f"p{f}.npy"):break
            Ib=np.load(T+f"p{f}.npy");x=direct(G[a],step(x,Ia,Ib,None,"flow"),I0,Ib);Ia=Ib;c=like(G[a],x,I0,Ib)
            if c<.21:break
            if f in G:o[a,f]=(np.linalg.lstsq(Q,np.concatenate(x),rcond=None)[0].T,c)
    return o
ap=lambda M,l:np.c_[l,np.ones(len(l))]@M.T
def pcs(L):return [l[a:a+16] for l in (rs(q) for q in L if len(q)>5) for a in range(0,len(l)-15,8)]
def seen(P,L):
    if not L or not P:return np.zeros(len(P))
    t=cKDTree(np.concatenate([rs(l,1.) for l in L]));tg=np.concatenate([np.gradient(rs(l,1.),axis=0) for l in L if len(rs(l,1.))>1]) if 0 else None
    return np.array([(t.query(p)[0]<1.6).mean()>=.85 for p in P],float)
def opening(a_):
    e,M0=a_;fs=[f for f,q in zip(good,EPS) if q==e]
    if len(fs)<3:return e,len(fs),None
    M={(a,b):M0.get((a,b),(None,0)) for a in fs for b in fs};r=[];sets={}
    for b in fs:
        o=[a for a in fs if a!=b and M[a,b][1]>=.4]
        if len(o)<2:continue
        C={a:[ap(M[a,b][0],l) for l in OWN[a][0]+OWN[a][1]] for a in o};S=[]
        for a in o:
            P=pcs(C[a]);v=np.mean([seen(P,C[c]) for c in o if c!=a],0) if P else [];S+=[p for p,k in zip(P,v) if k>=.5]
        B=OWN[b][0]+OWN[b][1];Al=[ap(M[o[0],b][0],l) for l in G[o[0]]];PA=pcs(Al);allp=[p for a in o for p in pcs(C[a])];T_=pcs(B)
        r.append((seen(S,B).mean() if S else np.nan,seen([p+[20,0] for p in S],B).mean() if S else np.nan,seen(PA,B).mean(),seen(allp,B).mean(),seen(T_,S).mean() if S else 0,len(S)))
    return e,len(fs),r
if __name__=="__main__":
    with ProcessPoolExecutor(10) as ex:
        MM={}
        for o in ex.map(carry_all,good,chunksize=2):MM.update(o)
        print('moves',len(MM),flush=True);pickle.dump(MM,open(T+'moves.pkl','wb'));dg=dict(zip(good,EPS));R=list(ex.map(opening,[(e,{k:v for k,v in MM.items() if dg[k[0]]==e}) for e in range(EPS.max()+1)],chunksize=1))
    pickle.dump(R,open(T+"open_sets.pkl","wb"));K=[(e,np.nanmean(np.array(r),0)) for e,n,r in R if r];print("openings",len(R),"with 3 or more good frames and a trusted move",len(K));A=np.array([k for _,k in K])
    for i,n in enumerate(("own set, seen again in the left-out frame","same set pushed 20 px","average list R0-R21","all own lines, no vote","share of the left-out frame's lines in the set")):print("%-48s mean over openings %.2f (25-75 %%: %.2f-%.2f)"%(n,A[:,i].mean(),*np.percentile(A[:,i],[25,75])))
    print("own set better than the average list in %d of %d openings"%((A[:,0]>A[:,2]).sum(),len(A)));print("SETSDONE")
