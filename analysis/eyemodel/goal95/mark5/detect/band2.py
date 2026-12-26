# the soft shadow right of the bright strip (band 2): which lash, with the lamp FIXED where Valentin's clump fit put it (near, -1 mm)? 3 heights per lash; fitted on slow frames, tested on fast ones
from caster import *;from clump3d import castH;from scipy.optimize import differential_evolution as DE
def go(P,q,f):
    p=rs(P[f],16);p=p if p[0,1]<=p[-1,1] else p[::-1];t=np.linspace(0,1,16);return castH(p,np.maximum(q[0]*(1-t)+q[1]*t+4*t*(1-t)*q[2],0),q[3] if len(q)>3 else -1,"near")
for n in(("band 2","band 1") if __name__=="__main__" else ()):
    O=[]
    for l,P in Cn.items():
        if min(np.hypot(*np.diff(P[42716][[0,-1]],axis=0).T))<35 or P[42716][:,0].min()>700:continue
        r=DE(lambda q:np.mean([err(BD[n][f],go(P,q,f)) for f in(42713,42717,42721)]),[(0,5),(0,8),(-2,2)],maxiter=25,popsize=10,seed=0,polish=False)
        O.append((np.mean([err(BD[n][f],go(P,r.x,f)) for f in TEST]),r.fun,l,r.x.round(1).tolist()))
    print(n);[print("  %-9s slow %.1f fast %.1f heights top/bottom/bulge %s"%(o[2],o[1],o[0],o[3])) for o in sorted(O)[:8]]
