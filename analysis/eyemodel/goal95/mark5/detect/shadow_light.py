# Which light throws T's (and K's) shadow? Light direction free (200 mm away) against the three goggle lamps, each with its own best heights; mirrored lashes = control. Fit on 2 frames per lid position, test on the other frames.
import sys,time,warnings;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");warnings.filterwarnings("ignore")
from shadow_engine import *
from scipy.optimize import differential_evolution as DE
from multiprocessing import Pool
cv2.setNumThreads(1)
def Ld(az,el):a,e=np.radians(az),np.radians(el);return T_+200*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def azel(L):d=U(L-T_);return np.degrees(np.arctan2(d[0],-d[2])),np.degrees(np.arcsin(d[1]))
LOW,HIGH=["42614","42617"],["42622","42624"];SETS={"low":LOW,"high":HIGH,"both":LOW+HIGH}
TEST={"low":[f for f in A_ if f not in LOW],"high":[f for f in B_ if f not in HIGH],"after":C_[::3]}
HB=[(.8,5),(.8,8),(-2,2),(-1.5,1.5)]
def split(who,x):          # -> hk, ht, rest
    return (x[:4],HT,x[4:]) if who=="K" else (HK,x[:4],x[4:]) if who=="T" else (x[:4],x[4:8],x[8:])
def light(l,r):return Ld(*r) if l=="free" else LAMP[l]+np.array([0,r[0],0])
def val(x,who,l,F):
    hk,ht,r=split(who,x);return score(F,0 if who!="T" else None,0 if who!="K" else None,hk,ht,light(l,r))
def flip():
    for f in BK:
        m=2*BK[f][:,0].mean();BK[f][:,0]=m-BK[f][:,0]
        for k in KB[f]:KB[f][k]=[[m-x,y] for x,y in KB[f][k]]
    for f in BT:
        m=2*BT[f][:,0].mean();BT[f][:,0]=m-BT[f][:,0]
        for t in TPO:
            if f in t["f"]:
                for k in t["f"][f]:t["f"][f][k]=[[m-x,y] for x,y in t["f"][f][k]]
def job(a):
    who,l,s,mir,seed=a
    for f in SETS["both"]+sum(TEST.values(),[]):im(f)      # masks from the real lines, before any mirroring
    if mir:flip()
    B=HB*(2 if who=="KT" else 1)+([(-65,65),(-25,50)] if l=="free" else [(-6,20)])
    r=DE(lambda x:-val(x,who,l,SETS[s])+.004*sum(abs(x[i]) for i in(2,3)),B,popsize=10,maxiter=40,seed=seed,polish=False,tol=1e-6)
    x=r.x;L=light(l,split(who,x)[2]);return dict(who=who,light=l,set=s,mirror=mir,seed=seed,fit=val(x,who,l,SETS[s]),test={n:val(x,who,l,F) for n,F in TEST.items()},azel=[float(v) for v in azel(L)],x=[float(v) for v in x])
if __name__=="__main__":
    print("lamps az/el:",{k:[round(float(v)) for v in azel(L)] for k,L in LAMP.items()},flush=True)
    J=[("T","free",s,m,1) for s in SETS for m in(0,1)]+[("T","free","both",0,2)]+[("T",l,"both",0,1) for l in LAMP]+[("K","free","both",m,1) for m in(0,1)]+[("K",l,"both",0,1) for l in LAMP]+[("KT","free","both",m,1) for m in(0,1)]
    R=[]
    with Pool(3,maxtasksperchild=1) as P_:
        for r in P_.imap(job,J,chunksize=1):
            R.append(r);print("%-2s %-8s fit on %-4s %-6s fit %.3f | unseen"%(r["who"],r["light"],r["set"],"MIRROR" if r["mirror"] else "",r["fit"]),{k:round(v,3) for k,v in r["test"].items()},"| light az %.0f el %.0f"%tuple(r["azel"]),"| heights",np.round(r["x"][:8 if r["who"]=="KT" else 4],1).tolist(),flush=True);json.dump(R,open("detect/shadow_light.json","w"))
