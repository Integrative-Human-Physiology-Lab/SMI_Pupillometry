"""How PROBABLE is the real next lid line under each lid model (Valentin 2026-12-30: the lid model is there to make the Kalman estimates more probable).
Prediction from this and the last frame only -> mean line (9 places) + covariance learned from errors on the other blinks at similar height and speed. Test blink left out of everything (nested).
stay = lid stays, open shape carried; speed = same speed; model = learned step + learned shape. Score: log probability per frame (higher better), share of true lines inside the stated 90 % (should be .90), size of the search zone. python run.py tracker/lid_prob.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lidtrack_model import *
from scipy.stats import chi2
def shp(skip,h):
    n=d=0.
    for o in cs:
        if o in skip:continue
        w=np.exp(-((H[o]-h)/25)**2/2)+1e-9*np.exp(-np.abs(H[o]-h)/40);n=n+(w[:,None]*(Y[o]-H[o][:,None])).sum(0);d+=w.sum()
    return n/d
def stp(skip,h,v):
    n=d=0.
    for o in cs:
        if o in skip:continue
        b,a,e=B[o];i=np.arange(max(2,a-4),min(e+6,len(H[o])-1));h0=H[o][i];v0=h0-H[o][i-1];w=np.exp(-((h0-h)/60)**2/2-((v0-v)/45)**2/2);n+=(w*(H[o][i+1]-h0)).sum();d+=w.sum()
    return n/d if d>.05 else v
def pred(name,skip,c,i):
    h=H[c][i];v=h-H[c][i-1]
    if name=="stay":return Y[c][i].copy()
    if name=="speed":return 2*Y[c][i]-Y[c][i-1]
    if name=="model line, no learned step":return Y[c][i]+(v+shp(skip,h+v)-shp(skip,h))
    g=h+stp(skip,h,v);return Y[c][i]-h+g+shp(skip,g)-shp(skip,h)
N=("stay","speed","model line, no learned step","model")
if __name__=="__main__":
    fr=lambda c:range(max(2,B[c][1]-1),min(B[c][2]+1,len(H[c])-1));out={n:[] for n in N}
    for c in cs:
        for n in N:
            tr=[(H[o][i],H[o][i]-H[o][i-1],Y[o][i+1]-pred(n,(c,o),o,i)) for o in cs if o!=c for i in fr(o)];h0,v0=np.array([(a,b) for a,b,_ in tr]).T;E=np.array([e for *_,e in tr])
            for i in fr(c):
                h=H[c][i];v=h-H[c][i-1];w=np.exp(-((h0-h)/90)**2/2-((v0-v)/60)**2/2)+.01;w/=w.sum();C=(E*w[:,None]).T@E+np.eye(9)*9;r=Y[c][i+1]-pred(n,(c,),c,i);m2=r@np.linalg.solve(C,r);ld=np.linalg.slogdet(C)[1]
                out[n].append((c+1,i+2,-.5*(m2+ld+9*np.log(2*np.pi)),m2<chi2.ppf(.9,9),np.sqrt(np.diag(C)).mean(),np.abs(r).mean(),abs(H[c][i+1]-h)))
    out={n:np.array(v,float) for n,v in out.items()};ref=out["speed"]
    for t,k in(("all blink frames",ref[:,6]>=0),("fast, step > 40 px",ref[:,6]>40)):
        print(t,"n",k.sum())
        for n in N:
            o=out[n];print("  %-28s log prob %7.1f (median %6.1f) | inside its 90 %%: %.2f | stated +- %3.0f px | miss median %3.0f mean %3.0f px"%(n,o[k,2].mean(),np.median(o[k,2]),o[k,3].mean(),np.median(o[k,4]),np.median(o[k,5]),o[k,5].mean()))
    for a in N[:3]:print("model more probable than %-28s in %d of %d blinks"%(a,sum(out["model"][ref[:,0]==c+1,2].mean()>out[a][ref[:,0]==c+1,2].mean() for c in cs),len(cs)))
    np.savez(os.environ["LASH_DATA"]+"/tracker/lid_prob.npz",**{n.replace(" ","_"):v for n,v in out.items()})
