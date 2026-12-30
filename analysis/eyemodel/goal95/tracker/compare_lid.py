"""Apples to apples (Valentin 2026-12-30): the same tracker run twice, only the lid line differs (straight | curved). Same found lines, same settings, every tracked lash listed on both sides. Same number = the two runs sit on the same found lines in at least half of the shorter life; inventory number where there is one. Each side draws the lid line it rides on. Written for the compare page (8774). python run.py tracker/compare_lid.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,lash_strip as S,json,pickle,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linear_sum_assignment as LSA
O=S.K.G95+"centreline/review/data.json";NC="Lid CURVED (only the lid differs)";NS="Lid STRAIGHT, as saved (only the lid differs)"
def one(a):return a,[dict(id=t.id,h=t.h,seen=t.seen) for t in C.run(a[0],bend=a[1])]
def pairs(A,B):
    W=np.zeros((len(A),len(B)))
    for i,a in enumerate(A):
        for j,b in enumerate(B):n=sum(b["seen"].get(f)==q for f,q in a["seen"].items()) if a and b else 0;W[i,j]=n if n and n>=.5*min(len(a["seen"]),len(b["seen"])) else 0
    r,k=LSA(-W);return {i:j for i,j in zip(r,k) if W[i,j]>0}
if __name__=="__main__":
    I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];cs=sorted(rt.FF);V={NC:{},NS:{}};L={NC:{},NS:{}}
    with ProcessPoolExecutor(8) as ex:R=dict(ex.map(one,[(c,b) for c in cs for b in(None,"root")]))
    for c in cs:
        A,B=R[c,None],R[c,"root"];old={t["id"]:t for t in I["TT"][c]};inv=[old.get(g.get(c)) for g in G];ma=pairs(inv,A);mab=pairs(A,B);XA=[None]*len(G);XB=[None]*len(G)
        for i,j in ma.items():XA[i]=A[j];XB[i]=B[mab[j]] if j in mab else None
        ua=set(ma.values());ub={mab[j] for j in ua if j in mab}
        for j,t in enumerate(A):
            if j not in ua:XA.append(t);XB.append(B[mab[j]] if j in mab else None);ub|={mab[j]} if j in mab else set()
        for j,t in enumerate(B):
            if j not in ub:XA.append(None);XB.append(t)
        k=str(c)
        for n,X in((NC,XB),(NS,XA)):V[n][k]={str(f):[r1(t["h"][f]) if t and f in t["h"] else None for t in X] for f in rt.FF[c]};L[n][k]={str(f):[int(bool(t) and f in t["seen"]) for t in X] for f in rt.FF[c]}
        two=sum(a is not None and b is not None for a,b in zip(XA,XB));s=lambda T:sum(len(t["seen"]) for t in T);assert two+sum(a is not None and b is None for a,b in zip(XA,XB))==len(A) and sum(b is not None for b in XB)==len(B)
        print("clip %2d: straight %d lashes, curved %d, in both %d | sat on a found line, times: straight %d, curved %d"%(c+1,len(A),len(B),two,s(A),s(B)))
    D=json.load(open(O))
    for q in("versions","live"):D[q]={k:v for k,v in D[q].items() if not k.startswith("Tracker with the CURVED")};D[q].update(V if q=="versions" else L)
    X=np.arange(0,787,12);D["topv"]={NS:{str(f):[round(float(y)+.5,1) for y in np.polyval(rt.PL[f],X)] for c in cs for f in rt.FF[c]}};json.dump(D,open(O+".tmp","w"));os.replace(O+".tmp",O)
    p=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/centreline/REVIEW/page_compare.html";h=open(p,encoding="utf8").read()
    import re;h=re.sub(r'ver="[^"]*";ver2="[^"]*";',lambda m:'ver="%s";ver2="%s";'%(NC,NS),h)
    if "topv" not in h:o="D.top&&D.top[fn()]){const e=el('polyline',{points:D.top[fn()].map";assert o in h;h=h.replace(o,"D.top&&D.top[fn()]){const e=el('polyline',{points:(D.topv?.[ver]?.[fn()]||D.top[fn()]).map")
    open(p,"w",encoding="utf8").write(h)
