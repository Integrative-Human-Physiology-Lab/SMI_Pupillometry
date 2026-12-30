"""Review page 8773: add the tracker with the CURVED lid line as a version, first in the menu. A lash that shares most of its lines with a saved inventory lash keeps that number; the others follow after. python run.py tracker/curve_page.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,lash_strip as S,json,pickle
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linear_sum_assignment as LSA
import numpy as np
O=S.K.G95+"centreline/review/data.json";N="NEW: tracker with the CURVED lid line"
def one(c):return c,[dict(id=t.id,h=t.h,seen=t.seen) for t in C.run(c,bend="root")]
if __name__=="__main__":
    I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];V={};L={};k=str
    with ProcessPoolExecutor(8) as ex:TT=dict(ex.map(one,sorted(rt.FF)))
    for c,T in TT.items():
        A={t["id"]:t for t in I["TT"][c]};old=[A.get(g.get(c)) for g in G];W=np.zeros((len(old),len(T)))
        for i,a in enumerate(old):
            for j,t in enumerate(T):n=sum(t["seen"].get(f)==q for f,q in a["seen"].items()) if a else 0;W[i,j]=n if a and n>=.5*min(len(a["seen"]),len(t["seen"])) else 0
        r,q=LSA(-W);m={i:T[j] for i,j in zip(r,q) if W[i,j]>0};u={id(t) for t in m.values()};X=[m.get(i) for i in range(len(G))]+[t for t in T if id(t) not in u]
        V[k(c)]={k(f):[r1(t["h"][f]) if t and f in t["h"] else None for t in X] for f in rt.FF[c]};L[k(c)]={k(f):[int(bool(t) and f in t["seen"]) for t in X] for f in rt.FF[c]};print("clip",c+1,len(T),"lashes,",len(m),"keep their number")
    D=json.load(open(O));D["versions"]={N:V,**{a:b for a,b in D["versions"].items() if a!=N}};D["live"]={N:L,**{a:b for a,b in D["live"].items() if a!=N}};json.dump(D,open(O,"w"));print("versions:",list(D["versions"]))
