"""review page data for the fresh blinks (LASH_DATA = .../new_blinks): lash number = inventory number, the same in every blink"""
import os,sys;_r=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path[:0]=[_r+"/tracker"]
from parts import *
import json,pickle
O=S.K.G95+"centreline/review/";os.makedirs(O,exist_ok=True);I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));TT=I["TT"];cs=sorted(TT);G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];N1="Same lash, same number in every blink";N2="All tracked lashes of this blink";V={N1:{},N2:{}};L={N1:{},N2:{}};k=str
for c in cs:
    A={t["id"]:t for t in TT[c]};F=rt.FF[c];W={N1:[A.get(g.get(c)) for g in G],N2:sorted(TT[c],key=lambda t:(min(t["h"]),t["h"][min(t["h"])][:,0].mean()))}
    for n,T in W.items():V[n][k(c)]={k(f):[r1(t["h"][f]) if t and f in t["h"] else None for t in T] for f in F};L[n][k(c)]={k(f):[int(bool(t) and f in t["seen"]) for t in T] for f in F}
D=dict(fresh=True,versions=V,live=L,frames={k(c):rt.FF[c] for c in cs},low={k(c):rt.LOW[c] for c in cs},start={k(c):6 for c in cs},lid={k(f):round(S.H[f],1) for c in cs for f in rt.FF[c]},single={k(f):[r1(q["pts"][::4]) for q in S.C[f]] for c in cs for f in rt.FF[c]});old=json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/review/data.json"));print("keys the page had",sorted(old),"missing here",[x for x in old if x not in D],type(old["frames"]).__name__)
for x in old:
    if x not in D:D[x]=old[x] if x!="tag" else {}
D["topstep"]=12;D["top"]={k(f):[round(float(y)+.5,1) for y in S.K.TOP[f][:787:12]] for c in cs for f in rt.FF[c]}
json.dump(D,open(O+"data.json","w"));print(len(G),"numbers,",len(cs),"blinks, data",os.path.getsize(O+"data.json")//1000,"kB")
